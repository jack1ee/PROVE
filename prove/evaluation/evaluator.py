"""Convert model predictions to EgoMe metrics and analysis exports."""

import logging

import torch
from sklearn.metrics import average_precision_score

from .. import geometry
from ..data import move_batch, save_json
from . import correspondence
from .metrics import score_predictions


def postprocess(branch, durations, vocabulary, ego=False):
    probability = branch["pred_logits"].sigmoid().squeeze(-1)
    ids = branch["ranked_queries"]
    boxes = geometry.box_cl_to_xy(branch["pred_boxes"]).clamp(0, 1) * durations[:, None, None]
    counts = branch["pred_count"].argmax(1).clamp(min=1).tolist()
    captions = branch["seq"].tolist()
    caption_scores = (branch["caption_logprobs"] * (branch["seq"] > 0)).sum(2).tolist()
    boxes, probability = boxes.tolist(), probability.tolist()
    if ego:
        correct = branch["mimic_fine_logits"].sigmoid().squeeze(-1).tolist()
        valid = branch["mimic_valid_mask"].tolist()
        confidence = branch["mimic_match_confidence"].tolist()
        overall = branch["mimic_overall_logits"].sigmoid().flatten().tolist()
    samples = []
    for b, order in enumerate(ids.tolist()):
        records = []
        for query in order:
            item = {
                "timestamp": boxes[b][query],
                "proposal_score": probability[b][query],
                "sentence": vocabulary.decode(captions[b][query]),
                "sentence_score": caption_scores[b][query],
                "query_id": query,
                "pred_event_count": counts[b],
            }
            if ego:
                item.update(
                    mimic_fine_score=correct[b][query], mimic_valid=valid[b][query],
                    mimic_match_confidence=confidence[b][query], mimic_overall_score=overall[b],
                )
            records.append(item)
        samples.append(records)
    return samples


def relation_record(assigned, match, correct, ego_ids, exo_ids, method):
    left, right = ego_ids.tolist(), exo_ids.tolist()
    return {
        "method": method,
        "ego_query_ids": left,
        "exo_query_ids": right,
        "correspondence_logits": match.tolist() if match is not None else None,
        "correctness_probabilities": correct.sigmoid().tolist() if correct is not None else None,
        "assignment": assigned.weights.tolist(),
        "diagnostic_scores": assigned.diagnostic_scores.tolist(),
        "null_probability": assigned.null_probability.tolist() if assigned.null_probability is not None else None,
        "reference_pairs": [[left[i], right[j]] for i, j in assigned.pairs],
        "viterbi_path": [[left[i], right[j]] for i, j in (assigned.viterbi_path or [])],
    }


def _original_pair_segments(annotation, target):
    return {
        pair: interval
        for interval, pair in zip(annotation["timestamps"], target["pair_step_id"].tolist())
        if pair >= 0
    }


@torch.no_grad()
def evaluate(model, loader, device, *, matcher=None, output_dir=None, pseudo=False, export_relations=False):
    model.eval()
    dataset = loader.dataset
    results, results_exo, relations = {}, {}, {}
    pairing_stats = dict(tp=0, fp=0, fn=0, video_count=0)
    marginal_labels, marginal_scores = [], []
    pair_threshold = 0.5
    method = matcher or model.assignment
    for step, data in enumerate(loader, 1):
        batch = move_batch(data, device)
        output = model(batch, matcher=matcher, captions=True, return_relations=pseudo or export_relations)
        exo_output = output["exo_outputs"]
        ego_results = postprocess(output, batch["video_length"][:, 1], dataset.vocabulary, ego=True)
        exo_results = postprocess(exo_output, batch["duration_exo"], dataset.vocabulary) if export_relations else None
        for b, (ego_key, exo_key) in enumerate(zip(data["video_key"], data["video_key_exo"])):
            records = ego_results[b]
            results[ego_key] = records
            if pseudo or export_relations:
                detail = relation_record(
                    *output["relations"][b], output["ordered_queries"][b], exo_output["ordered_queries"][b], method,
                )
            if export_relations:
                results_exo[exo_key] = exo_results[b]
                relations[ego_key] = {"exo_key": exo_key, **detail}
            if pseudo:
                duration_ego, duration_exo = data["video_length"][b, 1], data["duration_exo"][b]
                ego_target, exo_target = data["video_target"][b], data["video_target_exo"][b]
                ego_segments = {row["query_id"]: row["timestamp"] for row in records}
                exo_ids = detail["exo_query_ids"]
                exo_boxes = exo_output["pred_boxes"][b, exo_ids]
                exo_segments = dict(zip(exo_ids, correspondence.timestamps_from_boxes(exo_boxes, duration_exo)))
                ego_pairs = correspondence.target_pair_segments(ego_target, duration_ego)
                exo_pairs = correspondence.target_pair_segments(exo_target, duration_exo)
                matches = correspondence.match_queries(
                    ego_segments, exo_segments, ego_pairs, exo_pairs, pair_threshold,
                )
                ego_matches, exo_matches, _ = matches
                labels, scores = correspondence.marginal_examples(detail, ego_matches, exo_matches)
                marginal_labels.extend(labels)
                marginal_scores.extend(scores)

                # Discrete CRF F1 uses the original annotated interval endpoints.
                if method == "monotonic_crf":
                    matches = correspondence.match_queries(
                        ego_segments, exo_segments,
                        _original_pair_segments(dataset.ego[ego_key], ego_target),
                        _original_pair_segments(dataset.exo[exo_key], exo_target),
                        pair_threshold,
                    )
                discrete = correspondence.pairing_counts(detail["reference_pairs"], *matches)
                if discrete is not None:
                    for name in ("tp", "fp", "fn"):
                        pairing_stats[name] += discrete[name]
                    pairing_stats["video_count"] += 1
        if step == 1 or step % 20 == 0 or step == len(loader):
            logging.info("Evaluated %d / %d batches", step, len(loader))

    metrics = score_predictions(results, dataset.ego)
    if pseudo:
        metrics.update(correspondence.pairing_metrics(pairing_stats, pair_threshold))
        metrics["pair_marginal_auprc"] = (
            float(average_precision_score(marginal_labels, marginal_scores)) if len(set(marginal_labels)) > 1 else None
        )
    if output_dir is not None:
        predictions = {"results": results, "version": "VERSION 1.0", "external_data": {"used": True, "details": "TSP"}}
        save_json(output_dir / "predictions.json", predictions)
        save_json(output_dir / "metrics.json", metrics)
        if export_relations:
            save_json(output_dir / "relations.json", {"results_exo": results_exo, "relations": relations})
    return metrics
