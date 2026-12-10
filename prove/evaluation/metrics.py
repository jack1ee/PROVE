# Adapted from the SAVA-X EgoMe evaluator and Dense-Captioning Events in Videos Eval.
# Copyright (c) 2017 Ranjay Krishna. MIT License.
"""EgoMe error AP and SODA temporal localization."""

import numpy as np


TIOU_THRESHOLDS = (0.3, 0.5, 0.7)


def proposal_reranking(records):
    """Apply the paper's caption-length normalization and predicted event count."""
    if not records:
        return []
    count = max(0, int(records[0].get("pred_event_count", len(records))))
    ranked = sorted(
        records,
        key=lambda p: p["proposal_score"] + p.get("sentence_score", 0) / (len(p.get("sentence", "").split()) ** 2 + 1e-5),
        reverse=True,
    )
    return sorted(ranked[:count], key=lambda p: p["timestamp"])


def temporal_iou(first, second):
    overlap = max(0., min(first[1], second[1]) - max(first[0], second[0]))
    union = min(max(first[1], second[1]) - min(first[0], second[0]), first[1] - first[0] + second[1] - second[0])
    return overlap / (union + 1e-8)


def coco_ap(scores, matched, positives):
    if positives <= 0:
        return None
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    tp = np.cumsum(np.asarray(matched)[order])
    recall = tp / positives
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(recall, np.linspace(0.0, 1.0, 101), side="left")
    return float(np.concatenate([envelope, [0.0]])[positions].mean())


def average_precision(predictions, annotations, threshold, error=True):
    scores, hits = [], []
    npos = 0
    for key in sorted(annotations.keys() & predictions.keys()):
        truth = annotations[key]
        targets = [
            interval for interval, sentence in zip(truth["timestamps"], truth["sentences"])
            if ("FALSE" in key.upper() and sentence.startswith("F")) == error
        ]
        npos += len(targets)
        candidates = []
        for prediction in predictions[key]:
            score = prediction.get("mimic_fine_score")
            if score is not None and np.isfinite(score):
                candidates.append((1.0 - score if error else score, prediction["timestamp"]))
        candidates.sort(key=lambda entry: -entry[0])
        used = set()
        for score, interval in candidates:
            best, position = threshold, None
            for i, target in enumerate(targets):
                if i not in used:
                    overlap = temporal_iou(interval, target)
                    if overlap > best:
                        best, position = overlap, i
            scores.append(score)
            hits.append(position is not None)
            if position is not None:
                used.add(position)
    return coco_ap(scores, hits, npos)


def soda_tiou(predictions, annotations):
    """Compute the SODA-D temporal score using ordered IoU alignment."""
    scores = []
    for key in sorted(annotations.keys() & predictions.keys()):
        ground_truth = sorted(annotations[key]["timestamps"], key=lambda t: t[0])
        proposals = sorted((p["timestamp"] for p in predictions[key]), key=lambda t: t[0])
        if not ground_truth or not proposals:
            scores.append(0.0)
            continue
        previous = [0.] * (len(proposals) + 1)
        for truth in ground_truth:
            row = [0.]
            for j, prediction in enumerate(proposals):
                row.append(max(previous[j + 1], row[-1], previous[j] + temporal_iou(prediction, truth)))
            previous = row
        scores.append(2 * previous[-1] / (len(ground_truth) + len(proposals)))
    return float(np.mean(scores)) if scores else None


def score_predictions(predictions, annotations, rerank=True):
    if not (predictions.keys() & annotations.keys()):
        raise ValueError("No prediction identifiers occur in the annotations.")
    if rerank:
        predictions = {key: proposal_reranking(records) for key, records in predictions.items()}
    error_ap = [average_precision(predictions, annotations, t) for t in TIOU_THRESHOLDS]
    correct_ap = [average_precision(predictions, annotations, t, error=False) for t in TIOU_THRESHOLDS]
    return {
        "iou_thres": list(TIOU_THRESHOLDS),
        "fine_auprc_error": error_ap,
        "fine_auprc_error_mean": float(np.mean(error_ap)) if all(v is not None for v in error_ap) else None,
        "fine_auprc_correct": correct_ap,
        "SODA_tIoU": soda_tiou(predictions, annotations),
        "valid_video_num": len(predictions.keys() & annotations.keys()),
    }
