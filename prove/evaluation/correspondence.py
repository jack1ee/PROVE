"""Pseudo-correspondence metrics for retained query pairs."""

import numpy as np


def segment_tiou(first, second):
    overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    union = max(0.0, first[1] - first[0]) + max(0.0, second[1] - second[0]) - overlap
    return overlap / union if union > 0 else 0.0


def timestamps_from_boxes(boxes, duration):
    """Convert normalized center-width boxes to clipped time intervals."""
    boxes = boxes.detach().float().cpu().numpy()
    duration = float(duration)
    centers, widths = boxes.T
    starts = np.clip((centers - widths / 2.0) * duration, 0.0, duration)
    ends = np.clip((centers + widths / 2.0) * duration, 0.0, duration)
    return list(zip(starts.tolist(), ends.tolist()))


def query_pair_ids(query_segments, pair_segments, threshold):
    resolved = {}
    for query, prediction in query_segments.items():
        best_pair, best_iou = None, -1.0
        for pair, interval in pair_segments.items():
            overlap = segment_tiou(prediction, interval)
            if overlap > best_iou:
                best_pair, best_iou = pair, overlap
        if best_pair is not None and best_iou >= threshold:
            resolved[query] = best_pair
    return resolved


def target_pair_segments(target, duration):
    segments = {}
    for pair, interval in zip(target["pair_step_id"].tolist(), timestamps_from_boxes(target["boxes"], duration)):
        if pair >= 0:
            segments.setdefault(pair, interval)
    return segments


def match_queries(ego_segments, exo_segments, ego_pairs, exo_pairs, threshold):
    shared_pairs = ego_pairs.keys() & exo_pairs.keys()
    left = query_pair_ids(ego_segments, {pair: ego_pairs[pair] for pair in shared_pairs}, threshold)
    right = query_pair_ids(exo_segments, {pair: exo_pairs[pair] for pair in shared_pairs}, threshold)
    return left, right, shared_pairs


def pairing_counts(references, ego_matches, exo_matches, expected):
    if not expected:
        return None
    recovered = {
        ego_matches[ego] for ego, exo in references
        if ego in ego_matches and ego_matches[ego] == exo_matches.get(exo)
    }
    return {"tp": len(recovered), "fp": len(references) - len(recovered), "fn": len(expected - recovered)}


def pairing_metrics(counts, threshold):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pairing_precision": precision,
        "pairing_recall": recall,
        "pairing_f1": f1,
        "pairing_tp": tp,
        "pairing_fp": fp,
        "pairing_fn": fn,
        "pairing_num_videos": counts["video_count"],
        "pairing_tiou_threshold": threshold,
    }


def marginal_examples(relation, ego_matches, exo_matches):
    labels, scores = [], []
    marginals = np.asarray(relation["diagnostic_scores"], dtype=np.float32)
    for row, ego_query in enumerate(relation["ego_query_ids"]):
        ego_pair = ego_matches.get(ego_query)
        if ego_pair is None:
            continue
        for column, exo_query in enumerate(relation["exo_query_ids"]):
            exo_pair = exo_matches.get(exo_query)
            if exo_pair is not None:
                labels.append(int(ego_pair == exo_pair))
                scores.append(float(marginals[row, column]))
    return labels, scores
