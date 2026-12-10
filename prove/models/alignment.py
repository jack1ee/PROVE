"""Reference assignment and correctness aggregation."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .crf import MonotonicCRF


def ordered_dp(segment_score):
    num_ego, num_exo = segment_score.shape
    if num_ego == 0:
        return []
    if num_exo == 0:
        raise ValueError("ordered_reuse_dp requires at least one exo candidate per ego segment.")

    dp = segment_score.new_full((num_ego, num_exo), float("-inf"))
    parent = torch.zeros((num_ego, num_exo), device=segment_score.device, dtype=torch.long)
    dp[0] = segment_score[0]
    for ego_idx in range(1, num_ego):
        prefix_best, prefix_parent = torch.cummax(dp[ego_idx - 1], dim=0)
        dp[ego_idx] = segment_score[ego_idx] + prefix_best
        parent[ego_idx] = prefix_parent

    exo_idx = int(torch.argmax(dp[num_ego - 1]).item())
    assignments = [0] * num_ego
    for ego_idx in range(num_ego - 1, -1, -1):
        assignments[ego_idx] = exo_idx
        if ego_idx > 0:
            exo_idx = int(parent[ego_idx, exo_idx].item())
    return assignments


def monotonic_match(pair_score):
    num_ego, num_exo = pair_score.shape
    if num_ego == 0 or num_exo == 0:
        return []

    # Discrete decoding uses a small CPU lattice with the original tie order.
    scores = pair_score.detach().cpu().numpy()
    dp = np.full((num_ego + 1, num_exo + 1), -np.inf, dtype=scores.dtype)
    prev = [[None for _ in range(num_exo + 1)] for _ in range(num_ego + 1)]
    dp[0, 0] = 0.

    for i in range(num_ego + 1):
        for j in range(num_exo + 1):
            value = dp[i, j]
            if i < num_ego and value > dp[i + 1, j]:
                dp[i + 1, j] = value
                prev[i + 1][j] = (i, j, False)
            if j < num_exo and value > dp[i, j + 1]:
                dp[i, j + 1] = value
                prev[i][j + 1] = (i, j, False)
            if i < num_ego and j < num_exo:
                value = value + scores[i, j]
                if value > dp[i + 1, j + 1]:
                    dp[i + 1, j + 1] = value
                    prev[i + 1][j + 1] = (i, j, True)

    i, j = num_ego, num_exo
    matched_pairs = []
    while i > 0 or j > 0:
        step = prev[i][j]
        if step is None:
            break
        pi, pj, matched = step
        if matched:
            matched_pairs.append((pi, pj))
        i, j = pi, pj
    matched_pairs.reverse()
    return matched_pairs


def straight_through_logits(
    row_probs,
    row_null_prob,
    hard_col,
    hard_is_null,
    pair_mimic_logits,
):
    """Hard/null forward values with the complete soft distribution as surrogate."""
    eps = 1e-6
    # Compute the surrogate in log space so null-winning rows retain gradients.
    tiny = torch.finfo(row_probs.dtype).tiny
    log_row_probs = torch.log(row_probs.clamp_min(tiny))
    log_correct = torch.logsumexp(
        log_row_probs + F.logsigmoid(pair_mimic_logits),
        dim=1,
    )
    log_incorrect_terms = log_row_probs + F.logsigmoid(-pair_mimic_logits)
    log_incorrect = torch.logsumexp(
        torch.cat(
            [torch.log(row_null_prob.clamp_min(tiny)).unsqueeze(1), log_incorrect_terms],
            dim=1,
        ),
        dim=1,
    )
    soft_logits = log_correct - log_incorrect

    safe_col = hard_col.clamp(max=max(0, pair_mimic_logits.shape[1] - 1))
    hard_pair_logits = pair_mimic_logits.gather(1, safe_col.unsqueeze(1)).squeeze(1)
    null_logits = torch.full_like(hard_pair_logits, torch.logit(hard_pair_logits.new_tensor(eps)))
    hard_logits = torch.where(hard_is_null, null_logits, hard_pair_logits)
    return hard_logits.detach() + (soft_logits - soft_logits.detach())


def order_gap(scores):
    def ranks(size):
        return torch.arange(size, device=scores.device, dtype=scores.dtype) / max(1, size - 1)

    return (ranks(scores.shape[0])[:, None] - ranks(scores.shape[1])[None, :]).abs()


def probability_logit(probability):
    return torch.logit(probability.clamp(1e-6, 1 - 1e-6))


@dataclass
class Assignment:
    logits: torch.Tensor
    confidence: torch.Tensor
    valid: torch.Tensor
    pairs: List[Tuple[int, int]]
    weights: torch.Tensor
    diagnostic_scores: torch.Tensor
    null_probability: Optional[torch.Tensor] = None
    viterbi_path: Optional[List[Tuple[int, int]]] = None


def assign_references(method, correspondence, correctness, null_logit, order_weight, training):
    """Aggregate conditional correctness over one temporally sorted query grid."""
    reference = correspondence if correspondence is not None else correctness
    n_ego, n_exo = reference.shape
    rows = torch.arange(n_ego, device=reference.device)
    if not n_ego or not n_exo:
        zero = reference.new_zeros(n_ego)
        return Assignment(zero, zero, zero.bool(), [], reference, reference)

    if method == "correctness_only":
        weights = torch.full_like(correctness, 1 / n_exo)
        logits = probability_logit(correctness.sigmoid().mean(1))
        return Assignment(logits, reference.new_ones(n_ego), rows >= 0, [], weights, weights)

    cost = order_weight * order_gap(correspondence)
    if method == "explicit_metric":
        pairs = monotonic_match(correspondence - cost)
        score = 4 * (correspondence - 0.88)
        weights = torch.zeros_like(score)
        for row, column in pairs:
            weights[row, column] = 1
        confidence = weights.sum(1)
        return Assignment((weights * score).sum(1), confidence, confidence.bool(), pairs, weights, score.sigmoid())

    if method == "ordered_dp":
        competition = F.log_softmax(correspondence, dim=1)
        columns = ordered_dp(competition - cost)
        weights = torch.zeros_like(competition)
        weights[rows, columns] = 1
        return Assignment(
            correctness[rows, columns], competition[rows, columns].exp(), rows >= 0,
            list(enumerate(columns)), weights, competition.exp(),
        )

    if method == "soft_row_no_null":
        weights = F.softmax(correspondence - cost, dim=1)
        logits = probability_logit((weights * correctness.sigmoid()).sum(1))
        return Assignment(logits, reference.new_ones(n_ego), rows >= 0, list(enumerate(weights.argmax(1).tolist())), weights, weights)

    score = (correspondence.clamp(-20, 20) - cost).clamp(-20, 20)
    if method == "monotonic_crf":
        crf = MonotonicCRF()
        _, _, _, weights = crf._monotonic_crf_forward_backward(score)
        viterbi, _ = crf._monotonic_crf_viterbi(score)
        confidence = weights.sum(1)
        valid = confidence > 1e-6
        pairs = list(zip(rows[valid].tolist(), weights.argmax(1)[valid].tolist()))
        logits = probability_logit((weights * correctness.sigmoid()).sum(1))
        return Assignment(logits, confidence, valid, pairs, weights, weights, (1 - confidence).clamp(0, 1), viterbi)

    scores = torch.cat([score, null_logit.to(score).expand(n_ego, 1)], dim=1)
    full = F.softmax(scores, dim=1)
    weights, null = full[:, :-1], full[:, -1]
    columns = scores.argmax(1)
    valid = columns != n_exo
    pairs = list(zip(rows[valid].tolist(), columns[valid].tolist()))
    if method == "hard_argmax":
        if training:
            logits = straight_through_logits(weights, null, columns, ~valid, correctness)
        else:
            hard = correctness[rows, columns.clamp(max=n_exo - 1)]
            logits = torch.where(valid, hard, probability_logit(torch.zeros_like(hard)))
        hard_weights = torch.zeros_like(weights)
        hard_weights[rows[valid], columns[valid]] = 1
        return Assignment(logits, 1 - null, valid, pairs, hard_weights, weights, (~valid).to(null.dtype))

    if method != "soft_row_null":
        raise ValueError(f"Unknown assignment method {method!r}")
    logits = probability_logit((weights * correctness.sigmoid()).sum(1))
    return Assignment(logits, 1 - null, valid, pairs, weights, weights, null)
