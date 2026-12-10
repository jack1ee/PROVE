import itertools
import unittest

import torch

from prove.evaluation import score_predictions
from prove.models.alignment import assign_references, order_gap
from prove.models.crf import MonotonicCRF


class AssignmentTests(unittest.TestCase):
    def test_soft_row_keeps_null_mass(self):
        match = torch.zeros(1, 2)
        correct = torch.full((1, 2), 2.0)
        assigned = assign_references("soft_row_null", match, correct, torch.tensor(0.0), 0.0, False)
        torch.testing.assert_allclose(assigned.weights.sum(1) + assigned.null_probability, torch.ones(1))
        torch.testing.assert_allclose(assigned.logits.sigmoid(), correct.sigmoid().mean(1) * (2 / 3))

    def test_straight_through_null_retains_gradient(self):
        match = torch.tensor([[-1.0, -2.0]], requires_grad=True)
        correct = torch.tensor([[1.0, -1.0]], requires_grad=True)
        null = torch.tensor(1.0, requires_grad=True)
        train = assign_references("hard_argmax", match, correct, null, 0.0, True)
        eval_result = assign_references("hard_argmax", match, correct, null, 0.0, False)
        self.assertFalse(train.valid[0])
        torch.testing.assert_allclose(train.logits, eval_result.logits)
        train.logits.sum().backward()
        for value in (match, correct, null):
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()), 0.0)

    def test_empty_reference_set(self):
        empty = torch.empty(3, 0)
        result = assign_references("soft_row_null", empty, empty, torch.tensor(0.0), .5, False)
        self.assertEqual(result.pairs, [])
        self.assertFalse(result.valid.any())
        self.assertTrue(torch.isfinite(result.logits).all())

    def test_ordered_dp_allows_reuse(self):
        logits = torch.tensor([[0., 9.], [8., 9.], [0., 9.]])
        result = assign_references("ordered_dp", logits, torch.ones_like(logits), None, .5, False)
        self.assertEqual(result.pairs, [(0, 1), (1, 1), (2, 1)])
        self.assertTrue(result.valid.all())

    def test_crf_matches_path_enumeration(self):
        scores = torch.tensor([[.15, -.4], [.9, .2]])
        weights, usage = [], []
        paths = (steps for length in (2, 3, 4) for steps in itertools.product(("e", "x", "m"), repeat=length))
        for path in paths:
            i = j = 0
            matches = torch.zeros_like(scores)
            for step in path:
                if step == "m":
                    if i >= 2 or j >= 2:
                        break
                    matches[i, j] = 1.
                i += step in ("e", "m")
                j += step in ("x", "m")
            else:
                if i == j == 2:
                    weights.append((scores * matches).sum().exp())
                    usage.append(matches)
        normalizer = torch.stack(weights).sum()
        expected = sum(weight * path for weight, path in zip(weights, usage)) / normalizer
        _, _, partition, marginals = MonotonicCRF()._monotonic_crf_forward_backward(scores)
        torch.testing.assert_allclose(partition.exp(), normalizer)
        torch.testing.assert_allclose(marginals, expected)
        result = assign_references("monotonic_crf", scores, torch.ones_like(scores), None, 0., False)
        torch.testing.assert_allclose(result.weights, expected)

    def test_correctness_only_averages_probabilities(self):
        correct = torch.tensor([[4., -1.]])
        result = assign_references("correctness_only", None, correct, None, 0., False)
        torch.testing.assert_allclose(result.logits.sigmoid(), correct.sigmoid().mean(1))
        torch.testing.assert_allclose(order_gap(torch.zeros(1, 2)), torch.tensor([[0., 1.]]))


class MetricTests(unittest.TestCase):
    def test_prediction_ranking_respects_count_and_error_orientation(self):
        predictions = {"sample_FALSE_ego": [
            {"timestamp": [0, 2], "proposal_score": 0.9, "mimic_fine_score": .1, "pred_event_count": 1},
            {"timestamp": [2, 3], "proposal_score": 0.7, "mimic_fine_score": .9, "pred_event_count": 1},
        ]}
        truth = {"sample_FALSE_ego": {"timestamps": [[0, 2], [2, 3]], "sentences": ["F: turn", "T: pick up"]}}
        metrics = score_predictions(predictions, truth)
        self.assertEqual(metrics["fine_auprc_error"], [1., 1., 1.])
        self.assertEqual(metrics["fine_auprc_correct"], [0., 0., 0.])
        self.assertAlmostEqual(metrics["SODA_tIoU"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
