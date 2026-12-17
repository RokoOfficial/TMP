"""Tests for the TMP advisory adapter; run with unittest discover."""
import unittest

from predictor import TransitionPredictor
from tmp_adapter import TMPPredictionAdapter


class TMPPredictionAdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = TransitionPredictor()
        self.model.observe((0, 0), "move_x", (1, 0))
        self.model.observe((1, 0), "move_x", (2, 0))
        self.model.observe((0, 0), "move_y", (0, 1))
        self.model.observe((0, 1), "move_y", (0, 2))
        self.adapter = TMPPredictionAdapter(self.model, min_observations=2)

    def test_ranks_only_authorized_candidates(self):
        original = (("move_y", 0.7), ("move_x", 0.3))
        result = self.adapter.rank((0, 0), (2, 0), original)
        self.assertTrue(result.applied)
        self.assertEqual(result.candidates, (("move_x", 0.3), ("move_y", 0.7)))
        self.assertEqual({name for name, _ in result.candidates},
                         {name for name, _ in original})

    def test_falls_back_when_evidence_is_insufficient(self):
        original = (("move_x", 0.7), ("unseen", 0.3))
        result = self.adapter.rank((0, 0), (2, 0), original)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "insufficient_evidence")
        self.assertEqual(result.candidates, original)

    def test_empty_candidates_fall_back(self):
        result = self.adapter.rank((0, 0), (1, 1), ())
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "empty_candidate_set")

    def test_duplicate_candidates_fall_back(self):
        original = (("move_x", 0.5), ("move_x", 0.5))
        result = self.adapter.rank((0, 0), (1, 0), original)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "duplicate_candidate")
        self.assertEqual(result.candidates, original)

    def test_high_transition_uncertainty_falls_back(self):
        model = TransitionPredictor()
        model.observe((1, 0), "stateful", (4, 0))
        model.observe((-1, 0), "stateful", (-2, 0))
        model.observe((0, 0), "stable", (0, 1))
        model.observe((0, 1), "stable", (0, 2))
        adapter = TMPPredictionAdapter(model, min_observations=2, max_uncertainty=0.5)
        original = (("stateful", 0.6), ("stable", 0.4))
        result = adapter.rank((1, 0), (4, 0), original)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "high_model_uncertainty")
        self.assertEqual(result.candidates, original)

    def test_invalid_dimension_falls_back(self):
        original = (("move_x", 0.5), ("move_y", 0.5))
        result = self.adapter.rank((0, 0, 0), (1, 0, 0), original)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "prediction_unavailable")
        self.assertEqual(result.candidates, original)


if __name__ == "__main__":
    unittest.main()
