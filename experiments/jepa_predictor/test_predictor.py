"""Run with: python -m unittest discover -s experiments/jepa_predictor -p 'test_*.py'"""
import unittest

from predictor import CandidatePlanner, LatentStateEncoder, TransitionPredictor


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.model = TransitionPredictor()
        self.model.observe((0, 0), "move_x", (1, 0))
        self.model.observe((1, 0), "move_x", (2, 0))
        self.model.observe((0, 0), "move_y", (0, 1))
        self.model.observe((0, 1), "move_y", (0, 2))

    def test_learns_mean_action_delta(self):
        self.assertEqual(self.model.predict((2, 2), "move_x"), (3.0, 2.0))

    def test_planner_ranks_toward_goal(self):
        ranked = CandidatePlanner(self.model).rank((0, 0), (2, 0), ["move_y", "move_x"])
        self.assertEqual(ranked[0].action, "move_x")
        self.assertLess(ranked[0].energy, ranked[1].energy)

    def test_encoder_normalizes_numeric_features(self):
        state = LatentStateEncoder().encode((3, 4))
        self.assertEqual(state.values, (0.6, 0.8))

    def test_unknown_action_fails_closed(self):
        with self.assertRaises(KeyError):
            self.model.predict((0, 0), "unknown")

    def test_stationary_action_has_zero_empirical_uncertainty(self):
        self.assertAlmostEqual(self.model.uncertainty("move_x"), 0.0)

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.model.observe((0, 0), "bad", (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
