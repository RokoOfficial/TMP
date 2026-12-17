import unittest

from benchmark_ab import make_predictor, make_tasks, run_benchmark


class ABCTest(unittest.TestCase):
    def test_dataset_is_held_out_and_deterministic(self):
        self.assertEqual(make_tasks(), make_tasks())
        self.assertEqual(len(make_tasks()), 60)

    def test_predictor_learns_each_action_transition(self):
        model = make_predictor()
        self.assertEqual(model.observations("code"), 5)
        self.assertEqual(model.predict((0.0, 0.0), "texto"), (0.0, 1.0))

    def test_benchmark_compares_all_three_policies(self):
        result = run_benchmark()
        self.assertEqual(
            [row["policy"] for row in result["results"]],
            ["A_TMP_baseline", "B_predictor_advisory", "C_predictor_with_fallback"],
        )
        self.assertEqual({row["tasks"] for row in result["results"]}, {60})
        baseline, predictor, guarded = result["results"]
        self.assertGreater(predictor["success_rate"], baseline["success_rate"])
        self.assertGreater(guarded["success_rate"], baseline["success_rate"])
        self.assertEqual(predictor["success_rate"], 1.0)
        self.assertEqual(guarded["success_rate"], 1.0)

    def test_predictor_and_fallback_beat_no_evidence_case_safely(self):
        result = run_benchmark()
        cold = result["cold_start"]
        self.assertTrue(cold["fallback_applied"])
        self.assertEqual(cold["reason"], "insufficient_evidence")
        self.assertTrue(cold["candidate_order_preserved"])


if __name__ == "__main__":
    unittest.main()
