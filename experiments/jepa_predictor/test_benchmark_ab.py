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

    def test_benchmark_compares_all_four_policies(self):
        result = run_benchmark()
        self.assertEqual(
            [row["policy"] for row in result["results"]],
            [
                "A_TMP_baseline",
                "B_predictor_advisory",
                "C_predictor_with_fallback",
                "D_openroko_symbolic_control",
            ],
        )
        self.assertEqual({row["tasks"] for row in result["results"]}, {60})
        baseline, predictor, guarded, openroko = result["results"]
        self.assertGreater(predictor["success_rate"], baseline["success_rate"])
        self.assertGreater(guarded["success_rate"], baseline["success_rate"])
        self.assertEqual(predictor["success_rate"], 1.0)
        self.assertEqual(guarded["success_rate"], 1.0)
        self.assertEqual(openroko["success_rate"], guarded["success_rate"])
        self.assertEqual(
            openroko["top1_oracle_accuracy"], guarded["top1_oracle_accuracy"]
        )
        self.assertEqual(
            openroko["mean_prediction_error_l2"],
            guarded["mean_prediction_error_l2"],
        )

    def test_openroko_control_preserves_c_decisions(self):
        control = run_benchmark()["openroko_control"]
        self.assertTrue(control["decisions_identical_to_C"])
        self.assertEqual(control["decision_count"], 60)
        self.assertEqual(control["compiled_action_count"], 3)
        self.assertEqual(control["calls_per_pass"], 5)
        self.assertEqual(control["execution_passes_per_task"], 1)
        self.assertTrue(control["recurrent_marker_declared"])

    def test_predictor_and_fallback_beat_no_evidence_case_safely(self):
        result = run_benchmark()
        cold = result["cold_start"]
        self.assertTrue(cold["fallback_applied"])
        self.assertEqual(cold["reason"], "insufficient_evidence")
        self.assertTrue(cold["candidate_order_preserved"])

    def test_state_dependent_dynamics_expose_mean_delta_failure(self):
        result = run_benchmark()
        stress = result["state_dependent_stress"]
        self.assertEqual(stress["oracle_action"], "code")
        self.assertTrue(stress["baseline_success"])
        self.assertFalse(stress["predictor_success"])
        self.assertTrue(stress["guarded_predictor_success"])
        self.assertTrue(stress["fallback_applied"])
        self.assertGreater(stress["predictor_code_error_l2"], 0.0)


if __name__ == "__main__":
    unittest.main()
