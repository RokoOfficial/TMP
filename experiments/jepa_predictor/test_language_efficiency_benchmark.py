import json
import unittest

from language_efficiency_benchmark import (
    CASES,
    build_prompt,
    parse_structured_output,
    run_model_trials,
    static_profile,
)


class LanguageEfficiencyBenchmarkTests(unittest.TestCase):
    def test_paired_prompts_share_same_output_contract(self):
        for case in CASES:
            natural = build_prompt(case, "natural_language")
            symbolic = build_prompt(case, "openroko")
            self.assertEqual(natural.split("TASK:", 1)[0], symbolic.split("TASK:", 1)[0])
            self.assertIn(case.natural_language, natural)
            self.assertIn(case.openroko(), symbolic)

    def test_static_profile_validates_all_symbolic_annotations(self):
        report = static_profile()
        self.assertEqual(report["cases"], len(CASES))
        self.assertTrue(report["all_dsl_annotations_valid"])
        self.assertFalse(report["tokenizer_supplied"])
        self.assertIsNone(report["totals"]["openroko"]["token_count"])
        self.assertIsNone(report["totals"]["natural_language"]["token_count"])

    def test_parser_rejects_non_json_output(self):
        with self.assertRaises(json.JSONDecodeError):
            parse_structured_output("not json")

    def test_model_runner_protocol_compares_same_runner_on_both_prompts(self):
        case = CASES[0]
        calls = []

        def deterministic_stub(prompt):
            calls.append(prompt)
            return json.dumps(case.expected())

        report = run_model_trials(
            deterministic_stub,
            cases=(case,),
            repetitions=2,
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(report["summary"]["natural_language"]["exact_match_rate"], 1.0)
        self.assertEqual(report["summary"]["openroko"]["exact_match_rate"], 1.0)
        self.assertEqual(report["summary"]["natural_language"]["trials"], 2)
        self.assertEqual(report["summary"]["openroko"]["trials"], 2)
        self.assertEqual(report["paired_summary"]["ties"], 2)
        self.assertEqual(report["paired_summary"]["openroko_exact_match_wins"], 0)

    def test_invalid_model_output_is_counted_as_failure(self):
        case = CASES[0]
        report = run_model_trials(
            lambda _prompt: "I think the answer is probably correct.",
            cases=(case,),
            repetitions=1,
        )
        self.assertEqual(report["summary"]["natural_language"]["valid_json_rate"], 0.0)
        self.assertEqual(report["summary"]["openroko"]["exact_match_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
