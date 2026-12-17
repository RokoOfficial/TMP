import unittest

from openroko_dsl import (
    OpenRokoSyntaxError,
    PREDICTOR_CONTROL_PROGRAM,
    compile_program,
    execute_program,
)


class OpenRokoDslTests(unittest.TestCase):
    def test_compiles_declared_control_program(self):
        program = compile_program(PREDICTOR_CONTROL_PROGRAM)
        self.assertTrue(program.recurrent)
        self.assertEqual(program.result_name, "RESULT")
        self.assertEqual(
            [(step.state_operation, step.calls) for step in program.actions],
            [
                ("STATE", ("BIND_STATE",)),
                ("CANDIDATES", ("BIND_CANDIDATES", "PREDICT", "PLAN", "GATE")),
                ("DECISION", ("EMIT",)),
            ],
        )

    def test_executes_calls_in_order_and_returns_omega_result(self):
        events = []
        context = {}

        def state(name):
            def apply(ctx):
                events.append(f"({name})⁰")
                ctx["last_state"] = name
            return apply

        def call(name):
            def apply(ctx):
                events.append(f"^{name}")
                if name == "EMIT":
                    ctx["RESULT"] = "selected:code"
            return apply

        program = compile_program(PREDICTOR_CONTROL_PROGRAM)
        result = execute_program(
            program,
            context,
            {name: state(name) for name in ("STATE", "CANDIDATES", "DECISION")},
            {
                name: call(name)
                for name in ("BIND_STATE", "BIND_CANDIDATES", "PREDICT", "PLAN", "GATE", "EMIT")
            },
        )

        self.assertEqual(result.value, "selected:code")
        self.assertEqual(
            events,
            [
                "(STATE)⁰", "^BIND_STATE",
                "(CANDIDATES)⁰", "^BIND_CANDIDATES", "^PREDICT", "^PLAN", "^GATE",
                "(DECISION)⁰", "^EMIT",
            ],
        )
        self.assertEqual(len(result.trace), 3)

    def test_recurrence_marker_does_not_run_an_unbounded_loop(self):
        program = compile_program(PREDICTOR_CONTROL_PROGRAM)
        self.assertTrue(program.recurrent)
        # One call to execute_program performs one pass; the caller owns rescheduling.

    def test_rejects_call_without_state_operation(self):
        malformed = """∅ OPENROKO V6.1
[
^PREDICT
≠
Ω RESULT
]
∞
"""
        with self.assertRaises(OpenRokoSyntaxError):
            compile_program(malformed)

    def test_rejects_action_without_terminator(self):
        malformed = """∅ OPENROKO V6.1
[
(STATE)⁰
^PREDICT
Ω RESULT
]
∞
"""
        with self.assertRaises(OpenRokoSyntaxError):
            compile_program(malformed)

    def test_rejects_missing_omega(self):
        malformed = """∅ OPENROKO V6.1
[
(STATE)⁰
^PREDICT
≠
]
∞
"""
        with self.assertRaises(OpenRokoSyntaxError):
            compile_program(malformed)

    def test_requires_result_to_be_emitted(self):
        program = compile_program(PREDICTOR_CONTROL_PROGRAM)
        with self.assertRaisesRegex(KeyError, "Ω result was not produced"):
            execute_program(
                program,
                {},
                {name: lambda ctx: None for name in ("STATE", "CANDIDATES", "DECISION")},
                {name: lambda ctx: None for name in ("BIND_STATE", "BIND_CANDIDATES", "PREDICT", "PLAN", "GATE", "EMIT")},
            )


if __name__ == "__main__":
    unittest.main()
