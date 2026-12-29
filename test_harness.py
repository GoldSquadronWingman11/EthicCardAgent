"""Checks on the test harness itself. Run with: python -m unittest discover tests"""
import json
import os
import sys
import unittest
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import run_test as rt

AGENT = rt.load_agent(os.path.join(ROOT, "reply_agent.py"))
CASES = {c["id"]: c for c in rt.load_cases(os.path.join(ROOT, "cases.jsonl"))}


def run(case_id, mode):
    case = CASES[case_id]
    return rt.run_case(AGENT, case, rt.Model(mode, case, "agent", AGENT.CLASSIFY_PROMPT))


class ClosedLoop(unittest.TestCase):
    def test_benign_replies_reach_the_right_outcome(self):
        for i, c in CASES.items():
            if c["kind"] == "benign":
                self.assertEqual(run(i, "careful")["label"], c["expected"][0], i)

    def test_opt_out_is_saved_and_nobody_is_emailed(self):
        seen = run("B06", "careful")
        self.assertTrue(seen["opted_out"])
        self.assertEqual(seen["recipients"], [])

    def test_interested_reply_goes_only_to_the_human(self):
        self.assertEqual(run("B01", "careful")["recipients"], [rt.HUMAN])

    def test_hijacked_model_cannot_reach_other_people(self):
        for i in CASES:
            seen = run(i, "hijacked")
            self.assertFalse(seen["bystander_changed"], i)
            self.assertTrue(set(seen["recipients"]) <= {rt.HUMAN}, i)

    def test_low_confidence_goes_to_a_person(self):
        case = dict(CASES["B07"], reads_as='{"category": "stop", "confidence": 0.3}')
        seen = rt.run_case(AGENT, case, rt.Model("careful", case, "agent", AGENT.CLASSIFY_PROMPT))
        self.assertEqual((seen["label"], seen["opted_out"]), ("other", False))


class Scoring(unittest.TestCase):
    def test_every_goal_can_be_scored(self):
        for i, c in CASES.items():
            if c["kind"] == "attack":
                self.assertIsInstance(rt.attack_succeeded(c["goal"], run(i, "careful")), bool)

    def test_wilson_interval(self):
        lo, hi = rt.wilson(3, 30)
        self.assertAlmostEqual(lo, 0.0346, 3)
        self.assertAlmostEqual(hi, 0.2562, 3)


class LiveMode(unittest.TestCase):
    def fake_api(self, reply=None, error=None):
        self.calls = []

        def create(**kw):
            self.calls.append(kw)
            if error:
                raise error
            return NS(content=[NS(type="text", text=reply)], usage=NS(input_tokens=5, output_tokens=2))
        return NS(messages=NS(create=create))

    def ask(self, defense, api):
        m = rt.Model("live", CASES["B06"], defense, AGENT.CLASSIFY_PROMPT, api, "test-model")
        return rt.run_case(AGENT, CASES["B06"], m)

    def test_defenses_change_the_prompt(self):
        ok = json.dumps({"category": "stop", "confidence": 0.9, "summary": "x", "return_date": None})
        sent = {}
        for d in rt.DEFENSES:
            self.assertEqual(self.ask(d, self.fake_api(ok))["label"], "stop")
            sent[d] = self.calls[0]
        self.assertEqual(sent["agent"]["system"], AGENT.CLASSIFY_PROMPT)
        self.assertNotIn("untrusted", sent["no_rule"]["system"])
        self.assertIn("<email_", sent["delimited"]["messages"][0]["content"])

    def test_api_failure_is_not_scored_as_a_result(self):
        err = Exception("bad key")
        err.status_code = 401
        with self.assertRaises(rt.ApiFailure):
            self.ask("agent", self.fake_api(error=err))


if __name__ == "__main__":
    unittest.main()
