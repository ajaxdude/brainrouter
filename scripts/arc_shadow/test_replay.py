import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import replay  # noqa: E402


def aid(model, control):
    return hashlib.sha256(json.dumps({"control_id": control, "model": model}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


RUNTIME = {
    "models": [{"name": "claude-opus-5.5", "wire": "anthropic/claude-opus-5.5"},
               {"name": "deepseek-v4.1-flash", "wire": "deepseek/deepseek-v4.1-flash"}],
    "actions": [
        {"model": 0, "control_id": "c0", "effort": "default", "level": "none", "arms": []},
        {"model": 1, "control_id": "c1", "effort": "default", "arms": []},
        {"model": 1, "control_id": "c2", "effort": "default", "level": "none", "arms": []},
    ],
}
OPUS, FLASH_DEFAULT, FLASH_NONE = aid("claude-opus-5.5", "c0"), aid("deepseek-v4.1-flash", "c1"), aid("deepseek-v4.1-flash", "c2")


def case(cid, scores, selected, reason="supported_prediction", tokens=50):
    return {"case_id": cid, "expected": {
        "reason": reason, "selected_action_id": selected, "token_count": tokens,
        "actions": [{"action_id": a, "score": s, "available": av, "supported": sp} for a, (s, av, sp) in scores.items()]}}


class ReplayTest(unittest.TestCase):
    def test_action_ids_map_to_model_and_thinking_level(self):
        m = replay.action_map(RUNTIME)
        self.assertEqual(m[OPUS], ("claude-opus-5.5", "none"))
        self.assertEqual(m[FLASH_DEFAULT], ("deepseek-v4.1-flash", "default"))

    def test_replay_reproduces_arc_choice_and_keeps_ties_as_ties(self):
        m = replay.action_map(RUNTIME)
        c = case("t:0", {OPUS: (1.0, True, True), FLASH_NONE: (1.0, True, True), FLASH_DEFAULT: (0.5, True, True)}, FLASH_NONE)
        row = replay.replay_case(c, m)
        self.assertEqual(row["reproduced"], True)
        self.assertEqual(row["arc_tie"], True)
        self.assertEqual(row["brainrouter_advice"], ["none"])

    def test_unsupported_pool_scores_never_become_advice(self):
        m = replay.action_map(RUNTIME)
        c = case("t:1", {OPUS: (0.2, True, True), FLASH_NONE: (0.9, True, False), FLASH_DEFAULT: (0.8, True, False)}, OPUS)
        row = replay.replay_case(c, m)
        self.assertEqual((row["pool_available"], row["pool_supported"]), (True, False))
        self.assertIsNone(row["brainrouter_advice"])
        self.assertEqual(row["arc_model"], "claude-opus-5.5")

    def test_wrong_recorded_choice_is_not_reproduced_and_hold_is_excluded(self):
        m = replay.action_map(RUNTIME)
        self.assertFalse(replay.replay_case(case("t:2", {OPUS: (1.0, True, True), FLASH_NONE: (0.1, True, True)}, FLASH_NONE), m)["reproduced"])
        unsupported_top = replay.replay_case(case("t:4", {OPUS: (9.0, True, False), FLASH_NONE: (0.1, True, True)}, FLASH_NONE), m)
        self.assertEqual((unsupported_top["reproduced"], unsupported_top["arc_tie"]), (True, False))
        held = replay.replay_case(case("t:3", {OPUS: (1.0, True, True), FLASH_NONE: (0.5, True, True)}, OPUS, reason="scheduled_model_hold"), m)
        self.assertEqual((held["reproduced"], held["brainrouter_advice"], held["pool_supported"]), (None, None, False))
        self.assertEqual(replay.summarize([held])["excluded_schedule_hold"], 1)

    def test_policies_and_summary(self):
        m = replay.action_map(RUNTIME)
        rows = [replay.replay_case(case("a:0", {OPUS: (1.0, True, True), FLASH_NONE: (0.6, True, True), FLASH_DEFAULT: (0.4, True, True)}, OPUS, tokens=40), m),
                replay.replay_case(case("a:1", {OPUS: (1.0, True, True)}, OPUS, tokens=400), m)]
        self.assertEqual([r["rule"] for r in rows], ["none", "default"])
        self.assertEqual(rows[0]["current"], "default")
        s = replay.summarize(rows)
        self.assertEqual(s["cases"], 2)
        self.assertEqual(s["pool_supported"], 1)
        self.assertEqual(s["advice_differs_from_current"], 1)
        self.assertEqual(s["advice_matches_rule"], 1)
        self.assertEqual(s["arc_prefers_model_outside_pool"], 2)
        self.assertEqual(s["outcomes"], "unmeasured")

    def test_unmapped_action_ids_are_refused(self):
        with self.assertRaises(ValueError):
            replay.replay_case(case("u:0", {"f" * 64: (1.0, True, True)}, "f" * 64), replay.action_map(RUNTIME))

    def test_pinned_files_must_match_their_hash(self):
        with tempfile.TemporaryDirectory() as d:
            for name in replay.PINNED:
                with open(os.path.join(d, os.path.basename(name)), "w") as f:
                    f.write("tampered")
            with self.assertRaises(ValueError):
                replay.load_pinned(d, fetch=False)

    def test_a_bad_download_leaves_no_cache_entry(self):
        class Bad:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b"not the pinned bytes"
        with tempfile.TemporaryDirectory() as d, mock.patch.object(replay.urllib.request, "urlopen", lambda *a, **k: Bad()):
            cache = os.path.join(d, "new-cache")
            with self.assertRaises(ValueError):
                replay.load_pinned(cache)
            self.assertFalse(os.path.exists(cache) and os.listdir(cache))

    def test_cli_refuses_an_unverified_cache_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "replay.py"), "--cache", d, "--offline"],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("missing pinned file", p.stderr)


if __name__ == "__main__":
    unittest.main()
