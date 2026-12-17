import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from apply_brainrouter_config import edit

SAMPLE = """review:
  max_iterations: 5
  fallback_chain:
    - cloud/deepinfra/deepseek
  # comment kept
  allow_local_fallback: true
bridge:
  x: 1
cloud:
  fallback_chain:
    - cloud/deepinfra/deepseek
  local_fallback: true
"""

class Apply(unittest.TestCase):
    def test_appends_cpu_and_turns_local_fallback_off(self):
        out = edit(SAMPLE, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertEqual(out.count("    - cloud/cpu/cpu-review"), 2)
        self.assertIn("- cloud/deepinfra/deepseek\n    - cloud/cpu/cpu-review", out)
        self.assertIn("allow_local_fallback: false", out)
        self.assertIn("  local_fallback: false", out)
        self.assertNotIn(": true", out)
        self.assertIn("# comment kept", out)

    def test_matches_the_policy_fixture_the_router_test_runs(self):
        # tests/review_fallback_test.rs routes on this exact output.
        fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)), "applied_policy.yaml")
        self.assertEqual(edit(SAMPLE, "cloud/cpu/cpu-review", "2026-12-14"), open(fixture).read())

    def test_refuses_a_chain_with_another_member(self):
        crucible = SAMPLE.replace("    - cloud/deepinfra/deepseek\n  local_fallback", "    - cloud/deepinfra/deepseek\n    - cloud/crucible/glm\n  local_fallback")
        self.assertIn("cloud/crucible/glm", crucible)
        with self.assertRaises(ValueError) as caught:
            edit(crucible, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertIn("cloud/crucible/glm", str(caught.exception))

    def test_idempotent(self):
        once = edit(SAMPLE, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertEqual(edit(once, "cloud/cpu/cpu-review", "2026-12-14"), once)

    def test_replaces_an_older_cpu_member(self):
        once = edit(SAMPLE, "cloud/cpu/old", "2026-12-14")
        twice = edit(once, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertNotIn("cloud/cpu/old", twice)
        self.assertEqual(twice.count("cloud/cpu/cpu-review"), 2)

if __name__ == "__main__":
    unittest.main()
