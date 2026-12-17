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
        for between in ("", "  # a comment inside the list\n", "\n"):
            crucible = SAMPLE.replace("    - cloud/deepinfra/deepseek\n  local_fallback",
                                      f"    - cloud/deepinfra/deepseek\n{between}    - cloud/crucible/glm\n  local_fallback")
            self.assertIn("cloud/crucible/glm", crucible)
            with self.assertRaises(ValueError) as caught:
                edit(crucible, "cloud/cpu/cpu-review", "2026-12-14")
            self.assertIn("cloud/crucible/glm", str(caught.exception), repr(between))

    def test_refuses_a_flag_that_only_looks_false(self):
        tricky = SAMPLE.replace("  local_fallback: true", "  local_fallback: true # set to false")
        with self.assertRaises(ValueError):
            edit(tricky, "cloud/cpu/cpu-review", "2026-12-14")

    def test_refuses_a_deepinfra_hop_without_a_bindable_model(self):
        for bad in ("cloud/deepinfra/", "cloud/deepinfra/auto", "cloud/deepinfra/cloud/x", '"cloud/deepinfra/a b"'):
            broken = SAMPLE.replace("    - cloud/deepinfra/deepseek\n  local_fallback", f"    - {bad}\n  local_fallback")
            self.assertNotEqual(broken, SAMPLE)
            with self.assertRaises(ValueError, msg=bad):
                edit(broken, "cloud/cpu/cpu-review", "2026-12-14")

    def test_refuses_a_deepinfra_id_past_the_routers_limit(self):
        long = "cloud/deepinfra/" + "m" * 503  # `deepinfra/` + 503 = 513 bytes
        broken = SAMPLE.replace("    - cloud/deepinfra/deepseek\n  local_fallback", f"    - {long}\n  local_fallback")
        with self.assertRaises(ValueError):
            edit(broken, "cloud/cpu/cpu-review", "2026-12-14")

    def test_refuses_a_chain_holding_the_triage_route(self):
        triage = SAMPLE.replace("  local_fallback: true\n", "  local_fallback: true\n  triage_model: cloud/cpu/cpu-review\n")
        with self.assertRaises(ValueError) as caught:
            edit(triage, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertIn("triage", str(caught.exception))

    def test_refuses_duplicate_keys(self):
        dup = SAMPLE.replace("  local_fallback: true\n", "  local_fallback: true\n  local_fallback: false\n")
        with self.assertRaises(ValueError) as caught:
            edit(dup, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertIn("duplicate", str(caught.exception))

    def test_refuses_a_cpu_model_id_past_the_routers_limit(self):
        import tempfile
        import apply_brainrouter_config as apply
        path = os.path.join(tempfile.mkdtemp(), "a.yaml")
        open(path, "w").write(SAMPLE)
        with self.assertRaises(SystemExit):
            apply.main(["m" * 509, path])  # `cpu/` + 509 = 513 bytes
        self.assertEqual(open(path).read(), SAMPLE)

    def test_a_rejected_second_file_leaves_the_first_unchanged(self):
        import tempfile
        from apply_brainrouter_config import main
        tmp = tempfile.mkdtemp()
        good, bad = os.path.join(tmp, "a.yaml"), os.path.join(tmp, "b.yaml")
        open(good, "w").write(SAMPLE)
        open(bad, "w").write(SAMPLE.replace("    - cloud/deepinfra/deepseek\n  local_fallback", "    - cloud/crucible/glm\n  local_fallback"))
        for argv in (["--check", "cpu-review", good, bad], ["cpu-review", good, bad]):
            with self.assertRaises(SystemExit):
                main(argv)
            self.assertEqual(open(good).read(), SAMPLE)

    def test_idempotent(self):
        once = edit(SAMPLE, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertEqual(edit(once, "cloud/cpu/cpu-review", "2026-12-14"), once)

    def test_replaces_an_older_cpu_member(self):
        once = edit(SAMPLE, "cloud/cpu/old", "2026-12-14")
        twice = edit(once, "cloud/cpu/cpu-review", "2026-12-14")
        self.assertNotIn("cloud/cpu/old", twice)
        self.assertEqual(twice.count("cloud/cpu/cpu-review"), 2)

class Writes(unittest.TestCase):
    def test_a_failed_second_write_restores_the_first(self):
        import tempfile
        from unittest import mock
        import apply_brainrouter_config as apply
        tmp = tempfile.mkdtemp()
        a, b = os.path.join(tmp, "a.yaml"), os.path.join(tmp, "b.yaml")
        open(a, "w").write(SAMPLE); open(b, "w").write(SAMPLE)
        real, calls = os.replace, []
        def flaky(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("disk full")
            real(src, dst)
        with mock.patch.object(apply.os, "replace", flaky), self.assertRaises(SystemExit):
            apply.main(["cpu-review", a, b])
        self.assertEqual(open(a).read(), SAMPLE)
        self.assertEqual(open(b).read(), SAMPLE)
        self.assertEqual(sorted(os.listdir(tmp)), ["a.yaml", "b.yaml"])

    def test_a_failed_restore_keeps_its_original_and_says_so(self):
        import tempfile
        from unittest import mock
        import apply_brainrouter_config as apply
        tmp = tempfile.mkdtemp()
        a, b = os.path.join(tmp, "a.yaml"), os.path.join(tmp, "b.yaml")
        open(a, "w").write(SAMPLE); open(b, "w").write(SAMPLE)
        real, calls = os.replace, []
        def flaky(src, dst):
            calls.append(dst)
            if len(calls) >= 2:
                raise OSError("disk gone")
            real(src, dst)
        with mock.patch.object(apply.os, "replace", flaky), self.assertRaises(SystemExit) as caught:
            apply.main(["cpu-review", a, b])
        self.assertIn("NOT restored", str(caught.exception.code))
        self.assertIn(a, str(caught.exception.code))
        self.assertEqual(open(a + ".cpu-review.orig").read(), SAMPLE)
        self.assertEqual(open(b).read(), SAMPLE)

    def test_a_cleanup_failure_does_not_hide_the_rollback_report(self):
        import tempfile
        from unittest import mock
        import apply_brainrouter_config as apply
        tmp = tempfile.mkdtemp()
        a, b = os.path.join(tmp, "a.yaml"), os.path.join(tmp, "b.yaml")
        open(a, "w").write(SAMPLE); open(b, "w").write(SAMPLE)
        real, calls = os.replace, []
        def flaky(src, dst):
            calls.append(dst)
            if len(calls) >= 2:
                raise OSError("read-only file system")
            real(src, dst)
        def no_unlink(path):
            raise OSError("read-only file system")
        with mock.patch.object(apply.os, "replace", flaky), mock.patch.object(apply.os, "unlink", no_unlink), \
                self.assertRaises(SystemExit) as caught:
            apply.main(["cpu-review", a, b])
        self.assertIn("NOT restored", str(caught.exception.code))
        self.assertIn(a, str(caught.exception.code))

    def test_keeps_permissions_and_symlinks(self):
        import tempfile
        import apply_brainrouter_config as apply
        tmp = tempfile.mkdtemp()
        target, link = os.path.join(tmp, "target.yaml"), os.path.join(tmp, "link.yaml")
        open(target, "w").write(SAMPLE)
        os.chmod(target, 0o600)
        os.symlink(target, link)
        apply.main(["cpu-review", link])
        self.assertTrue(os.path.islink(link))
        self.assertIn("cloud/cpu/cpu-review", open(target).read())
        self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)

    def test_two_links_to_one_config_edit_it_once(self):
        import tempfile
        import apply_brainrouter_config as apply
        tmp = tempfile.mkdtemp()
        target = os.path.join(tmp, "target.yaml")
        open(target, "w").write(SAMPLE)
        for name in ("a.yaml", "b.yaml"):
            os.symlink(target, os.path.join(tmp, name))
        apply.main(["cpu-review", os.path.join(tmp, "a.yaml"), os.path.join(tmp, "b.yaml")])
        self.assertEqual(open(target).read().count("cloud/cpu/cpu-review"), 2)

    def test_a_full_disk_while_staging_replaces_nothing(self):
        import tempfile
        from unittest import mock
        import apply_brainrouter_config as apply
        tmp = tempfile.mkdtemp()
        a, b = os.path.join(tmp, "a.yaml"), os.path.join(tmp, "b.yaml")
        open(a, "w").write(SAMPLE); open(b, "w").write(SAMPLE)
        real, calls = os.fsync, []
        def full(fd):
            calls.append(fd)
            if len(calls) == 2:
                raise OSError("no space left on device")
            real(fd)
        with mock.patch.object(apply.os, "fsync", full), self.assertRaises(SystemExit):
            apply.main(["cpu-review", a, b])
        self.assertEqual(open(a).read(), SAMPLE)
        self.assertEqual(open(b).read(), SAMPLE)
        self.assertEqual(sorted(os.listdir(tmp)), ["a.yaml", "b.yaml"])


if __name__ == "__main__":
    unittest.main()
