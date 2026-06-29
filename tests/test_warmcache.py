"""Thorough tests for rocm-warmcache against simulated 'virtual hardware'.

No real AMD GPU required: tests.virtualhw.VirtualMachine fabricates the on-disk
MIOpen/comgr cache layout for arbitrary arches + MIOpen builds in a temp $HOME,
and models the autotune behavior (warm iff find-db record present).
"""
import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rocm_warmcache import bundle, cli, paths
from tests.virtualhw import VirtualMachine


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def vm(self, name="m", **kw) -> VirtualMachine:
        d = self.tmp / name
        return VirtualMachine(root=d, **kw).materialize()


# ----------------------------------------------------------------------------
# Detection / scanning
# ----------------------------------------------------------------------------
class TestDetection(Base):
    def test_scan_finds_all_three_tiers(self):
        m = self.vm(arch="gfx1151", tuned_problems=["p1", "p2"], comgr_objects=3)
        with m.booted():
            st = paths.scan()
        self.assertEqual(st.gpu.arch, "gfx1151")
        self.assertTrue(st.gpu.is_consumer)
        self.assertEqual(len(st.find_db_files), 1)
        self.assertEqual(len(st.perf_db_files), 1)
        self.assertEqual(len(st.comgr_files), 3 + 1)  # objects + timestamp
        self.assertTrue(st.has_find_db)

    def test_miopen_version_parsed_from_cache_dir(self):
        m = self.vm(arch="gfx1100", miopen_version="3.5.1.abc123", tuned_problems=["p"])
        with m.booted():
            self.assertEqual(paths.miopen_version(), "3.5.1.abc123")

    def test_consumer_vs_datacenter_classification(self):
        for arch, consumer in [("gfx1151", True), ("gfx1100", True),
                               ("gfx1201", True), ("gfx942", False),
                               ("gfx90a", False)]:
            m = self.vm(name=arch, arch=arch, tuned_problems=["p"])
            with m.booted():
                self.assertEqual(paths.scan().gpu.is_consumer, consumer, arch)

    def test_empty_machine_has_no_find_db(self):
        m = self.vm(tuned_problems=[])  # untuned consumer GPU
        with m.booted():
            st = paths.scan()
        self.assertFalse(st.has_find_db)


# ----------------------------------------------------------------------------
# Capture
# ----------------------------------------------------------------------------
class TestCapture(Base):
    def test_capture_no_comgr_excludes_comgr(self):
        m = self.vm(tuned_problems=["p1"], comgr_objects=5)
        out = self.tmp / "b.tgz"
        with m.booted():
            man = bundle.capture(out, include_comgr=False)
        self.assertEqual(man["comgr_bytes"], 0)
        self.assertFalse(man["includes_comgr"])
        names = _tar_names(out)
        self.assertFalse(any("comgr" in n for n in names))
        self.assertTrue(any(n.endswith(".ufdb.txt") for n in names))

    def test_capture_default_includes_comgr(self):
        m = self.vm(tuned_problems=["p1"], comgr_objects=5)
        out = self.tmp / "b.tgz"
        with m.booted():
            man = bundle.capture(out, include_comgr=True)
        self.assertTrue(man["includes_comgr"])
        self.assertTrue(man["comgr_bytes"] > 0)
        self.assertTrue(any("comgr" in n for n in _tar_names(out)))

    def test_capture_without_finddb_raises(self):
        m = self.vm(tuned_problems=[])
        with m.booted():
            with self.assertRaises(RuntimeError):
                bundle.capture(self.tmp / "b.tgz")

    def test_capture_manifest_has_arch_and_version(self):
        m = self.vm(arch="gfx1201", miopen_version="3.5.1.feed", tuned_problems=["p"])
        out = self.tmp / "b.tgz"
        with m.booted():
            man = bundle.capture(out)
        self.assertEqual(man["arch"], "gfx1201")
        self.assertEqual(man["miopen_version"], "3.5.1.feed")
        # sidecar manifest matches embedded one
        sidecar = json.loads((self.tmp / "b.tgz.json").read_text())
        self.assertEqual(sidecar["arch"], "gfx1201")
        self.assertEqual(bundle.read_manifest(out)["arch"], "gfx1201")


# ----------------------------------------------------------------------------
# Install: gating, transplant, merge
# ----------------------------------------------------------------------------
class TestInstall(Base):
    def _bundle_from(self, vm, include_comgr=True) -> Path:
        out = self.tmp / f"{vm.arch}.tgz"
        with vm.booted():
            bundle.capture(out, include_comgr=include_comgr)
        return out

    def test_roundtrip_same_machine(self):
        src = self.vm(arch="gfx1151", tuned_problems=["a", "b"], comgr_objects=2)
        b = self._bundle_from(src)
        # wipe the find-db, simulating it being lost
        src.find_db_path.unlink()
        self.assertFalse(src.find_db_path.exists())
        with src.booted():
            bundle.install(b)
        self.assertTrue(src.find_db_path.exists())
        self.assertEqual(src.warm_problems(), {"a", "b"})

    def test_cross_machine_transplant(self):
        # tuned machine A -> pristine machine B of the SAME arch/version
        a = self.vm(name="A", arch="gfx1100", miopen_version="3.5.1.aa",
                    tuned_problems=["x", "y", "z"], comgr_objects=2)
        b_bundle = self._bundle_from(a)
        b = self.vm(name="B", arch="gfx1100", miopen_version="3.5.1.aa",
                    tuned_problems=[])  # cold, would autotune everything
        self.assertEqual(b.warm_problems(), set())
        with b.booted():
            bundle.install(b_bundle)
        self.assertEqual(b.warm_problems(), {"x", "y", "z"})
        for p in ("x", "y", "z"):
            self.assertFalse(b.is_cold_for(p))

    def test_rejects_arch_mismatch(self):
        a = self.vm(name="A", arch="gfx1100", tuned_problems=["p"])
        b = self._bundle_from(a)
        wrong = self.vm(name="B", arch="gfx1151", tuned_problems=["q"])
        with wrong.booted():
            with self.assertRaises(RuntimeError) as ctx:
                bundle.install(b)
            self.assertIn("arch", str(ctx.exception).lower())

    def test_rejects_version_mismatch(self):
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.aa",
                    tuned_problems=["p"])
        b = self._bundle_from(a)
        newer = self.vm(name="B", arch="gfx1151", miopen_version="3.6.0.bb",
                        tuned_problems=["q"])
        with newer.booted():
            with self.assertRaises(RuntimeError) as ctx:
                bundle.install(b)
            self.assertIn("version", str(ctx.exception).lower())

    def test_force_overrides_mismatch(self):
        a = self.vm(name="A", arch="gfx1100", miopen_version="3.5.1.aa",
                    tuned_problems=["p"])
        b = self._bundle_from(a)
        other = self.vm(name="B", arch="gfx1151", miopen_version="9.9.9.zz",
                        tuned_problems=[])
        with other.booted():
            res = bundle.install(b, force=True)  # should not raise
        self.assertEqual(res["manifest"]["arch"], "gfx1100")

    def test_merge_unions_entries_no_loss(self):
        # B already tuned [b1,b2]; install A's [a1,a2] -> union of all four
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["a1", "a2"])
        bdl = self._bundle_from(a)
        b = self.vm(name="B", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["b1", "b2"])
        with b.booted():
            bundle.install(bdl, merge=True)
        self.assertEqual(b.warm_problems(), {"a1", "a2", "b1", "b2"})

    def test_merge_newest_wins_on_key_collision(self):
        # both tune problem "p" with different solver params; merged keeps incoming
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["p"])
        # give A a distinctive solver line for p
        a.find_db_path.write_text("p=INCOMING_SOLVER:1;\n")
        bdl = self.tmp / "a.tgz"
        with a.booted():
            bundle.capture(bdl)
        b = self.vm(name="B", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=[])
        b.find_db_path.parent.mkdir(parents=True, exist_ok=True)
        b.find_db_path.write_text("p=OLD_SOLVER:9;\n")
        with b.booted():
            bundle.install(bdl, merge=True)
        text = b.find_db_path.read_text()
        self.assertIn("INCOMING_SOLVER", text)
        self.assertNotIn("OLD_SOLVER", text)
        self.assertEqual(text.count("p="), 1)  # no duplicate key

    def test_overwrite_replaces_instead_of_merging(self):
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["a1"])
        bdl = self._bundle_from(a)
        b = self.vm(name="B", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["b1"])
        with b.booted():
            bundle.install(bdl, merge=False)
        self.assertEqual(b.warm_problems(), {"a1"})  # b1 gone


# ----------------------------------------------------------------------------
# Multi-arch fleet simulation (the headline "virtual hardware" scenario)
# ----------------------------------------------------------------------------
class TestFleetSimulation(Base):
    ARCHES = ["gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1200", "gfx1201"]

    def test_one_tuned_box_warms_a_whole_fleet_per_arch(self):
        """For each consumer arch: a single tuned 'donor' machine produces a
        bundle that takes a pristine machine of the same arch from fully-cold to
        fully-warm — and never bleeds across arches."""
        problems = [f"conv_{i}" for i in range(8)]
        bundles = {}
        for arch in self.ARCHES:
            donor = self.vm(name=f"donor-{arch}", arch=arch,
                            miopen_version="3.5.1.fleet", tuned_problems=problems,
                            comgr_objects=2)
            out = self.tmp / f"{arch}.tgz"
            with donor.booted():
                bundle.capture(out)
            bundles[arch] = out

        for arch in self.ARCHES:
            fresh = self.vm(name=f"fresh-{arch}", arch=arch,
                            miopen_version="3.5.1.fleet", tuned_problems=[])
            self.assertEqual(fresh.warm_problems(), set(), f"{arch} should start cold")
            with fresh.booted():
                bundle.install(bundles[arch])
            self.assertEqual(fresh.warm_problems(), set(problems),
                             f"{arch} should be fully warm after install")

        # cross-arch contamination check: gfx1151 bundle must be rejected on gfx1100
        victim = self.vm(name="victim", arch="gfx1100",
                         miopen_version="3.5.1.fleet", tuned_problems=[])
        with victim.booted():
            with self.assertRaises(RuntimeError):
                bundle.install(bundles["gfx1151"])


# ----------------------------------------------------------------------------
# CLI surface
# ----------------------------------------------------------------------------
class TestCLI(Base):
    def test_info_smoke(self):
        m = self.vm(arch="gfx1151", tuned_problems=["p"], comgr_objects=1)
        with m.booted():
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["info"])
        self.assertEqual(rc, 0)
        self.assertIn("gfx1151", buf.getvalue())

    def test_cli_capture_then_install(self):
        m = self.vm(arch="gfx1151", tuned_problems=["a", "b"], comgr_objects=1)
        out = self.tmp / "cli.tgz"
        with m.booted(), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["capture", "-o", str(out), "--no-comgr"]), 0)
            m.find_db_path.unlink()
            self.assertEqual(cli.main(["install", str(out)]), 0)
        self.assertEqual(m.warm_problems(), {"a", "b"})

    def test_info_warns_when_consumer_lacks_finddb(self):
        m = self.vm(arch="gfx1151", tuned_problems=[])
        with m.booted():
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli.main(["info"])
        self.assertIn("autotune", buf.getvalue().lower())


# ----------------------------------------------------------------------------
# Robustness / edge cases
# ----------------------------------------------------------------------------
class TestRobustness(Base):
    def test_install_is_idempotent(self):
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["a1", "a2"])
        out = self.tmp / "a.tgz"
        with a.booted():
            bundle.capture(out)
        b = self.vm(name="B", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=[])
        with b.booted():
            bundle.install(out)
            first = b.find_db_path.read_text()
            bundle.install(out)  # again
            second = b.find_db_path.read_text()
        self.assertEqual(b.warm_problems(), {"a1", "a2"})
        self.assertEqual(sorted(first.split()), sorted(second.split()))

    def test_finddb_bytes_roundtrip_on_pristine_install(self):
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["a1", "a2", "a3"])
        original = a.find_db_path.read_bytes()
        out = self.tmp / "a.tgz"
        with a.booted():
            bundle.capture(out)
        b = self.vm(name="B", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=[])
        with b.booted():
            bundle.install(out)  # merge into empty == identical content
        self.assertEqual(b.find_db_path.read_bytes().split(),
                         original.split())

    def test_read_manifest_missing_raises(self):
        bad = self.tmp / "bad.tgz"
        with tarfile.open(bad, "w:gz") as t:
            data = b"not a manifest"
            info = tarfile.TarInfo("random.txt")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        with self.assertRaises(RuntimeError):
            bundle.read_manifest(bad)

    def test_find_db_dir_honors_env_override(self):
        import os
        from unittest import mock
        custom = self.tmp / "customdb"
        custom.mkdir()
        with mock.patch.dict(os.environ, {"MIOPEN_USER_DB_PATH": str(custom)}):
            self.assertEqual(paths.find_db_dir(), custom)
            self.assertIn(custom, paths.all_miopen_dirs())

    def test_merge_handles_lines_without_equals(self):
        a = self.vm(name="A", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=["a1"])
        with a.booted():
            out = self.tmp / "a.tgz"
            bundle.capture(out)
        b = self.vm(name="B", arch="gfx1151", miopen_version="3.5.1.v",
                    tuned_problems=[])
        b.find_db_path.parent.mkdir(parents=True, exist_ok=True)
        b.find_db_path.write_text("# a comment line\nb1=SOLVER:1;\n")
        with b.booted():
            bundle.install(out, merge=True)  # must not crash on the comment line
        self.assertIn("a1", b.warm_problems())
        self.assertIn("b1", b.warm_problems())


def _tar_names(path: Path) -> list:
    with tarfile.open(path, "r:gz") as t:
        return t.getnames()


if __name__ == "__main__":
    unittest.main(verbosity=2)
