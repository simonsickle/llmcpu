"""CPU scheduling without model files, real pinning or system changes."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cpu_cache
import local
import prepare_weights


class LinuxCapacity(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.root = root
        self.membership = root / "proc" / "self" / "cgroup"
        self.membership.parent.mkdir(parents=True)
        self.cgroup = root / "sys" / "fs" / "cgroup"
        self.cgroup.mkdir(parents=True)
        self.cpus = root / "sys" / "devices" / "system" / "cpu"

    def workers(self, affinity, mask=None, limit=8):
        with patch.object(os, "sched_getaffinity", return_value=affinity, create=True):
            return cpu_cache.linux_worker_limit(limit, mask, cgroup=self.cgroup,
                                               membership=self.membership, cpus=self.cpus)

    def test_weight_preparation_uses_launch_limits(self):
        model = self.root / "model.gguf"
        with patch.object(sys, "argv", ["prepare_weights.py", "model"]), \
                patch.object(prepare_weights, "resolve_model", return_value=model), \
                patch.object(prepare_weights, "cpu_options", return_value=(1, "0x8")) as choose, \
                patch.object(prepare_weights, "prepare", side_effect=lambda _, load: load(self.root)), \
                patch.object(prepare_weights, "running") as launch, patch("builtins.print"):
            launch.return_value.__enter__.return_value.setup = 0.1
            prepare_weights.main()
        choose.assert_called_once_with(model, None, None)
        launch.assert_called_once_with(model, "cpu", 1, 4096, mask="0x8", weights="packed",
                                       create=self.root, one_shot=True)

    def test_quota_and_affinity_apply_independently(self):
        for raw, expected in (("max 100000", 8), ("400000 100000", 4), ("150000 100000", 2),
                              ("50000 100000", 1), ("400000 0", 8), ("0 100000", 8), ("bad", 8)):
            with self.subTest(raw=raw):
                (self.cgroup / "cpu.max").write_text(raw)
                self.assertEqual(self.workers(set(range(13))), expected)
                self.assertEqual(self.workers({3, 13}), min(expected, 2))
                self.assertEqual(self.workers({4}), 1)

    def test_nested_cgroup_uses_tightest_visible_limit(self):
        child = self.cgroup / "user.slice" / "job"
        child.mkdir(parents=True)
        self.membership.write_text("3:cpuset:/\n0::/user.slice/job\n")
        (self.cgroup / "cpu.max").write_text("500000 100000")
        (child.parent / "cpu.max").write_text("300000 100000")
        (child / "cpu.max").write_text("max 100000")
        self.assertEqual(self.workers(set(range(8))), 3)
        (child / "cpu.max").write_text("200000 100000")
        self.assertEqual(self.workers(set(range(8))), 2)
        self.membership.write_text("0::/../\n")
        (self.cgroup.parent / "cpu.max").write_text("100000 100000")
        self.assertEqual(self.workers(set(range(8))), 5)

    def test_sparse_affinity_and_smt_masks(self):
        # One sibling is above CPU 31. Linux separates mask words with commas.
        for cpu, siblings in {1: "00000002,00000002", 33: "00000002,00000002",
                              9: "00000600", 10: "00000600"}.items():
            topology = self.cpus / f"cpu{cpu}" / "topology"
            topology.mkdir(parents=True)
            (topology / "thread_siblings").write_text(siblings)
        self.assertEqual(self.workers({1, 9, 10, 33}), 2)
        self.assertEqual(self.workers({33, 10}), 2)
        self.assertEqual(self.workers({1, 9, 10, 33}, mask="0x600"), 1)
        self.assertEqual(self.workers({1, 9, 10, 33}, mask="0"), 2)
        self.assertEqual(self.workers({1, 9, 10, 33}, mask="2"), 1)
        (self.cpus / "cpu1/topology/thread_siblings").write_text("00000001")
        self.assertEqual(self.workers({1, 9, 10, 33}), 4)

    def test_missing_metadata_keeps_available_limits(self):
        self.assertEqual(self.workers({0, 3, 5, 7, 8}, mask="0x89"), 3)
        self.assertEqual(self.workers({0, 1, 2, 3}, mask="0x30"), 1)
        with patch.object(os, "sched_getaffinity", side_effect=OSError, create=True):
            self.assertEqual(cpu_cache.linux_worker_limit(8, "0x81", cgroup=self.cgroup,
                                                        membership=self.membership), 2)

    def test_launcher_respects_explicit_pools_and_masks(self):
        model = Path("example.gguf")
        with patch.object(local, "tuned_host", return_value=False), \
             patch.object(sys, "platform", "linux"), \
             patch.object(os, "cpu_count", return_value=64), \
             patch.object(cpu_cache, "linux_worker_limit", return_value=3) as limit:
            self.assertEqual(local.cpu_options(model, 9, "0x55"), (9, "0x55"))
            batch = local.batch_options(model, "cpu", 9, "0x55", batch_threads=11, batch_mask="0x6")
            self.assertEqual((batch["threads"], batch["mask"]), (11, "0x6"))
            limit.assert_not_called()
            self.assertEqual(local.cpu_options(model, None, None), (3, None))
            limit.assert_called_once_with(8, None)
            batch = local.batch_options(model, "cpu", 3, None)
            self.assertEqual((batch["threads"], batch["mask"], batch["strict"]), (3, None, False))
            batch = local.batch_options(model, "stock", 8, None, batch_mask="0x38")
            self.assertEqual((batch["threads"], batch["mask"]), (3, "0x38"))
            limit.assert_called_with(8, "0x38")
            with (patch.object(sys, "platform", "win32"),
                  patch.object(cpu_cache, "windows_affinity", return_value=None)):
                self.assertEqual(local.cpu_options(model, None, None), (8, None))


if __name__ == "__main__":
    unittest.main()
