"""Exercise x64 affinity limits and the existing desktop preset without pinning threads."""
import ctypes
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cpu_cache
import local


class WindowsCapacity(unittest.TestCase):
    def test_process_mask_and_group_limits(self):
        kernel = Mock()
        kernel.GetCurrentProcess.return_value = 2**32 + 7
        kernel.GetActiveProcessorGroupCount.return_value = 1

        def query(handle, process, system):
            self.assertEqual(handle.value, 2**32 + 7)
            process._obj.value = bits
            system._obj.value = 2**64 - 1
            return 1

        with (patch.object(os, "name", "nt"),
              patch.object(ctypes, "WinDLL", return_value=kernel, create=True)):
            kernel.GetProcessAffinityMask.side_effect = query
            bits = 1 << 55 | 4
            self.assertEqual(cpu_cache.windows_affinity(), bits)
            bits = 0
            self.assertIsNone(cpu_cache.windows_affinity())
            kernel.GetProcessAffinityMask.side_effect = OSError
            self.assertIsNone(cpu_cache.windows_affinity())
            kernel.GetProcessAffinityMask.reset_mock()
            kernel.GetActiveProcessorGroupCount.return_value = 2
            self.assertIsNone(cpu_cache.windows_affinity())
            kernel.GetProcessAffinityMask.assert_not_called()

    def test_automatic_counts_and_explicit_overrides(self):
        model = Path("generic.gguf")
        with (patch.object(sys, "platform", "win32"), patch.object(local, "tuned_host", return_value=False),
              patch.object(os, "cpu_count", return_value=32),
              patch.object(cpu_cache, "windows_affinity", return_value=0x54) as affinity):
            self.assertEqual(local.cpu_options(model, None, None), (3, None))
            self.assertEqual(local.cpu_options(model, None, "0"), (3, "0"))
            self.assertEqual(local.cpu_options(model, None, "0x44"), (2, "0x44"))
            self.assertEqual(local.cpu_options(model, None, "0x3"), (1, "0x3"))
            self.assertEqual(local.cpu_options(model, 17, "0x44"), (17, "0x44"))
            batch = local.batch_options(model, "cpu", 3, None, batch_mask="0x4")
            self.assertEqual((batch["threads"], batch["mask"]), (1, "0x4"))
            batch = local.batch_options(model, "cpu", 3, None, 9, "0x44")
            self.assertEqual((batch["threads"], batch["mask"]), (9, "0x44"))
            affinity.return_value = None
            self.assertEqual(local.cpu_options(model, None, None), (8, None))
            self.assertEqual(local.cpu_options(model, None, "0x80"), (1, "0x80"))

    def test_i9_draft_limits_do_not_override_target_counts(self):
        model = Path(local.MODELS["inkling2"])
        cases = [
            ("win32", 0xffffffff, "0x5555", "0xffff5555", ("8", "8")),
            ("win32", 0x101, None, None, ("2", "2")),
            ("win32", 0xf, "0x1", "0x7", ("1", "3")),
            ("win32", None, None, None, ("8", "8")),
            ("linux", 0x1, "0x1", "0x1", ("8", "8")),
        ]
        with (patch.object(local, "tuned_host", return_value=True),
              patch.object(local, "runtime", return_value=Path("server")),
              patch.object(local, "unique_model", return_value=Path("head.gguf")),
              patch.object(local.weight_cache, "options", return_value=("mapped", [])),
              patch.object(local.socket, "socket") as sock,
              patch.object(local.subprocess, "Popen", side_effect=RuntimeError("command only")) as launch):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            for system, allowed, mask, batch, expected in cases:
                with (self.subTest(system=system, allowed=allowed), patch.object(sys, "platform", system),
                      patch.object(cpu_cache, "windows_affinity", return_value=allowed) as affinity):
                    with self.assertRaisesRegex(RuntimeError, "command only"):
                        with local.running(model, "cpu", 11, 2048, mask=mask, draft="dspark",
                                           batch_threads=17, batch_mask=batch):
                            self.fail("Unexpected launch")
                    cmd = launch.call_args.args[0]
                    self.assertEqual(tuple(cmd[cmd.index(flag)+1] for flag in ("-t", "-tb")), ("11", "17"))
                    names = ("--spec-draft-threads", "--spec-draft-threads-batch")
                    self.assertEqual(tuple(cmd[cmd.index(flag)+1] for flag in names), expected)
                    if system != "win32":
                        affinity.assert_not_called()

    def test_only_automatic_i9_masks_require_all_processors(self):
        model = Path(local.MODELS["inkling2"])
        dense = Path(local.MODELS["qwen38"])
        with (patch.object(sys, "platform", "win32"), patch.object(local, "tuned_host", return_value=True),
              patch.object(cpu_cache, "windows_affinity", return_value=0xffffffff) as affinity):
            self.assertEqual(local.cpu_options(model, None, None), (8, "0x5555"))
            self.assertEqual(local.cpu_options(dense, None, None), (12, None))
            batch = local.batch_options(model, "cpu", 8, "0x5555")
            self.assertEqual((batch["threads"], batch["mask"], batch["strict"]), (24, "0xffff5555", True))
            affinity.return_value = 0x5555
            self.assertEqual(local.cpu_options(model, None, None), (8, "0x5555"))
            batch = local.batch_options(model, "cpu", 8, "0x5555")
            self.assertEqual((batch["threads"], batch["mask"], batch["strict"]), (8, "0x5555", False))
            affinity.return_value = 0xf0000
            self.assertEqual(local.cpu_options(model, None, None), (4, None))
            self.assertEqual(local.cpu_options(dense, None, "0"), (4, "0"))
            self.assertEqual(local.cpu_options(model, 8, "0x5555"), (8, "0x5555"))
            batch = local.batch_options(model, "cpu", 8, "0x5555", 24, "0xffff5555")
            self.assertEqual((batch["threads"], batch["mask"]), (24, "0xffff5555"))
            affinity.return_value = None
            self.assertEqual(local.cpu_options(model, None, None), (8, None))
