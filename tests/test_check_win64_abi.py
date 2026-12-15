"""Platform-independent checks for the Linux Win64 assembly test runner."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_win64_abi as abi


class Win64AssemblyTest(unittest.TestCase):
    def test_unwind_directives_only(self):
        asm = ('.seh_proc kernel\nkernel:\n    sub rsp,40\n    .seh_stackalloc 40\n'
               '    .seh_endprologue\n    add rsp,40\n    ret\n.seh_endproc\n.section .rdata,"dr"\n')
        result = abi.for_elf(asm)
        self.assertNotIn(".seh", result)
        self.assertIn("    sub rsp,40", result)
        self.assertIn("    add rsp,40\n    ret", result)
        self.assertIn(".section .rodata", result)
        self.assertIn(".note.GNU-stack", result)

    def test_unsupported_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp)
            cache = build / "CMakeCache.txt"
            with self.assertRaisesRegex(ValueError, "Build the desktop"):
                abi.build_config(build)
            setup = "\n".join(f"CMAKE_{k}:FILEPATH=/path/to/tool" for k in
                              ("COMMAND", "C_COMPILER", "CXX_COMPILER", "NM", "OBJCOPY"))
            setup += f"\nCMAKE_HOME_DIRECTORY:INTERNAL={abi.ROOT/'src/desktop'}\n"
            cache.write_text(setup)
            self.assertEqual(abi.build_config(build)["CMAKE_C_COMPILER"], "/path/to/tool")
            for option in ("LLMCPU_REFERENCE_ONLY", "LLMCPU_TEST_AVX2_ONLY", "BUILD_SHARED_LIBS"):
                cache.write_text(setup + f"{option}:BOOL=ON\n")
                with self.assertRaisesRegex(ValueError, option):
                    abi.build_config(build)

    def test_bad_negative_control_stops_suite(self):
        for status, error in [(0, ""), (90, "Win64 ABI mismatch in other, xmm6"), (90, "")]:
            result = subprocess.CompletedProcess([], status, stderr=error)
            with patch.object(subprocess, "run", return_value=result) as call:
                with self.assertRaisesRegex(ValueError, "deliberate"):
                    abi.verify("probe", {})
                call.assert_called_once()
                self.assertEqual(call.call_args.kwargs["env"]["LLMCPU_ABI_CLOBBER"], "1")


if __name__ == "__main__":
    unittest.main()
