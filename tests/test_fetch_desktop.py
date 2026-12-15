"""Test desktop acquisition with small fixtures and no network or installed weights."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_desktop as fetch
import local


class DesktopFetch(unittest.TestCase):
    data = b"GGUF fixture"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test user's files"
        self.enterContext(patch.object(fetch, "MODELS", self.root / "models"))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.curl = self.enterContext(patch.object(fetch.subprocess, "run"))

    def fixture(self, package):
        files = fetch.PACKAGES[package][2]
        name, = files
        digest = hashlib.sha256(self.data).hexdigest()
        self.enterContext(patch.dict(files, {name: digest}))
        self.enterContext(patch.dict(fetch.SINGLE_FILE_BYTES, {package: len(self.data)}))
        return fetch.MODELS / package / name

    def test_chat_alias_uses_generic_options_and_checks_duplicates(self):
        with patch.object(local, "ROOT", self.root), patch.object(local, "LM", self.root / ".lmstudio"):
            for package in fetch.SINGLE_FILE_BYTES:
                path = self.fixture(package)
                path.parent.mkdir(parents=True)
                path.write_bytes(self.data)
                self.assertEqual(local.resolve_model(package), path.resolve())
                self.assertNotIn(path.name, local.MODELS.values())
                other = local.LM / "models" / path.name
                other.parent.mkdir(parents=True, exist_ok=True)
                other.write_bytes(self.data)
                with self.assertRaisesRegex(ValueError, "Specify the GGUF path"):
                    local.resolve_model(package)
                self.assertEqual(local.resolve_model(str(path)), path.resolve())

    def test_cli_download_then_verify_offline(self):
        packages = {
            "smollm2-135m": 105454432, "smollm2-135m-q4-0": 91893088,
            "danube3-0.5b": 317877408, "danube3-0.5b-q5": 368454816,
            "qwen3-0.6b": 639446688, "granite-moe": 821845024,
            "qwen2.5-1.5b": 1117320736, "qwen2.5-1.5b-q4-0": 1066227232,
            "qwen2.5-1.5b-q5": 1285494304, "qwen3-4b": 2497281120, "gpt-oss-20b": 12109566624,
        }
        self.assertEqual(fetch.SINGLE_FILE_BYTES, packages)
        for package in packages:
            with self.subTest(package=package):
                repo, revision, files = fetch.PACKAGES[package]
                self.assertRegex(revision, r"^[0-9a-f]{40}$")
                self.assertRegex(next(iter(files.values())), r"^[0-9a-f]{64}$")
                target = self.fixture(package)
                self.assertNotIn(target.name, local.MODELS.values())
                part = target.with_suffix(".gguf.part")
                self.curl.side_effect = lambda command, check: part.write_bytes(self.data)
                fetch.main([package])
                command = self.curl.call_args.args[0]
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{target.name}"
                self.assertEqual(command[-2:], [part, url])
                self.assertFalse(part.exists())
                self.assertEqual(local.resolve_model(str(target)), target.resolve())
                hint = self.output.getvalue().splitlines()[-1]
                if sys.platform == "win32":
                    self.assertTrue(hint.startswith("& '"))
                    self.assertIn(str(target).replace("'", "''"), hint)
                else:
                    self.assertEqual(shlex.split(hint),
                                     [sys.executable, str(Path(local.__file__).resolve()), str(target)])
        self.curl.reset_mock()
        fetch.main(["--offline", *packages])
        self.curl.assert_not_called()

    def test_powershell_chat_command_quotes_each_path(self):
        with patch.object(sys, "platform", "win32"), patch.object(sys, "executable", "A B/python.exe"):
            hint = fetch.chat_command("Ada's files/model.gguf")
        self.assertTrue(hint.startswith("& 'A B/python.exe' '"))
        self.assertTrue(hint.endswith("local.py' 'Ada''s files/model.gguf'"))

    def test_reject_short_and_corrupt_transfers_before_rename(self):
        target = self.fixture("granite-moe")
        part = target.with_suffix(".gguf.part")
        for data, reason in ((self.data[:-1], "size"), (self.data[::-1], "SHA-256")):
            with self.subTest(reason=reason):
                self.curl.side_effect = lambda command, check: part.write_bytes(data)
                with self.assertRaisesRegex(ValueError, reason):
                    fetch.main(["granite-moe"])
                self.assertEqual(part.read_bytes(), data)
                self.assertFalse(target.exists())
                self.assertNotIn("local.py", self.output.getvalue())

    def test_offline_reuses_lm_studio_path_in_place(self):
        target = self.fixture("qwen3-4b")
        with self.assertRaises(FileNotFoundError):
            fetch.main(["--offline", "qwen3-4b"])
        installed = self.root / ".lmstudio" / "models" / "repo" / target.name
        installed.parent.mkdir(parents=True)
        installed.write_bytes(self.data)
        fetch.main(["--offline", "qwen3-4b"])
        self.curl.assert_not_called()
        self.assertFalse(target.exists())
        self.assertIn(fetch.chat_command(installed), self.output.getvalue())

    def test_existing_sharded_model_keeps_original_behavior(self):
        folder = fetch.MODELS / "qwen4"
        folder.mkdir(parents=True)
        files = fetch.PACKAGES["qwen4"][2]
        with patch.dict(files):
            for name in files:
                (folder / name).write_bytes(self.data)
                files[name] = hashlib.sha256(self.data).hexdigest()
            fetch.main(["--offline", "qwen4"])
        self.curl.assert_not_called()
        self.assertEqual(self.output.getvalue().count("Verified "), len(files))
        self.assertNotIn("local.py", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
