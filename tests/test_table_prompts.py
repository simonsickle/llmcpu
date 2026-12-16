"""Run the table question formatter without a model."""
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import table_prompts as tp


HEADER = "Name;City;Team;Desk"
ROWS = ["Amina East;Paris;Acorn;R110", "Clara East;Vancouver;Cedar;R124",
        "Clara Lake;Boston;Kite;R145", "Willem Hill;Bogotá;Iris;R201"]
CSV = "\n".join([HEADER, *ROWS]) + "\n"
INSTRUCTION = "Use this staff directory. Match both the name and the branch. Answer with just the requested field."


class TablePrompts(unittest.TestCase):
    def test_whole_and_focused_inputs(self):
        questions = ["What is the city for Amina East?", "What is the desk for Willem Hill?",
                     "What is the team for Clara Lake?"]
        for key in (None, "Name"):
            table = tp.Table(io.StringIO(CSV), key=key, delimiter=";")
            items = [dict(id=name, prompt=q) for name, q in zip(("Amina", "Willem", "Clara"), questions)]
            replies = list(tp.prompts(map(json.dumps, items), table, INSTRUCTION))
            self.assertEqual(len(replies), 3)
            for i, j in enumerate((0, 3, 2)):
                body = CSV.rstrip() if key is None else HEADER + "\n" + ROWS[j]
                self.assertEqual(replies[i], dict(id=items[i]["id"],
                                                  prompt=INSTRUCTION + "\n" + body + "\n\n" + questions[i]))

    def test_duplicate_matches_keep_source_order(self):
        raw = 'id,v\nABC,1\nA,2\naBc,3\nAB,4\nABC-1,5\n'
        table = tp.Table(io.StringIO(raw), key=" ID ")
        self.assertEqual(table.select("AB, ABC and ab"), 'id,v\nABC,1\naBc,3\nAB,4')
        self.assertEqual(table.select("A"), 'id,v\nA,2')

    def test_normalization_and_boundaries(self):
        raw = 'Name,Score\n"Bogotá",7\nStraße,2\nC++,9\nA-105,6\n'
        table = tp.Table(io.StringIO(raw), key="Name")
        self.assertEqual(table.select("STRASSE or Bogota\u0301?"), 'Name,Score\n"Bogotá",7\nStraße,2')
        self.assertEqual(table.select("What score for (C++)?"), 'Name,Score\nC++,9')
        for text in ("A-1050", "XA-105", "C++Builder", "Straßen", "X_Bogotá", "Bogotá2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                table.select(text)

    def test_blank_lines_and_overrides(self):
        table = tp.Table(io.StringIO(CSV), key="Name", delimiter=";")
        question = "   Amina East?\n"
        lines = [b"\xef\xbb\xbf\n", json.dumps({"prompt": question, "steps": 7}),
                 "\t", '{"id":0,"prompt":"Clara Lake"}']
        a, b = list(tp.prompts(lines, table))
        self.assertEqual((a["id"], a["steps"], b["id"]), (2, 7, 0))
        self.assertTrue(a["prompt"].endswith("\n\n" + question))
        self.assertNotIn("steps", b)
        self.assertEqual(list(tp.prompts([], table)), [])

    def test_bad_table(self):
        for raw in ("", "id,v\n", "ID,id\n1,2", "id,\n1,2", "id,v\n  ,x", "id,v\nA",
                    "id,v\nA,v,3", 'id,v\n"A,B', 'id,v\nA,"a"x', "other,v\nA,v"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                tp.Table(io.StringIO(raw), key="id")
        for delimiter in ("", "||", '"', "\n", "\r", "\0"):
            with self.subTest(delimiter=delimiter), self.assertRaises(ValueError):
                tp.Table(io.StringIO(CSV), key=None, delimiter=delimiter)

    def test_bad_question(self):
        table = tp.Table(io.StringIO(CSV), key="Name", delimiter=";")
        for text in ("{", "[]", "{}", '{"prompt":"Amina"}', '{"prompt":0}', '{"prompt":" "}',
                     '{"prompt":"Clara Lake","id":false}', '{"prompt":"Amina East","steps":true}',
                     '{"prompt":"Amina East","steps":0}', '{"prompt":"Clara Lake","other":4}'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Question line 2"):
                list(tp.prompts([" ", text], table))

    def test_cli_file_pipe_quotes_and_crlf(self):
        raw = 'key,note\r\n"A, B","Café ""menu""\r\nopen"\r\nD,Closed\r\n'
        item = {"id": "one", "prompt": "A, B?"}
        data = ("\ufeff" + json.dumps(item) + "\n").encode("utf-8")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "menu.csv"
            path.write_bytes(raw.encode("utf-8-sig"))
            questions = Path(folder) / "requests.jsonl"
            questions.write_bytes(data)
            cmd = [sys.executable, "-B", tp.__file__, path]

            def run(*flags):
                return subprocess.run([*cmd, *flags], input=data, capture_output=True)

            pipe = run("--key", "key")
            file = run(questions, "--key", "key")
            self.assertEqual(pipe.returncode, 0, pipe.stderr)
            self.assertEqual(file.returncode, 0, file.stderr)
            self.assertEqual(pipe.stdout, file.stdout)
            self.assertEqual(json.loads(pipe.stdout),
                             dict(id="one", prompt=tp.INSTRUCTION + "\n" + raw.split("\r\nD,")[0] + "\n\nA, B?"))
            full = run("--all-rows")
            self.assertEqual(full.returncode, 0, full.stderr)
            self.assertEqual(json.loads(full.stdout)["prompt"], tp.INSTRUCTION + "\n" + raw.rstrip() + "\n\nA, B?")
            self.assertEqual(run().returncode, 2)
            self.assertEqual(run("--key", "key", "--all-rows").returncode, 2)
            error = run("--key", "note")
            self.assertEqual(error.returncode, 1)
            self.assertIn(b"No complete CSV key", error.stderr)
            self.assertEqual(error.stdout, b"")


if __name__ == "__main__":
    unittest.main()
