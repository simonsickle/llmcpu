"""Archive integrity checks with synthetic summaries. The chat tests cover the transport."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c


def sample(alias="qwen3-4b"):
    return dict(alias=alias,prompt=[732,731,21,732],generated=[2,3,2,2],stop=["eos"]*4,
                text=["Paris"," Vancouver\n","4","Paris"],expected=[True]*4,
                cached=dict(blocks=[0,512,0,0],partial=[0,640,0,0]),stdout="0"*64,verdict="pass")


class ChatArchive(unittest.TestCase):
    def test_terminal_boundaries(self):
        self.assertEqual(c.measure(sample()),(1704,1576,4,4))
        for credit in ([0,512,0,0],[0,620,0,0],[0,672,0,0],[0,640,0,32]):
            s = sample()
            s["cached"]["partial"] = credit
            with self.assertRaises(ValueError):
                c.measure(s)

    def test_parity_is_separate_from_grading(self):
        for key,value in (("text","Lyon"),("stop","limit")):
            s = sample()
            s[key][1] = value
            with self.assertRaisesRegex(ValueError,"grade"):
                c.measure(s)
            s["expected"][1] = key!="text"
            s["verdict"] = "reject"
            self.assertEqual(c.measure(s)[2:],(4,3) if key=="text" else (3,4))

    def test_incremental_replay(self):
        with TemporaryDirectory() as tmp, \
                patch.object(c.chat,"validate",side_effect=lambda data,pins:json.loads(data)), \
                patch.object(c.chat,"console",return_value=b"trace\n"):
            root = Path(tmp)
            folder = root/"chat"
            folder.mkdir()
            (root/"launch.sha256").write_bytes(b"pins")
            for name in c.FIXED:
                (folder/name).write_bytes(b"original")
            key,other = c.JOBS
            report = root/(key+".json")
            log = report.with_suffix(".log")
            for label,alias in c.JOBS.items():
                (root/(label+".json")).write_text(json.dumps(dict(summary=sample(alias))))
                (root/(label+".log")).write_bytes(b"trace\n")
            add = ["--add",str(report)]
            with self.assertRaisesRegex(ValueError,"Missing model"):
                c.main(add+["--complete"],folder)
            log.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError,"transcript"):
                c.main(add,folder)
            log.write_bytes(b"trace\n")
            c.main(add,folder)
            c.main(["--add",str(root/(other+".json")),"--complete","--compare",str(root)],folder)
            report.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"Conflicting"):
                c.main(add,folder)
            with self.assertRaisesRegex(ValueError,"Changed original"):
                c.main(["--compare",str(root)],folder)
            (folder/"summary.md").write_text("edited")
            with self.assertRaisesRegex(ValueError,"Changed archive"):
                c.main([],folder)


if __name__=="__main__":
    unittest.main()
