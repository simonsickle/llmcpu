"""Exercise the rebuild contract with synthetic binary hashes. No compiler or model."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import rebuild as r


class Recheck(unittest.TestCase):
    def test_inputs(self):
        doc = r.original(r.run.QWEN)
        historical = dict(archives=doc["build"]["archives"],checker=doc["upstream"]["binary"])
        for name,data in r.drivers(historical).items():
            self.assertEqual(data,(r.STUDY/name).read_bytes())

    def test_relinked_probe(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            probe = work/"probe"
            (probe/"guards").mkdir(parents=True)
            (work/"driver").mkdir()
            local = dict(archives={k:sha256(k.encode()).hexdigest() for k in r.hashes(r.STUDY/"static.sha256")},
                         checker="1"*64)
            files = r.drivers(local)
            self.assertEqual({k for k,v in files.items() if (r.STUDY/k).read_bytes()!=v},
                             {"run.py","static.sha256"})
            for name,data in files.items():
                (work/"driver"/name).write_bytes(data)
            (probe/"drivers.sha256").write_text("".join(f"{sha256(v).hexdigest()}  {k}\n" for k,v in files.items()))
            for name in ["guards.sha256",*r.run.expected_guards()]:
                (probe/name).write_bytes((r.STUDY/"build"/name).read_bytes())
            (probe/"replica").write_bytes(b"synthetic probe")
            (probe/"binary.sha256").write_text(r.digest(probe/"replica")+"  replica\n")
            stamp = r.receipt(work,local)
            for alias in r.PROOFS:
                doc = r.original(alias)
                console = (r.STUDY/"raw"/f"q8replica63-{alias}-check.log").read_bytes()
                doc["build"] = stamp["build"]
                doc["upstream"]["binary"] = stamp["checker"]
                r.compare(alias,stamp,doc,console)
                for edit in (lambda d:d["records"][0]["scores"].__setitem__(24,"f"*64),
                             lambda d:d["records"][1]["tickets"].pop(),
                             lambda d:d["records"][2]["workers"].reverse(),
                             lambda d:d["events"].pop(),
                             lambda d:d["settings"].update(model_sha256="2"*64),
                             lambda d:d["upstream"].update(stream_sha256="f"*64),
                             lambda d:d["upstream"].update(binary=r.run.UPSTREAM),
                             lambda d:d["build"]["archives"].clear()):
                    wrong = deepcopy(doc)
                    edit(wrong)
                    with self.assertRaises(ValueError):
                        r.compare(alias,stamp,wrong,console)
                with self.assertRaises(ValueError):
                    r.compare(alias,stamp,doc,console+b"extra\n")
            for path in (work/"driver/replica.cpp",probe/"replica",probe/"guards/normal.log"):
                saved = path.read_bytes()
                path.write_bytes(saved+b"\n")
                with self.assertRaises(ValueError):
                    r.receipt(work,local)
                path.write_bytes(saved)


if __name__=="__main__":
    unittest.main()
