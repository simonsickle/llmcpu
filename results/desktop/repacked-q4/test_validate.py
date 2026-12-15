"""Check sensitivity to corrupted graph, model and timing evidence."""
import copy
from pathlib import Path
import tempfile
import unittest

import model
import validate as v

class Records(unittest.TestCase):
    def test_graphs(self):
        self.assertIn("187,011,072",v.check_graphs(v.HERE))

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            model.marker([model.WIDE,model.BASE,"llmcpu Q4_K raw GEMV AVX-512 VNNI"],"dual")
        with self.assertRaises(ValueError):
            model.marker([model.BASE],"dual")
        with self.assertRaises(ValueError):
            model.marker([model.BASE,model.WIDE],"prior")

    def test_reject_shifted_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            src=v.HERE/"pilot"
            (target/"guard.log").write_bytes((src/"guard.log").read_bytes())
            (target/"trace.log").write_bytes((src/"trace.log").read_bytes())
            rows=(src/"raw.jsonl").read_bytes().splitlines(keepends=True)
            rows[0],rows[1]=rows[1],rows[0]
            (target/"raw.jsonl").write_bytes(b"".join(rows))
            with self.assertRaisesRegex(ValueError,"Record identity"):
                v.audit.audit(target,*v.RUNS["pilot"])

    def test_real_model_records(self):
        seen=0
        for alias in model.MODELS:
            path=v.HERE/("scores-"+alias+".json")
            if not path.exists():
                continue
            seen+=1
            data=v.load(path)
            v.check_proof(data,alias)
            bad=copy.deepcopy(data)
            bad["fixed"]["dual"]["values"]["logits_sha256"]="0"*64
            with self.assertRaises(ValueError):
                v.check_proof(bad,alias)
            fake=copy.deepcopy(data)
            fake["decode"]["dual"]["events"].remove(model.WIDE)
            with self.assertRaises(ValueError):
                v.check_proof(fake,alias)
            timed=v.HERE/("timing-"+alias+".json")
            if timed.exists():
                rows=v.load(timed)
                rows["rounds"][0]["dual"]["ns"]=[]
                with self.assertRaises(ValueError):
                    model.audit_times(rows,data,model.digest(path),v.Defaults)
        if not seen:
            self.skipTest("Synthetic archive only")

if __name__=="__main__":
    unittest.main()
