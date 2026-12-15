"""Small mutation tests against the public reports. No runtime or GGUF needed."""
from copy import deepcopy
import unittest

import audit


class NegativeControls(unittest.TestCase):
    def test_timing_controls(self):
        changes={"granite-moe":["queries","edit"],"smollm2-135m":["queries"],"qwen3-0.6b":[]}
        for model,changed in changes.items():
            path=audit.ROOT/"records"/f"kvtiming47-{model}.json"
            data=audit.read(path)
            info=audit.timing(data,strict=True)
            self.assertEqual(info["negative_changed"],changed)
            self.assertEqual(info["wall"]["split_cost"] is None,bool(changed))
            self.assertEqual(data["summary"]["split_vs_default"]["both"]["wall_s"]["wins"],0)
            data["summary"]["split_vs_default"]["both"]["wall_s"]["wins"]=1
            with self.assertRaises(ValueError):
                audit.timing(data,strict=True)
        paths=audit.manifest(audit.ROOT/"records")
        with self.assertRaisesRegex(ValueError,"Missing timing control"):
            audit.audit([f for f in paths if f!=path],strict=True,complete=True)

    def test_model(self):
        original=audit.read(audit.ROOT/"records"/"parts46-full_smollm2-135m.json")
        info=audit.trace(original,strict=True)
        self.assertEqual(info["first_score"]["248"],258)
        self.assertEqual(info["first_token"]["248"],261)
        for fault in ("marker","fixed","control","same_history","position","drop","false_stock",
                      "reverse","coordinator","row","digest","token","eligibility","budget","width"):
            data=deepcopy(original)
            fixed=data["runs"]["fixed_split"]
            change=data["comparisons"]["cpu_mask3"]["cpu_os4"]["248"]
            if fault=="marker": fixed["trace"]["kv"]=["llmcpu KV parts declined scratch"]
            if fault=="fixed": fixed["requests"]["248"]["scores_sha256"][11]="7"*64
            if fault=="control": data["runs"]["stock_split"]["requests"]["248"]["output_sha256"]="3"*64
            if fault=="same_history": change["different_fp32_same_history"].append(15)
            if fault=="position": change["first_fp32"]["position"]+=1
            if fault=="drop": data["runs"].pop("cpu_mask4")
            if fault=="false_stock": data["runs"]["stock_os3"]["stock"]=False
            if fault=="reverse": data["comparisons"]["fixed_os3"]["cpu_os3"]["248"]["first_token"]["expected"]+=1
            if fault=="coordinator": fixed["options"]["batch_mask"]="0x1f"
            if fault=="row": fixed["requests"]["32"]["scores_sha256"].pop()
            if fault=="digest": fixed["requests"]["32"]["input_sha256"]="wrong"
            if fault=="token": change["first_token"]["observed"]=change["first_token"]["expected"]
            if fault=="eligibility": data["exact_vs_cpu_os4"]["cpu_os3"]=True
            if fault=="budget": data["steps"]=32
            if fault=="width": fixed["trace"]["width"]-=1
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                audit.trace(data,strict=True)

    def test_graph(self):
        original=audit.read(audit.ROOT/"records"/"graph.json")
        expected=audit.graph(original,strict=True)
        self.assertEqual(expected["baseline_3_vs_4"],31688)
        for fault in ("label","reverse","target","count","width","late","marker","stock","bool","zero"):
            data=deepcopy(original)
            rows=data["rows"]
            if fault=="label": rows[5]["requested"]=3
            if fault=="reverse": rows[6]["changed_from_original"]-=1
            if fault=="target": rows[7]["sha256"]=rows[0]["sha256"]
            if fault=="count": rows[7]["compared"]-=1
            if fault=="width": data["shapes"][0][1]=8
            if fault=="late": rows.pop()
            if fault=="marker": rows[5]["events"]=[]
            if fault=="stock": rows[-1]["events"]=["llmcpu KV parts 4 workers 3"]
            if fault=="bool": rows[5]["incorrect"]=False
            if fault=="zero": rows[-2]["requested"]="2"
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                audit.graph(data,strict=True)

    def test_cross_build(self):
        traces=[audit.read(audit.ROOT/"records"/("parts46-"+tag+"_smollm2-135m.json"))
                for tag in ("control","full")]
        root=audit.read(audit.ROOT/"records"/"worker45-initial_smollm2-135m.json")
        roots={"smollm2-135m":root}
        audit.cross_check(traces,roots,[],False,False)
        traces[1]["runs"]["stock_split"]["requests"]["248"]["scores_sha256"][-1]="9"*64
        with self.assertRaises(ValueError):
            audit.cross_check(traces,roots,[],False,False)
        root["rounds"][1]["split"]["requests"]["248"]["output_sha256"]="2"*64
        with self.assertRaises(ValueError):
            audit.cross_check(traces[:1],roots,[],False,False)


if __name__=="__main__":
    unittest.main()
