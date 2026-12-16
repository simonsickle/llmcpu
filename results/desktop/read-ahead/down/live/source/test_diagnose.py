"""In-memory event audits. Synthetic clock values do not enter any result."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import diagnose as d

root=Path.cwd()
sys.path.insert(0,str(root/"scripts"))
import bench_gguf_reads as b


def synthetic(prompt="code",drop=True):
    r=d.sample(root,"oss-repeat-"+prompt)
    meta=dict(phase="compare",cpus=[0,2,4],threads=3,mask="0x15",steps=8,prompt=prompt,
              drop_gguf=drop,model_sha256=d.MODEL_HASH,binary_sha256="b"*64,
              drivers=d.files(root,False),patch_sha256=d.PATCH["patch"])
    arms={}
    for mode in d.MODES["compare"]:
        row=deepcopy(r["rounds"][0]["layer"])
        live=row["layer_selected_bytes"]
        row.update(resident=0 if drop else 2956438,environment=d.controls(mode))
        lines=["llmcpu Q8_0 rows AVX-512 VNNI","llmcpu MXFP4 rows AVX-512 VNNI",
               "llmcpu enabled GGUF expert streaming"]
        for i,logical in enumerate(live):
            n=int(prompt!="tiny" and i%8==0)
            cold=int(n and drop and not i)
            active=cold if mode=="split" else 0
            count=d.STRIDE*16
            if mode!="layer":
                lines.append(f"llmcpu raw down {mode} clocks 1 eligible {n} cold {cold} deferred {active} "
                             f"finished {active} errors 0 down_bytes {count*n} down_hints {count*cold} "
                             f"first_ns {n*31000} down_ns {n*12000}")
            hints=logical if drop and not i else 0
            lines.append(f"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes {logical} "
                         f"hint_bytes {hints} fallback 0")
        row["events"]=d.events(lines)
        row["summary"]=d.profile(b,lines,mode,meta,row)
        arms[mode]=row
    return dict(config=meta,arms=arms)


class Replay(unittest.TestCase):
    def test_profiles(self):
        for prompt in ("tiny","short","code"):
            for cold in (False,True):
                d.check(b,root,synthetic(prompt,cold))

    def test_wrong_evidence(self):
        valid=synthetic()
        for old,new in [
                ("clocks 1","clocks 0"),("deferred 1","deferred 0"),("finished 1","finished 0"),
                ("errors 0","errors 1"),("down_ns 12000","down_ns 0"),("first_ns 31000","first_ns 0"),
                ("eligible 1","eligible 0"),("cold 1","cold 0"),("split","observe"),
                ("down_bytes 70502400","down_bytes 1"),("down_hints 70502400","down_hints 70502401")]:
            row=deepcopy(valid["arms"]["split"])
            self.assertIn(old,row["events"][3])
            row["events"][3]=row["events"][3].replace(old,new)
            with self.assertRaises(ValueError):
                d.profile(b,row["events"],"split",valid["config"],row)

    def test_wrong_captures(self):
        valid=synthetic()
        for bad in range(6):
            doc=deepcopy(valid)
            row=doc["arms"]["observe"]
            if bad==0:row["events"].pop(3)
            elif bad==1:row.update(resident=1)
            elif bad==2:row["first"]["output_sha256"]="0"*64
            elif bad==3:row["summary"]["first_down_ms"]=0
            elif bad==4:row["environment"].pop("LLMCPU_RAW_DOWN_TIME")
            else:doc["config"]["threads"]=1
            with self.assertRaises(ValueError):
                d.check(b,root,doc)


if __name__=="__main__":unittest.main()
