"""Offline regression checks for matched stops, discarded suffixes and reset."""
from argparse import ArgumentParser
from copy import deepcopy
import sys
from pathlib import Path
import unittest

import stop as r


PINS=Path(__file__).with_name("launch.sha256")


def sample(name):
    kind="warm" if name=="reset" else name
    idx=list(r.QUESTIONS).index(kind)
    prompt=f"<|im_start|>user\n{r.QUESTIONS[name]}<|im_end|>\n<|im_start|>assistant\n"
    ids=[idx+1]*283 if name=="brief" else [idx+1]*21
    text,tokens={"warm":("4",[19,151645]),"city":("Paris.",[20201,13,151645]),
                 "sentence":("The capital of France is Paris.",[785,6722,315,9625,374,12095,13,151645])}.get(
        kind,("Example "+kind,list(range(100+idx,116+idx))))
    return dict(name=name,prompt=prompt,ids=ids,tokens=tokens,text=text,text_sha256=r.digest(text.encode()),
                stop="eos" if tokens[-1]==151645 else "limit",prompt_n=len(ids),cache_n=0,
                cap=16,ignore_eos=False,predicted_n=len(tokens),draft_n=0,draft_n_accepted=0)


def record(row,cap):
    n,tokens=len(row["ids"]),row["tokens"]
    lines=[]
    offset=0
    while offset<len(tokens):
        left=len(tokens)-offset
        first=offset==0
        width=min(cap,15-offset) if not first else 0
        size=n if first else 1+width
        pos=n+offset-1
        lines.append(f"llmcpu slots view 0 {size} 0 {0 if first else pos} {int(first)} {1+width} {n if first else 0}")
        if width:
            lines.append(f"llmcpu verified batch {1+width}")
        if row["stop"]=="eos" and left<=width:
            got=left
            kept=left if left==width else left-1
        else:
            kept=0 if row["name"]=="brief" and offset%3 else width
            got=kept+1
        for j in range(width+1):
            # Deliberately different discarded vectors, even where
            # the next target batch will reuse this position.
            label=(row["ids"][0],pos+j) if j<got else ("discard",cap,pos+j)
            sha=r.digest(r.encode(label))
            lines.append(f"llmcpu slots scores 0 {pos+j} {int(first)} 151936 {sha}")
        if width:
            if left<width:
                lines.append(f"llmcpu simple matched EOG {left} {width}")
            fill=int(kept==width)
            lines.append(f"llmcpu simple reused {kept+1-fill} {fill}")
            lines.append(f"llmcpu window {width} {kept} 1.000000 501 922")
            row["draft_n"]+=width
            row["draft_n_accepted"]+=kept
        lines.extend(f"llmcpu delivered {tok}" for tok in tokens[offset:offset+got])
        offset+=got
    return lines


def fixture(pins,phase):
    m=r.config(pins,phase)
    doc=dict(phase=phase,config=m,launches=[],summary={})
    isa="AVX2" if m["avx2"] else "AVX-512 VNNI"
    for arm,cap in r.ARMS.items():
        markers=["llmcpu greedy AVX2",f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2"]
        slot=dict(id=0,n_ctx=2048,is_processing=False,speculative=bool(cap))
        if cap:
            markers.extend([r.POOL,r.READY,r.ORDER,"llmcpu Q8_0 GEMV "+("AVX2-FMA" if m["avx2"] else isa)])
            slot.update(llmcpu_simple_kv=True)
        else:
            markers.append("llmcpu Q4_K raw GEMV "+isa)
        entry=dict(arm=arm,cap=cap,**r.contract(m,arm),affinity=[0,2,4],slot=slot,
                   exit_status=0,kernels=sorted(markers),trace=[],rows=[])
        for name in r.QUESTIONS:
            row=sample(name)
            entry["trace"].extend(record(row,cap))
            entry["rows"].append(row)
        doc["launches"].append(entry)
    doc["summary"]=r.analyze(doc,pins)
    return doc


class EarlyStops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins=PINS.read_bytes()
        cls.doc=fixture(cls.pins,"check")

    def reject(self,doc):
        with self.assertRaises(ValueError):
            r.validate(r.encode(doc),self.pins)

    def test_committed_prefix(self):
        for phase in ("check","avx2"):
            doc=r.validate(r.encode(fixture(self.pins,phase)),self.pins)
            summary=doc["summary"]
            self.assertEqual(summary["outputs"],47)
            self.assertEqual(summary["fp32"],47*151936)
            for arm,n in zip(r.ARMS,(0,0,3,4)):
                x=summary["arms"][arm]
                self.assertEqual(x["matched_eog"],n)
                self.assertEqual(x["score_rows"]-x["discarded"],47)
            self.assertEqual(summary["arms"]["draft1"]["bonuses"],3)
            self.assertEqual(summary["arms"]["draft2"]["bonuses"],1)
            self.assertEqual(summary["arms"]["draft4"]["decisions"][1],[[4,1,2,True]])

    def test_draft_suffix(self):
        doc=deepcopy(self.doc)
        lines=doc["launches"][3]["trace"]
        index=lines.index("llmcpu simple matched EOG 1 4")
        def change(i):
            lines[i]=lines[i].rsplit(" ",1)[0]+" "+"f"*64
        change(index-1)
        r.validate(r.encode(doc),self.pins)
        change(index-5)
        self.reject(doc)

    def test_trace(self):
        for name in ("position","missing","duplicate","unmatched","width","bonus","verdict",
                     "affinity","startup","reused","stop","cache","template","count","phase"):
            with self.subTest(name=name):
                doc=deepcopy(self.doc)
                _,one,two,four=doc["launches"]
                lines=four["trace"]
                i=lines.index("llmcpu simple matched EOG 1 4")
                if name=="position": lines[i]="llmcpu simple matched EOG 2 4"
                if name=="missing": lines.pop(i)
                if name=="duplicate": lines.insert(i,lines[i])
                if name=="unmatched": lines[i+3]="llmcpu delivered 19"
                if name=="width": lines[i-1]=lines[i-1].replace(" 151936 "," 151935 ")
                if name=="bonus": one["trace"].insert(10,"llmcpu delivered 7")
                if name=="verdict": lines[i+2]="llmcpu window 4 1 1.000000 501 922"
                if name=="affinity": two["affinity"]=[1,2,4]
                if name=="startup": two["kernels"].remove(r.READY)
                if name=="reused": lines[i+1]="llmcpu simple reused 2 0"
                if name=="stop": two["rows"][0]["stop"]="limit"
                if name=="cache": two["rows"][2]["cache_n"]=1
                if name=="template": one["rows"][-1]["prompt"]="4"
                if name=="count": one["rows"][0]["draft_n_accepted"]=0
                if name=="phase": doc["phase"]="avx2"
                self.reject(doc)

    def test_dispatch(self):
        for mode in ("wide","profile","wrong","direct","mask","weights","digest","summary"):
            with self.subTest(mode=mode):
                doc=fixture(self.pins,"avx2")
                direct,_,_,four=doc["launches"]
                if mode=="wide": four["kernels"]=sorted(four["kernels"]+["llmcpu AVX-512"])
                if mode=="profile": four["controls"]["LLMCPU_PROFILE"]="1"
                if mode=="wrong": four["slot"]["llmcpu_simple_kv"]=False
                if mode=="direct": direct["flags"]+=["--spec-type","draft-simple"]
                if mode=="mask": four["controls"].pop("LLMCPU_VNNI")
                if mode=="weights": direct["flags"].remove("--no-repack")
                if mode=="digest": doc["config"]["draft"]=dict(r.MODELS["draft"],sha256="0"*64)
                if mode=="summary": doc["summary"]["arms"]["draft1"]["bonuses"]=0
                self.reject(doc)


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--pins",type=Path,default=PINS)
    args,rest=p.parse_known_args()
    PINS=args.pins
    unittest.main(argv=[__file__,*rest])
