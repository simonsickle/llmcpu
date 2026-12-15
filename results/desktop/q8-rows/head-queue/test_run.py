"""Model-free fixtures for pair order, exact packet parsing, checks and clock math."""
import io
import json
from hashlib import sha256
import struct
import unittest

import run


class Frozen:
    def __init__(self,doc):
        self.raw=json.dumps(doc).encode()

    def read_bytes(self):
        return self.raw

    def open(self,mode):
        if mode!="rb":
            raise ValueError("read-only")
        return io.BytesIO(self.raw)


def sample(name,proof=None):
    cfg=run.settings(name,proof is None)
    prev=run.load(run.HERE/"prior.json")[name]
    build=dict(archives=run.hashes(run.HERE/"static.sha256"),binary={"replica":"a"*64},
               drivers={f:run.digest(run.HERE/f) for f in run.DRIVERS},guards=run.expected_guards())
    check=cfg["check"]
    rows=[]
    events=[]
    if check:
        events=["llmcpu Q8_0 GEMV queue grain 128","llmcpu Q8_0 GEMV AVX-512 VNNI"]
    for pair,place,arm in run.order(check):
        grain=(128,512)[arm]
        count=3*((cfg["width"]+3*grain-1)//(3*grain))
        if check and pair==-1:
            events.append(f"{run.MARK}{grain} tickets {count} steps 24")
        clock=[110-10*arm]*24 if pair>=0 else []
        rows.append(dict(pair=pair,place=place,arm=arm,workers=[4,0,2],tickets=[count]*24 if pair==-1 else [],
                         usage=[0,0,0,0],top=prev["top"]+[1]*16,scores=prev["scores"]+["f"*64]*16,
                         wall_ns=clock,cpu_ns=clock))
    doc=dict(settings=cfg,build=build,input=dict(check=check,width=cfg["width"],prefix=prev["prefix"]),
             events=events,records=rows,summary=run.summarize(rows,check),
             proof_sha256=run.digest(proof) if proof else None,upstream=None)
    if check:
        doc["upstream"]=run.upstream_info(doc,"e"*64)
    return doc


class Head(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(len(run.ORDER),12)
        self.assertEqual(sum(run.ORDER),6)
        self.assertEqual(sum(i for i,v in enumerate(run.ORDER) if v),33)
        for j in range(0,12,4):
            self.assertEqual(sum(run.ORDER[j:j+4]),2)
        for name in run.FILES:
            proof=Frozen(run.verify(sample(name)))
            doc=run.verify(sample(name,proof),proof)
            self.assertEqual(len(doc["records"]),29)
            w=doc["summary"]["wall_ns"]
            self.assertEqual(w["wins"],12)
            self.assertEqual(w["median"],1.1)
            self.assertEqual(w["sign_p"],2/4096)
            self.assertEqual(w["ranks_3_10"],[1.1,1.1])

    def test_rejected(self):
        proof=Frozen(sample(run.QWEN))
        for change in (lambda d:d["records"].pop(),
                       lambda d:d["records"][5].update(arm=1),
                       lambda d:d["records"][1]["tickets"].pop(),
                       lambda d:d["records"][0]["scores"].__setitem__(0,"e"*64),
                       lambda d:d["records"][6]["top"].__setitem__(15,20),
                       lambda d:d["records"][6]["cpu_ns"].__setitem__(9,0),
                       lambda d:d["summary"]["wall_ns"].update(wins=13),
                       lambda d:d.update(proof_sha256=None)):
            doc=sample(run.QWEN,proof)
            change(doc)
            with self.assertRaises(ValueError):
                run.verify(doc,proof)
        doc=sample(run.QWEN)
        doc["upstream"]["positions"]=23
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_stream(self):
        prefix=list(range(8))
        block=struct.pack("<4f",0.,-0.,0.5,-0.125)
        doc={"settings":{"width":4},"input":{"prefix":prefix},
             "records":[{"top":[2]*25,"scores":[sha256(block).hexdigest()]*25}]}
        raw=run.packet(prefix+[0x4c435055,4,24])+(run.packet([2,2])+block)*24
        run.parse_stream(raw,doc)
        for wrong in (raw[:-1],raw+b"\0",raw[:-1]+bytes([raw[-1]^128])):
            with self.assertRaises(ValueError):
                run.parse_stream(wrong,doc)


if __name__=="__main__":
    unittest.main()
