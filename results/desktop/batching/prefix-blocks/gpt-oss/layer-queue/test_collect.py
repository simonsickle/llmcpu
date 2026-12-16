"""Exercise build, score, cold-cache and timing checks without a GGUF."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
from collect import build, reads

PINS = Path(__file__).with_name("launch.sha256")


def fixture(with_gaps=True):
    old_sources = reads.table(reads.SOURCE.read_bytes())
    parent = {k:h for k,h in old_sources.items() if not k.startswith(("driver/","build/"))}
    parent.update(reads.CSV_FILES)
    if with_gaps:
        parent.update({"src/desktop/"+k:"b"*64 for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")})
    after = dict.fromkeys(c.EDITED,"c"*64)
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in sorted(after)).encode()
    code = reads.ledger(parent|after)
    server = "d"*64
    files = parent|after|{reads.BINARY:server,reads.DRIVER:c.digest(Path(reads.__file__).read_bytes())}
    receipt = dict(options=build.OPTIONS, server=server, source=c.digest(code), patch=c.digest(delta),
                   command="c++ -DGGML_USE_CPU -O3 -DNDEBUG -o out -c $ROOT/build/linux/desktop-server.cpp",
                   generated=dict.fromkeys(build.REQUIRED,"a"*64), object="e"*64,
                   tools=dict.fromkeys(("cc","c++","cmake","ninja"),"version"),
                   database="a"*64, selector="1"*64, fixture="2"*64)
    return {"source.sha256":code, "parent.sha256":reads.ledger(parent),
            "before.sha256":reads.ledger({k:parent[k] for k in c.EDITED}), "after.sha256":reads.ledger(after),
            "launch.sha256":reads.ledger(files), "base.txt":b"a"*64+b"\n", "native.log":c.native_log(),
            "release.patch.gz":gzip.compress(delta,mtime=0), "build.json":build.encode(receipt)}


EVENT = f"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes {96*c.EXPERT} hint_bytes 2 fallback 0"
CHUNK = f"llmcpu raw GGUF demand routes 23 projections 69 selected_bytes {92*c.EXPERT} hint_bytes 2 fallback 0"


def launch(arm,reuse,elapsed=None):
    n = 9 if reuse else 11
    rows = [dict(prompt_tokens=p, cached=hit, evaluated=p-hit, generated=2,
                 scores=[] if elapsed else ["a"*64,"b"*64])
            for p,hit in zip([96,339,339,339],[0,0,256,256] if reuse else [0]*4)]
    clocks = dict(line_ns=[elapsed*k for k in (1,2,3,4)],whole_ns=elapsed*5) if elapsed else None
    records=[EVENT]*n
    for i in ([2] if reuse else [2,5,8]):
        records[i]=CHUNK
    return dict(arm=arm, mode="reuse" if reuse else "recompute", rows=rows, clocks=clocks,
                resident=0 if elapsed else 42, reads=records if arm=="layer" else [])


def proof():
    s = dict(date="2026-01-02",historical=0,generated=8,fp32=8*c.VOCAB,graphs=9,
             fresh=1113,reused=601,cached=[0,0,256,256],answers=["4","2","5","7"])
    return dict(phase="check",summary=s,launches=[launch(a,k) for k in (False,True) for a in c.ARMS])


def timing():
    clocks = (4,2,8,4,8,4,4,2)
    exams = [launch(a,True,k*10**9) for a,k in zip(c.ORDER,clocks)]
    s = dict(pairs=4,hints=[[4,6,4,4] for _ in range(4)],metrics=c.paired(exams))
    return dict(phase="time",summary=s,launches=exams)


class Archive(unittest.TestCase):
    def test_controller_reports(self):
        # Replay the controller's synthetic reports all the way to the table.
        import test_reads
        pins = PINS.read_bytes()
        raw = {}
        with patch.object(test_reads,"PINS",pins,create=True):
            for phase in c.CASES:
                doc = test_reads.fixture(phase=="time")
                raw[c.name(phase,"json")] = reads.encode(doc)
                raw[c.name(phase,"log")] = reads.console(doc)
        records = c.replay(raw,pins)
        self.assertIn("3.000×, 2.000×, 2.000×, 1.000×",c.report(records).decode())
        with self.assertRaises(ValueError):
            c.replay(raw|{c.name("check","log"):b"short\n"},pins)

    @patch.object(reads,"identity",wraps=reads.identity)
    def test_build_and_inputs(self,identity):
        meta = fixture()
        c.manifest(meta,None)
        identity.assert_called_once_with(meta["launch.sha256"])
        c.manifest(fixture(with_gaps=False),None)
        for key,bad in (("base.txt",b"next\n"),("native.log",c.native_log().split(b"disabled")[0]),
                        ("before.sha256",b""),("after.sha256",b""),("source.sha256",b""),("parent.sha256",b""),
                        ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(meta|{key:bad},None)
        build_record = json.loads(meta["build.json"])
        for key,bad in (("options",{}),("command","cc -march=native"),("server","9"*64),
                        ("generated",{}),("database","xyz"),("source","9"*64),("patch","9"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(meta|{"build.json":build.encode(build_record|{key:bad})},None)

    def test_route_accounting(self):
        item = launch("layer",True)
        self.assertEqual(c.coverage(item),[4,6,4,4])
        for i,bad in ((0,CHUNK),(2,EVENT),(2,CHUNK.replace("projections 69","projections 72")),
                      (2,CHUNK.replace(str(92*c.EXPERT),str(737*c.EXPERT))),
                      (3,EVENT.replace(str(96*c.EXPERT),str(741*c.EXPERT))),
                      (2,CHUNK.replace(str(92*c.EXPERT),str(91*c.EXPERT)))):
            events=item["reads"][:]
            events[i]=bad
            with self.assertRaises(ValueError):
                c.coverage(item|dict(reads=events))
        for events in ([],[EVENT]*8,[EVENT]*10,
                       [EVENT.replace("fallback 0","fallback 1")]*9,
                       [EVENT.replace("routes 24","routes 23")]*9,
                       [EVENT.replace("hint_bytes 2","hint_bytes 9999999999")]*9,
                       [EVENT.replace(str(96*c.EXPERT),str(96*c.EXPERT+1))]*9,
                       [EVENT,EVENT.replace(str(96*c.EXPERT),str(97*c.EXPERT))]+[EVENT]*7):
            with self.assertRaises(ValueError):
                c.coverage(item|dict(reads=events))
        with self.assertRaises(ValueError):
            c.coverage(item|dict(arm="mapped"))

    def test_work_and_scores(self):
        c.inspect(proof())
        for key,wrong in (("generated",7),("fp32",8*c.VOCAB-1),("answers",["4"]*4),
                          ("cached",[0]*4),("reused",602),("fresh",1114),("graphs",8)):
            doc = proof()
            doc["summary"][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.inspect(doc)
        for key,wrong in (("scores",[]),("evaluated",84),("cached",0)):
            doc = proof()
            doc["launches"][2]["rows"][3][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.inspect(doc)

    def test_median_paired_and_launch_order(self):
        doc = timing()
        c.inspect(doc)
        stats = doc["summary"]["metrics"]["whole"]
        self.assertEqual(stats,dict(mapped_s=20,layer_s=25,wins=2,paired=1.25,mapped_first=2,
                                    layer_first=.5,ratios=[2,.5,.5,2]))
        report = c.report({"check":proof(),"time":doc}).decode()
        self.assertIn("| 20.000 | 25.000 | 1.250× | 2/4 | 2.000× | 0.500× |",report)
        for key,bad in (("paired",.8),("wins",3),("layer_first",2),("mapped_first",.5),
                        ("ratios",[2,.5,2,.5]),("layer_s",20)):
            clocks = timing()
            clocks["summary"]["metrics"]["whole"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.inspect(clocks)

    def test_page_and_clock_controls(self):
        for key,bad in (("resident",1),("resident",False),("arm","layer"),("mode","recompute")):
            doc = timing()
            doc["launches"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.inspect(doc)
        for key,bad in (("line_ns",[1,3,2,4]),("line_ns",[0,1,2,3]),("whole_ns",1)):
            doc = timing()
            doc["launches"][1]["clocks"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.inspect(doc)
        doc = timing()
        doc["summary"]["hints"][1][2] += 3
        with self.assertRaises(ValueError):
            c.inspect(doc)

    def test_pair_and_proof(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/c.name("check","json")
            path.write_bytes(b"check")
            path.with_suffix(".log").write_bytes(b"log")
            self.assertEqual(c.archive.pair(path)[path.name],b"check")
            path.with_suffix(".rejected.json").write_bytes(b"rejected")
            with self.assertRaises(ValueError):
                c.archive.pair(path)
        a,b = ({c.name(doc["phase"],"json"):build.encode(doc),
                c.name(doc["phase"],"log"):doc["phase"].encode()} for doc in (proof(),timing()))
        with patch.object(reads,"validate",side_effect=lambda raw,*args: json.loads(raw)) as replay, \
                patch.object(reads,"console",side_effect=lambda doc:doc["phase"].encode()):
            self.assertEqual(list(c.replay(a,b"pins")),["check"])
            self.assertEqual(list(c.replay(a|b,b"pins")),["check","time"])
            replay.assert_called_with(b[c.name("time","json")],b"pins",a[c.name("check","json")])
            for raw in (b,a|{"other.log":b""},a|b|{c.name("time","log"):b"wrong"}):
                with self.assertRaises(ValueError):
                    c.replay(raw,b"pins")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,extra = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*extra])
