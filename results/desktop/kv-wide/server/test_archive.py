"""Exercise proof replay and the committed-launcher rebuild contract without native execution."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import archive as a
import buildproof
import promote
import protocol as p
from serve import show


def render(doc):
    raw=a.encode(doc)
    output=StringIO()
    with redirect_stdout(output):
        show(doc,raw)
    return raw,output.getvalue().encode()


class Archive(unittest.TestCase):
    def test_compiler_guard(self):
        meta=buildproof.check()
        patch=gzip.decompress((p.HERE/"release.patch.gz").read_bytes())
        body=patch.split(("+++ b/"+promote.KERNEL+"\n").encode(),1)[1].split(b"\n",1)[1]
        original=b"".join(s[1:] for s in body.splitlines(keepends=True))
        revised=original.replace(promote.ORIGINAL,promote.BRANCH)
        self.assertEqual(promote.kernel_form(meta,original),"measured")
        self.assertEqual(promote.kernel_form(meta,revised),"clang19-evex512")
        for bad in (revised.replace(b">= 19",b">= 18"),revised.replace(b"2048",b"2047")):
            with self.assertRaises(ValueError):
                promote.kernel_form(meta,bad)

    def test_ledger(self):
        meta=buildproof.check()
        logs=buildproof.expand(meta,"logs")
        for key,value in (("wide-marker.log",""),("version.log",""),("kv512.log",""),
                          ("driver.log",logs["driver.log"].replace(" complete"," failed"))):
            with self.assertRaises(ValueError):
                buildproof.check_logs(meta,logs|{key:value})
        index=p.read(a.INDEX.read_bytes())
        doc=a.capture(meta,index,"smoke")
        data,log=render(doc)
        with self.assertRaises(ValueError):
            a.evaluate(meta,"smoke",data,log+b"extra\n",None)
        with self.assertRaises(ValueError):
            a.evaluate(meta,"check-mapped",data,log,None)

    def test_promotion(self):
        meta=buildproof.check()
        index=p.read(a.INDEX.read_bytes())
        original=a.capture(meta,index,"check-mapped")
        with TemporaryDirectory() as tmp:
            work=Path(tmp)/"trial"
            stamp=dict(launch_commit="0"*64,launchers={"scripts/local.py":"1"*64,"scripts/batch_prompts.py":"2"*64},
                       guard=buildproof.check_unit(),server_sha256="3"*64,
                       sources=meta["sources"]|{"scripts/local.py":"1"*64})
            promote.prepare(work,stamp)
            fresh=promote.load_protocol(work,stamp)
            doc=deepcopy(original)
            doc.update(sources=stamp["sources"],tools=fresh.tools(),server_sha256=stamp["server_sha256"])
            doc["rows"][0]["timings"]["prompt_ms"]+=1
            self.assertEqual(promote.compare(meta,index,stamp,fresh,*render(doc))[0],"check-mapped")
            # A perfectly self-consistent pair still fails if both arms drift from the archive.
            for launch in doc["launches"].values():
                lines=launch["events"]
                i=next(i for i,s in enumerate(lines) if s.startswith("llmcpu slots scores "))
                lines[i]=lines[i][:-64]+"9"*64
            doc["summary"]=fresh.evaluate(doc)
            with self.assertRaises(ValueError):
                promote.compare(meta,index,stamp,fresh,*render(doc))
            (work/"driver/protocol.py").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                promote.load_protocol(work,stamp)


if __name__=="__main__":
    unittest.main()
