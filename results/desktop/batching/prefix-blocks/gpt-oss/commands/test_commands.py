"""Synthetic protocol checks only. These tests never load a model or invoke a command."""
import copy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import archive as ar
from archive import v
import stream


def answers(case):
    raw=case=="raw"
    return [dict(id=name,response="one\nü "+str(i),stop="limit" if raw or case=="smoke" else "eos",
                 prompt_tokens=(540 if raw else 334)+i,generated_tokens=(8 if raw else 4 if case=="smoke" else 15+i))
            for i,name in enumerate(v.NAMES[v.SCENARIOS[case]])]


def proof(path,staff):
    raw=path.stem.endswith("-directory")
    rows=answers("raw" if raw else "chat")
    lengths=[r["prompt_tokens"] for r in rows]
    result=dict(passed=True,scenario="directory" if raw else "chat",lengths=lengths,
                cache_n=[0]+[512 if raw else 256]*(len(rows)-1))
    records=[dict(payload=dict(prompt=[1]*r["prompt_tokens"]),counts=dict(predicted_n=r["generated_tokens"]),
                  final=dict(stop_type=r["stop"]),text_sha256=v.digest(r["response"].encode())) for r in rows]
    return dict(meta=dict(server_sha256=v.SERVER),result=result,launches=[dict(rows=records)]),"a"*64


def sample(case,n,server=v.SERVER):
    path=ar.PAPERS/("ossblocks58-"+v.SCENARIOS[case]+".json") if n else None
    meta=v.metadata(case,n,server,path)
    rows=answers(case)
    records=[]
    raw=v.serialize(rows,meta)
    for i,pair in enumerate(v.order(n),1):
        for arm in pair:
            step=(100 if arm==v.A else 80)+i
            arrivals=[step*j for j in range(1,len(rows)+1)] if n else None
            total=arrivals[-1]+27 if n else None
            records.append(v.launch(meta,arm,i,raw,total,arrivals))
    return dict(meta=meta,answers=rows,launches=records,summary=v.summary(meta,rows,records))


def files(doc):
    label=ar.NAMES[doc["meta"]["case"]]
    raw=v.encode(doc)
    lines=[v.line(row) for row in doc["launches"]]
    log=("\n".join([*lines,f"Verified {label}.json {v.digest(raw)}"])+"\n").encode()
    return {"raw/"+label+".json":raw,"raw/"+label+".log":log}


class Checks(unittest.TestCase):
    def setUp(self):
        stub=patch.object(v.gate,"validate",side_effect=proof)
        stub.start()
        self.addCleanup(stub.stop)

    def test_export(self):
        data={name:ar.read(ar.HERE/name) for name in ar.FILES}
        data.update(files(sample("smoke",0)))
        ar.build(data,ar.PAPERS,False)
        with self.assertRaises(ValueError):
            ar.build(data,ar.PAPERS,True)
        for case,n in (("raw",4),("chat",8)):
            data.update(files(sample(case,n)))
        docs,generated=ar.build(data,ar.PAPERS,True)
        self.assertEqual(list(docs),list(v.SCENARIOS))
        self.assertIn(b"Four-launch",generated["summary.md"])
        data["raw/oss-cli58-chat.log"]+=b"\n"
        with self.assertRaises(ValueError):
            ar.build(data,ar.PAPERS,True)

    def test_canonical_cli(self):
        doc=sample("smoke",0)
        m=doc["meta"]
        body=v.serialize(doc["answers"],m)
        self.assertEqual(v.parse(body,m),doc["answers"])
        for bad in (body[:-1],body+b"\n",body.replace(b": ",b":"),
                    body.replace(b'{"id":',b'{"id": 3, "id":',1)):
            with self.assertRaises(ValueError):
                v.parse(bad,m)

    def test_untimed_stream(self):
        # Exercise the selector using small anonymous pipes, without a process.
        def pipe():
            r,w=os.pipe()
            return os.fdopen(r,"rb",buffering=0),os.fdopen(w,"wb",buffering=0)
        def transfer(error=b"",code=0):
            inp,stdin=pipe()
            stdout,out=pipe()
            stderr,err=pipe()
            with inp,stdin,stdout,out,stderr,err:
                out.write(b"one\ntwo\n")
                err.write(error)
                out.close()
                err.close()
                proc=SimpleNamespace(stdin=stdin,stdout=stdout,stderr=stderr,wait=lambda timeout:code)
                with patch.object(stream.time,"monotonic",return_value=1):
                    result=stream.transfer(proc,b"request",None,3)
                self.assertEqual(inp.read(),b"request")
                return result
        self.assertEqual(transfer(),(b"one\ntwo\n",None,None))
        with self.assertRaises(ValueError):
            transfer(error=b"failure")
        with self.assertRaises(ValueError):
            transfer(code=1)

    def test_reject_changed_report(self):
        doc=sample("chat",4)
        for path,new in [
            (("answers",0,"response"),"altered"),(("answers",1,"generated_tokens"),True),
            (("answers",2,"stop"),"limit"),(("meta","evidence","cache_n",1),0),
            (("launches",0,"pair"),2),(("launches",1,"arm"),v.A),
            (("launches",0,"arrivals_ns",1),101),(("launches",0,"elapsed_ns"),False),
            (("launches",0,"stderr_bytes"),1),(("launches",0,"stdout_sha256"),"b"*64),
            (("summary","command","wins"),1),(("summary","following","blocks",0),1.1)]:
            item=target=copy.deepcopy(doc)
            for k in path[:-1]:
                item=item[k]
            item[path[-1]]=new
            with self.subTest(path=path),self.assertRaises(ValueError):
                v.verify(target,ar.PAPERS/"ossblocks58-chat.json")

    def test_independent_math(self):
        doc=sample("raw",4)
        s=doc["summary"]
        ar.check_times(doc["launches"],s)
        self.assertEqual(s["command"]["wins"],4)
        s["last"]["reuse_first"]=0
        with self.assertRaises(ValueError):
            ar.check_times(doc["launches"],s)

    def test_requires_exact_proof(self):
        for case,n in (("smoke",4),("chat",4),("raw",8),("chat",3)):
            with self.assertRaises(ValueError):
                v.metadata(case,n)
        with self.assertRaises(ValueError):
            v.metadata("raw",4,proof=ar.PAPERS/"ossblocks58-chat.json")
        with self.assertRaises(ValueError):
            sample("chat",4,"b"*64)

    def test_untimed_rebuild(self):
        docs={"raw":sample("raw",4)}
        data=v.encode(sample("raw",0,"b"*64))
        with patch.object(ar,"read",return_value=data):
            self.assertEqual(ar.repeat(None,"b"*64,docs),"raw")
            with self.assertRaises(ValueError):
                ar.repeat(None,v.SERVER,docs)
            docs["raw"]["answers"][0]["response"]="extra"
            with self.assertRaises(ValueError):
                ar.repeat(None,"b"*64,docs)


if __name__=="__main__":
    unittest.main()
