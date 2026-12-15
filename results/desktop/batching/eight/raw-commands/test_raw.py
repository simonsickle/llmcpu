"""Synthetic raw command tests. No command execution or model access."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import archive as ar
import verify as v


def sample(alias,server=v.SERVER,guarded=False):
    rows=[dict(id=k,response='❄\n'+text,stop="limit",prompt_tokens=len(text.encode()),generated_tokens=n)
          for k,text,n in v.inputs()[1]]
    raw,summary=v.answers(rows)
    return dict(meta=v.metadata(alias,server,guarded),answers=rows,
                commands=[v.capture(alias,n,raw) for n in v.SLOTS],summary=summary)


def trial(label):
    doc=sample(ar.LABELS[label])
    body=v.encoded(doc)
    log="\n".join([v.line(r) for r in doc["commands"]]+[f"Verified {label}.json {v.digest(body)}"])
    return body,(log+"\n").encode()


class Tests(unittest.TestCase):
    def test_inputs(self):
        raw,requests=v.inputs()
        self.assertEqual(len(requests),24)
        self.assertEqual(len(raw),2876)
        self.assertEqual(sum(n for k,t,n in requests),153)
        self.assertIn(b"\r\n",raw)
        physical=[(j,v.load(line)) for j,line in enumerate(raw.splitlines(),1) if line.strip()]
        restored=[(r.get("id",n),r["prompt"],r.get("steps",7)) for n,r in physical]
        self.assertEqual(restored,requests)
        self.assertEqual([requests[i][0] for i in (0,1,3,16)],[7,"7",5,19])
        self.assertTrue(all(len(t.encode())+n+2<=256 for k,t,n in requests))

    def test_stream(self):
        for model in v.MODELS:
            doc=sample(model)
            raw,summary=v.answers(doc["answers"])
            self.assertEqual(summary["repeats"],11)
            self.assertEqual(v.parse_stdout(raw),doc["answers"])
            for bad in [raw[:-1],raw+b"\n",raw.replace(b": ",b":"),
                        raw.replace(b'{"id":',b'{"id": 42, "id":',1)]:
                with self.assertRaises(ValueError):
                    v.parse_stdout(bad)

    def test_reject(self):
        valid=sample("granite-moe")
        for path,bad in [
                (("answers",0,"id"),"7"),(("answers",8,"response"),"other"),
                (("answers",8,"generated_tokens"),11),(("answers",2,"prompt_tokens"),255),
                (("answers",2,"generated_tokens"),True),(("answers",18,"stop"),"eos"),
                (("commands",0,"slots"),4),(("commands",1,"argv",5),"--reuse-prefix"),
                (("commands",2,"stdout_sha256"),"b"*64),(("commands",2,"stderr_bytes"),1),
                (("meta","cpus"),[0,1,2]),(("meta","guarded"),True),
                (("summary","generated_tokens"),154)]:
            doc=obj=copy.deepcopy(valid)
            for k in path[:-1]:
                obj=obj[k]
            obj[path[-1]]=bad
            with self.subTest(path=path),self.assertRaises(ValueError):
                v.verify(v.encoded(doc))

    def test_model_and_transcript(self):
        body,log=trial("raw60-q3")
        ar.check_trial("raw60-q3",body,log)
        for key,txt in [("raw60-granite",log),("raw60-q3",log+b"\n")]:
            with self.assertRaises(ValueError):
                ar.check_trial(key,body,txt)

    def test_repeat(self):
        ref=sample("granite-moe")
        rebuilt=sample("granite-moe","b"*64,True)
        v.compare(ref,v.verify(v.encoded(rebuilt),"b"*64,True))
        with self.assertRaises(ValueError):
            v.verify(v.encoded(rebuilt))
        rebuilt["answers"][6]["response"]="different"
        with self.assertRaises(ValueError):
            v.compare(ref,rebuilt)

    def test_incremental(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ar.FILES:
                (root/name).write_bytes(ar.read(ar.HERE/name))
            reports=[]
            for key in ar.LABELS:
                path=root/(key+".json")
                body,log=trial(key)
                path.write_bytes(body)
                path.with_suffix(".log").write_bytes(log)
                reports.append(path)
            with patch.object(ar,"HERE",root):
                ar.add(ar.current(),reports[:1],False)
                with self.assertRaises(ValueError):
                    ar.verify(ar.current(),True)
                ar.add(ar.current(),reports[1:],True)
                ar.verify(ar.current(),True)
                reports[0].write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    ar.add(ar.current(),reports,True)
                ar.verify(ar.current(),True)


if __name__=="__main__":
    unittest.main()
