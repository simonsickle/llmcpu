"""Synthetic archive checks. No heavyweight inputs or native operations."""
import json
import unittest

import archive as a
import cases as c
import clockcheck as ck
import test_clock
import test_gap
import timing
import verify as v


def synthetic():
    data=test_gap.fixture("rows","full")
    m=data["meta"]
    data["result"]=v.evaluate(data)
    build={m["server_sha256"]:dict(tag="gapsafe62",sources=m["source"])}
    body=(json.dumps(data,separators=(",",":"))+"\n").encode()
    name="gap62-rows-q3-full-v3"
    lines=[]
    for arm in c.ARMS:
        for phase,tasks in c.waves("full").items():
            lines.append(f"{arm} {phase} prompts {sum(t[2] for t in tasks)} outputs {sum(t[3] for t in tasks)}")
        lines.append(arm+" validated "+json.dumps(data["result"]["stats"][arm],sort_keys=True))
    lines.append(f"PASS {name}.json {c.sha(body)} "+json.dumps(data["result"],sort_keys=True))
    return data,build,name,body,("\n".join(lines)+"\n").encode()


class Tests(unittest.TestCase):
    def test_separation(self):
        data,b,name,raw,log=synthetic()
        item,_=a.proof(name,raw,log,b)
        self.assertEqual(item["tag"],"gapsafe62")
        for k in ("gap62-rows-q3-full","gap62-stride-q3-full","gap62-rows-granite-full-v3"):
            with self.subTest(label=k),self.assertRaises(ValueError):
                a.proof(k,raw,log,b)
        with self.assertRaises(ValueError):
            a.proof(name,raw,log+b"\n",b)
        with self.assertRaises(ValueError):
            a.coverage({name:item},True)

    def test_links(self):
        data,b,name,raw,log=synthetic()
        ref={r["case"]:r for r in data["launches"][0]["rows"]}
        hf=c.sha(raw)
        m=data["meta"]
        entries=[test_clock.entry(*t,ref) for t in ck.order(4)]
        result=ck.summary(entries,m,ref,4)
        clocks=dict(meta=ck.metadata(hf,m,4),launches=entries,summary=result)
        payload=(json.dumps(clocks,separators=(",",":"))+"\n").encode()
        label="gap62-rows-q3-time4-v3"
        transcript=[timing.line(e) for e in entries]
        transcript.append(f"Verified {label}.json {c.sha(payload)} "+json.dumps(ck.brief(result),sort_keys=True))
        console=("\n".join(transcript)+"\n").encode()
        link=lambda x:(hf,data)
        item=a.timed(label,payload,console,b,link)
        self.assertEqual(item["proof"],name)
        with self.assertRaises(ValueError):
            a.timed(label,payload,console,b,lambda x:("a"*64,data))
        with self.assertRaises(ValueError):
            a.timed(label,payload,console.replace(b"ns/",b"s/"),b,link)


if __name__=="__main__":
    unittest.main()
