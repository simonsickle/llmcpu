"""Offline mutations of the stored guards and three-process and dual-process records."""
import json
from unittest import TestCase, main

import archive as a
from archive import r
import fresh

MODEL="qwen3-0.6b"
BASE,CHECK,TIMED,DIRECT=(k+"-"+MODEL for k in a.PHASES)


def data(names):
    import gzip
    return {name:(gzip.decompress((a.HERE/"raw"/(name+".json.gz")).read_bytes()),
                  (a.HERE/"raw"/(name+".log")).read_bytes()) for name in names}


class Archive(TestCase):
    def test_inputs(self):
        source,build=a.check_inputs()
        self.assertEqual(source["upstream"],r.UPSTREAM)
        for item in build.values():
            self.assertEqual(item["binary"]["kvwide.cpp"],r.WRAPPER)
        self.assertEqual(len(a.DISABLED),10)
        with self.assertRaises(ValueError):
            fresh.substitute(b"aa","a","b")

    def test_required(self):
        for names,complete in (([TIMED],False),([BASE,DIRECT],False),([BASE,CHECK],True),
                               ([BASE+"-copy"],False),([],False)):
            with self.assertRaises(ValueError):
                a.requirements(names,complete,())
        a.requirements([BASE,CHECK,TIMED,DIRECT],True,[MODEL])
        with self.assertRaises(ValueError):
            a.requirements([BASE,CHECK,TIMED,DIRECT],True,["qwen3-4b"])

    def test_prior_bytes(self):
        pairs=data((BASE,TIMED))
        raw,log=pairs[BASE]
        pairs[BASE]=raw+b"\n",log
        _,build=a.check_inputs()
        with self.assertRaisesRegex(ValueError,"matching score proof"):
            a.inspect(pairs,build)

    def test_logged_controls(self):
        pairs=data((BASE,))
        raw,log=pairs[BASE]
        _,build=a.check_inputs()
        with self.assertRaisesRegex(ValueError,"Console"):
            a.inspect({BASE:(raw,log[:-1])},build)
        changed=r.read(raw)
        changed["phases"]["old"]["events"].remove(r.GROUP)
        with self.assertRaisesRegex(ValueError,"marker"):
            a.inspect({BASE:(json.dumps(changed).encode(),log)},build)

    def test_direct_control(self):
        pairs=data((BASE,CHECK))
        control=r.read(pairs[CHECK][0])
        control["records"][3]["hits"][0][2]=0
        with self.assertRaisesRegex(ValueError,"coverage"):
            a.direct.verify(control,pairs[BASE][0])

    def test_unmatched_order(self):
        pairs=data((BASE,CHECK,DIRECT))
        timed=r.read(pairs[DIRECT][0])
        trial=next(row for row in timed["records"] if "host" in row)
        trial["host"][0]=trial["window"][0]+1
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            a.direct.verify(timed,pairs[BASE][0],pairs[CHECK][0])

    def test_command(self):
        for key in (BASE,CHECK,TIMED,DIRECT):
            cmd=a.command(key,[517,2048,3584])
            self.assertIn("--primary" if key in (CHECK,DIRECT) else "run.py",cmd)
            self.assertEqual("--proof" in cmd,key in (TIMED,DIRECT))
            self.assertIn(f'"$out/{key}.json"',cmd)
            self.assertNotIn("--prefix",cmd)
        self.assertIn("--prefix 517",a.command(BASE,[517]))


if __name__=="__main__":
    main()
