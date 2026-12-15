"""No-process paired timing protocol fixtures."""
import unittest

import cases as c
import verify as v
import clockcheck as ck


def entry(pair,arm,layout,ref):
    d=dict(pair=pair,arm=arm,controls=ck.controls(arm,False),flags=v.flags(arm),layout=list(layout),
           phases={},ordered=True,eight=True,kernels=["llmcpu greedy AVX2","llmcpu Q8_0 GEMV AVX-512 VNNI"])
    for phase in ("warm","reset"):
        d[phase]=[dict(ref[t[0]],slot=t[1]) for t in ck.WORK[phase]]
    for name in layout:
        rows,starts=[],[]
        step=1000 if arm==ck.A else 800
        zero=0
        for key in ck.waves(name,pair):
            starts.append(zero)
            for tag,slot,n,size in ck.WORK[key]:
                a=zero+(4 if tag=="replacement" else 0)*step
                clocks=[a,a+step,a+size*step,a+(size+1)*step]
                rows.append(dict(ref[tag],slot=slot,clock_ns=clocks))
            zero=max(r["clock_ns"][3] for r in rows)+step
        total=sum(r["output_n"] for r in rows)
        d["phases"][name]=dict(rows=rows,wave_starts_ns=starts,prompt=sum(r["prompt_n"] for r in rows),
            calls=total-int(name=="contiguous" or arm==ck.B),tokens=total,wall_ns=zero-step)
    return d


def fixture():
    ref={tag:dict(case=tag,slot=0,prompt_n=n,output_n=size,tokens=list(range(size)),
                  input_sha256="a"*64,output_sha256="b"*64) for phase,tag,slot,n,size in c.specs("full")}
    return ref


class Clock(unittest.TestCase):
    def test_schedule(self):
        for n in (4,6,8):
            launches=list(ck.order(n))
            self.assertEqual(len(launches),2*n)
            for j in range(0,2*n,4):
                a,b,d,e=launches[j:j+4]
                self.assertEqual((a[1],b[1]),(e[1],d[1]))
                self.assertEqual(set(t[2] for t in (a,b,d,e)),{a[2]})
        self.assertEqual(len(set(x[2][0] for x in ck.order(6))),3)

    def test_summary(self):
        ref=fixture()
        records=[entry(*t,ref) for t in ck.order(6)]
        result=ck.summary(records,{"avx2":False},ref,6)
        for name,interval in result["workloads"].items():
            self.assertEqual(interval["wall_s"]["paired"],1.25)
            self.assertEqual(interval["wall_s"]["four_launch_ratios"],[1.25]*3)
            self.assertEqual(interval["wall_s"]["wins"],6)

    def test_reject_unmatched(self):
        ref=fixture()
        t=next(iter(ck.order(4)))
        for kind in ("env","tokens","clock","calls","slot","reset"):
            e=entry(*t,ref)
            refill=e["phases"]["refill"]
            if kind=="env": e["controls"]["LLMCPU_TEST_IDS"]="1"
            if kind=="tokens": refill["rows"][0]["tokens"]=[10]
            if kind=="clock": refill["rows"][-1]["clock_ns"][0]=0
            if kind=="calls": refill["calls"]-=1
            if kind=="slot": refill["rows"][2]["slot"]=7
            if kind=="reset": e["reset"].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                ck.check_launch(e,*t,ref,{"avx2":False})


if __name__=="__main__":
    unittest.main()
