"""Offline check of rank ownership and activation work for both supported schedules."""
from pathlib import Path
import re
import unittest

HERE=Path(__file__).resolve().parent
DATA=(HERE/"guard.cpp").read_text().split("constexpr Route routes[]={")[1].split("};")[0]
ROUTES=tuple(tuple(map(int,re.findall(r"\d+",s))) for s in re.findall(r"\{([^}]+)\}",DATA))


def schedule(m,n):
    """Partition the sorted physical list and return (expert, begin, end) per worker."""
    groups=m*8//16
    result=[]
    for worker in range(n):
        if n==4:
            result.append([(2*worker,0,m),(2*worker+1,0,m)])
            continue
        at=16*(groups*worker//n)
        end=16*(groups*(worker+1)//n)
        spans=[]
        while at<end:
            rank=at//m
            stop=min(end,m*(rank+1))
            spans.append((rank,at-rank*m,stop-rank*m))
            at=stop
        result.append(spans)
    return result


class Schedule(unittest.TestCase):
    def test_sorted_to_physical(self):
        self.assertEqual(len(ROUTES),6)
        self.assertEqual(set().union(*ROUTES),set(range(32)))
        for route in ROUTES:
            self.assertEqual(len(route),8)
            self.assertEqual(len(set(route)),8)
            sorted_slots=sorted(range(8),key=route.__getitem__)
            for workers in (3,4):
                for m in (512,1024):
                    actual={}
                    spans=schedule(m,workers)
                    for worker,pieces in enumerate(spans):
                        for rank,start,end in pieces:
                            self.assertEqual((start%16,end%16),(0,0))
                            if workers==4:
                                self.assertEqual((start,end),(0,m))
                            for r in range(start,end,16):
                                key=(sorted_slots[rank],r)
                                self.assertNotIn(key,actual)
                                actual[key]=worker
                    groups=m*8//16
                    self.assertEqual(len(actual),groups)
                    for slot,id_ in enumerate(route):
                        before=sum(e<id_ for e in route)
                        for row in range(0,m,16):
                            g=(before*m+row)//16
                            self.assertEqual(actual[slot,row],((g+1)*workers-1)//groups)

    def test_conversion_counts(self):
        for workers,gate,down,elements in ((3,3,10,270336),(4,4,8,294912)):
            up=sum(bool(pieces) for pieces in schedule(512,workers))
            decomposed=sum(map(len,schedule(1024,workers)))
            self.assertEqual((up,decomposed),(gate,down))
            self.assertEqual(48*up+24*decomposed,384)
            self.assertEqual(48*up*1024+24*decomposed*512,elements)
        # Other counts are simulations only. The prototype still requires three or four.
        for n,pieces in ((1,8),(2,8),(5,12)):
            for m in (512,1024):
                spans=schedule(m,n)
                self.assertEqual(sum(map(len,spans)),pieces)
                flat=[r+slot*m for w in spans for slot,a,b in w for r in range(a,b,16)]
                self.assertEqual(flat,list(range(0,m*8,16)))

if __name__=="__main__":
    unittest.main()
