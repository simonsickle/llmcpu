"""Offline check of rank ownership and activation work at two, three and four workers."""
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
        if n in (2,4):
            count=8//n
            result.append([(i,0,m) for i in range(worker*count,(worker+1)*count)])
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
            for workers in (2,3,4):
                for m in (512,1024):
                    actual={}
                    spans=schedule(m,workers)
                    for worker,pieces in enumerate(spans):
                        for rank,start,end in pieces:
                            self.assertEqual((start%16,end%16),(0,0))
                            if workers!=3:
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
        for workers,gate,down,calls,elements in ((2,2,8,288,196608),
                                                (3,3,10,384,270336),
                                                (4,4,8,384,294912)):
            up=sum(bool(pieces) for pieces in schedule(512,workers))
            decomposed=sum(map(len,schedule(1024,workers)))
            self.assertEqual((up,decomposed),(gate,down))
            self.assertEqual(48*up+24*decomposed,calls)
            self.assertEqual(48*up*1024+24*decomposed*512,elements)

    def test_two_workers_own_four_ranks_each(self):
        for route in ROUTES:
            order=sorted(range(8),key=route.__getitem__)
            for m in (512,1024):
                for worker,spans in enumerate(schedule(m,2)):
                    ranks=[order[i] for i,_,_ in spans]
                    self.assertEqual(len(ranks),4)
                    self.assertEqual([route[rank] for rank in ranks],sorted(route)[worker*4:worker*4+4])
                    self.assertEqual(sum(end-start for _,start,end in spans),4*m)


if __name__=="__main__":
    unittest.main()
