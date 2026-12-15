"""Check the independent inverse rank-to-worker map without a model."""
from pathlib import Path
import re
import unittest

HERE=Path(__file__).resolve().parent
rows=(HERE/"guard.cpp").read_text().split("constexpr Route routes[]={")[1].split("};")[0]
ROUTES=tuple(tuple(map(int,re.findall(r"\d+",s))) for s in re.findall(r"\{([^}]+)\}",rows))


class TestSchedule(unittest.TestCase):
    def test_layouts(self):
        self.assertEqual(len(ROUTES),6)
        self.assertEqual(set().union(*ROUTES),set(range(32)))
        self.assertTrue(any(tuple(sorted(r))!=r for r in ROUTES))
        for route in ROUTES:
            self.assertEqual(len(route),8)
            self.assertEqual(len(set(route)),8)
            for m in (512,1024):
                groups=m*8//16
                actual={}
                pieces=0
                ranked=sorted(range(8),key=route.__getitem__)
                for worker in range(3):
                    first=16*(groups*worker//3)
                    end=16*(groups*(worker+1)//3)
                    while first<end:
                        rank=first//m
                        limit=min(end,m*(rank+1))
                        for r in range(first-rank*m,limit-rank*m,16):
                            key=(ranked[rank],r)
                            self.assertNotIn(key,actual)
                            actual[key]=worker
                        pieces+=1
                        first=limit
                self.assertEqual(pieces,10)
                self.assertEqual(len(actual),groups)
                for j,id_ in enumerate(route):
                    before=sum(other<id_ for other in route)
                    for row in range(0,m,16):
                        g=(before*m+row)//16
                        self.assertEqual(actual[j,row],((g+1)*3-1)//groups)

    def test_totals(self):
        self.assertEqual(8*len(ROUTES)*(3*512+5*1024),319488)
        self.assertEqual(8*len(ROUTES)*10,480)
        self.assertEqual(8*len(ROUTES)*2,96)


if __name__=="__main__":
    unittest.main()
