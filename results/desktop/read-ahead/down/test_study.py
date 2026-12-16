"""No model, kernel or filesystem-cache changes."""
from pathlib import Path
import unittest

import verify as v


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=Path(v.TRACE).read_bytes()
        cls.rows=v.counts(cls.data)
        cls.stats=v.evaluate(cls.rows)

    def test_counts(self):
        self.assertEqual(self.stats,dict(routes=1560,cases=18720,probes=694656,advised=330416,
                                        wide=23,down=1291,ids=569,runs=143,payload=2507241600))
        self.assertEqual(list(v.spans([3,1,0,4,0,0,2])),[(0,2),(3,1),(6,1)])

    def test_history_rejections(self):
        with self.assertRaises(ValueError):v.counts(self.data+b"\n")
        with self.assertRaises(ValueError):v.evaluate(self.rows[:-1])
        rows=self.rows.copy()
        rows[0]=[-1]+rows[0][1:]
        with self.assertRaises(ValueError):v.evaluate(rows)

    def test_rejection_of_missing_guards_or_calls(self):
        data=(v.HERE/"raw/result.log").read_bytes()
        v.transcript(data,self.stats)
        for altered in (data.split(b"\n",1)[1],data.replace(b"330416",b"330415"),
                        data.replace(b"cold",b"warm"),data+b"\n"):
            with self.assertRaises(ValueError):v.transcript(altered,self.stats)

    def test_domains(self):
        lengths=[]
        for row in self.rows[:23]:
            lengths.extend(n for first,n in v.spans(row))
        self.assertEqual((len(lengths),sum(lengths)),(143,569))
        for n in set(lengths):
            self.assertEqual((n*v.STRIDE-1)//v.WINDOW,(n*v.STRIDE+v.PAGE-2)//v.WINDOW)


if __name__=="__main__":unittest.main()
