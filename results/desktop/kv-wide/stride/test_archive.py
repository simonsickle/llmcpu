"""Model-free protocol checks. Run with python3 -BS."""
import unittest
import archive as a


def fixture():
    records=[a.PASS]
    for n,m in ((2304,2049),(3840,3585)):
        orders=['012','120','201','021','210','102']
        for i,order in enumerate(['012']+orders+[o[::-1] for o in orders],-1):
            for j,x in enumerate(order):
                # A large warmup reversal must never enter the measured ratios.
                elapsed=((1,2,4) if i==-1 else (8,4,2))[int(x)]
                thread=(10,5,5)[int(x)]
                records.append(f'interval 0 {n} {m} {i} {j} {x} {elapsed} {thread}\n'.encode())
        records.append(f'PASS {m} visible rows, 8 layers, 12 rotations, all partials exact\n'.encode())
    return b''.join(records)


class Tests(unittest.TestCase):
    def test_ratios(self):
        report=a.stats(fixture())
        self.assertEqual(report['cpu'],0)
        for by_metric in report['visible'].values():
            for metric,expected in [('wall',[2,4,2]),('thread',[2,2,1])]:
                for row,x in zip(by_metric[metric],expected,strict=True):
                    self.assertEqual(row['ratios'],[x]*12)
                    self.assertEqual(row['paired'],x)
                    self.assertEqual(row['wins'],12 if x>1 else 0)
                    self.assertEqual(row['mad'],0)
                    self.assertEqual(row['first_earlier'],x)
                    self.assertEqual(row['second_earlier'],x)
        self.assertNotIn(b'NaN',a.reports(fixture())['summary.json'])

    def test_split(self):
        data=fixture().replace(b'2049 0 0 0 8 10',b'2049 0 0 0 1 10')
        result=a.stats(data)['visible']['2049']['wall'][0]
        self.assertEqual(result['wins'],11)
        self.assertEqual(result['ratios'][0],.25)
        self.assertEqual(result['first_ms'],.000001)

    def test_clocks(self):
        data=fixture()
        for value in (b'0 10',b'8 -1',b'NaN 10',b'0008 10',b'8 10 1',b'8 999999999999999999999'):
            faulty=data.replace(b'8 10\n',value+b'\n',1)
            with self.assertRaises(ValueError):
                a.stats(faulty)

    def test_events(self):
        data=fixture()
        for old,new in [(b'74880',b'74881'),(b'14 explicit',b'15 explicit'),
                        (b'interval 0',b'interval 1'),(b'2304',b'2049'),(b'3585',b'3584'),
                        (b' -1 ',b' 0 '),(b' 0 0 0 8 ',b' 0 0 1 8 '),
                        (b' 0 0 0 8 ',b' 0 1 0 8 '),(b'exact',b'wrong')]:
            bad=data.replace(old,new,1)
            self.assertNotEqual(bad,data)
            with self.assertRaises(ValueError):
                a.stats(bad)

    def test_completeness(self):
        data=fixture()
        rows=data.splitlines(keepends=True)
        for bad in (data[:-1],data+b'\n',data+data,b''.join(rows[:-1]),
                    b''.join(rows[:3]+rows[4:]),b''.join(rows[:3]+rows[2:])):
            with self.assertRaises(ValueError):
                a.stats(bad)

    def test_checksum(self):
        self.assertNotEqual(a.scan({'trial':b'1'}),a.scan({'trial':b'2'}))
        self.assertNotEqual(a.scan({'trial':b'1'}),a.scan({'control':b'1'}))
        self.assertEqual(a.scan({'a':b'x','b':b'y'}),a.scan({'b':b'y','a':b'x'}))


if __name__=='__main__':
    unittest.main()
