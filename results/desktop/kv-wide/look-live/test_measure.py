"""Offline controls based on the published Qwen3 scores and synthetic clocks."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from collections import Counter
import unittest

import measure as m


def fixture(check):
    ids,ref=m.primary()
    rows=[]
    base=0
    for n in m.LENGTHS:
        top,scores=ref[n]
        for turn,pos,mode in m.order(check):
            wall=(20,16,10,12)[mode]
            rows.append(dict(prefix=n,pair=turn,place=pos,mode=mode,top=top,
                        hits=[m.hits(mode,n,i) for i in range(16)] if turn<0 else [],
                        wall_ns=[] if turn<0 else [wall]*16,cpu_ns=[] if turn<0 else [2*wall]*16,
                        usage=[0,0,0,0]))
        rows.append(dict(prefix=n,base=base,scores=scores))
        base=n
    return dict(settings=m.config(check),events=[m.MARK,m.r.MODELS[m.ALIAS][-1]] if check else [],
                header=dict(phase='check' if check else 'time',heads=16,layers=28,kv_heads=8,tokens=ids),
                rows=rows)


class Tests(unittest.TestCase):
    def test_proof_bytes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as root:
            path=Path(root)/'proof.json'
            original=b'{"x":1}' + bytes([10])
            path.write_bytes(original)
            m.check_proof(path,original)
            for changed in (original.rstrip(),original.replace(b'1',b'2'),original+b' '):
                path.write_bytes(changed)
                with self.assertRaisesRegex(ValueError,'Proof changed'):
                    m.check_proof(path,original)

    def test_generation(self):
        generated=m.gen.generated()
        self.assertEqual(set(generated),set(m.BINARIES)-{'bridge.o','look','disassembly.txt'})
        self.assertEqual(generated['reducer.inc'],m.gen.traversal.REDUCER)
        self.assertIn(b'#include "guard.inc"',m.gen.layer())
        self.assertIn(b'counts',m.gen.program())
        self.assertNotIn(b'stride_mode',m.gen.program())
        self.assertTrue(all(m.r.valid_hash(x) for x in generated.values()))

    def test_configuration(self):
        self.assertEqual(Counter(m.gen.ORDERS),Counter(permutations(range(4))))
        for i in range(0,24,4):
            for col in zip(*m.gen.ORDERS[i:i+4]):
                self.assertEqual(sorted(col),list(range(4)))
        self.assertEqual(len(list(m.order(True))),8)
        self.assertEqual(len(list(m.order(False))),104)
        self.assertEqual(m.config(True)['env']['LLMCPU_LOOK_TEST'],'1')
        self.assertNotIn('LLMCPU_GROUPED_KV',m.config(True)['env'])
        self.assertNotIn('LLMCPU_TRACE',m.config(False)['env'])
        self.assertEqual(m.config(True)['order'],[])
        self.assertEqual(m.hits(0,2048,0),[84,0,0,0,2049*224,0,0,0,174720,0,0,0])
        self.assertEqual(m.hits(3,3584,15),[0,0,0,84,0,0,0,3600*224,0,0,0,174720])
        for n in (None,0,1,'true'):
            with self.assertRaises(ValueError):
                m.config(n)

    def test_proofs(self):
        c=fixture(True)
        m.records(c)
        self.assertEqual(m.stats(c),dict(values_per_arm=5165824,upstream_fp32=4861952))
        t=fixture(False)
        m.records(t)
        results=m.stats(t)
        for n in ('2048','3584'):
            for k in ('wall_ns','cpu_ns'):
                s=results[n][k]
                self.assertEqual(len(s),7)
                for arm,ratio in [('original_over_packed_hints',2),('packed_over_packed_hints',1.6),
                                  ('original_over_packed',1.25),('original_over_hints',20/12),
                                  ('hints_over_packed_hints',1.2),('packed_over_hints',16/12)]:
                    b=s[arm]
                    self.assertEqual(b['paired'],ratio)
                    self.assertEqual(b['first'],ratio)
                    self.assertEqual(b['second'],ratio)
                    self.assertEqual(b['mad'],0)
                    self.assertEqual(b['wins'],24)
                    self.assertEqual(b['ratios'],[ratio]*24)
        t['summary']=results
        with redirect_stdout(StringIO()) as output:
            m.show(t,b'fixture')
        self.assertIn('PASS '+m.r.sha(b'fixture'),output.getvalue())

    def test_activation(self):
        for change in (
            lambda c:c['header'].update(kv_heads=4),
            lambda c:c['header']['tokens'].pop(),
            lambda c:c['events'].remove(m.MARK),
            lambda c:c['events'].append(m.MARK),
            lambda c:c['events'].append(m.r.GROUP),
            lambda c:c['rows'][0]['hits'][0].__setitem__(4,2048*224),
            lambda c:c['rows'][1]['hits'][5].__setitem__(1,83),
            lambda c:c['rows'][-2]['hits'][15].__setitem__(8,174719),
            lambda c:c['rows'][3]['hits'][1].__setitem__(11,174719),
            lambda c:c['rows'][3].update(mode=1),
            lambda c:c['rows'][2]['top'].__setitem__(3,-1),
            lambda c:c['rows'][-1]['scores'].__setitem__(8,'a'*64),
            lambda c:c['rows'][-1].update(base=0),
            lambda c:c['rows'][0]['usage'].__setitem__(1,1),
        ):
            case=fixture(True)
            change(case)
            with self.assertRaises(ValueError):
                m.records(case)

    def test_intervals(self):
        for change in (
            lambda c:c['events'].append(m.MARK),
            lambda c:c['rows'][3].update(prefix=517),
            lambda c:c['rows'][4].update(pair=11),
            lambda c:c['rows'][5].update(place=0),
            lambda c:c['rows'][4]['hits'].append([0]*12),
            lambda c:c['rows'][4]['wall_ns'].__setitem__(0,False),
            lambda c:c['rows'][4]['cpu_ns'].__setitem__(10,-1),
            lambda c:c['rows'][4]['wall_ns'].pop(),
            lambda c:c['rows'][4]['usage'].pop(),
            lambda c:c['rows'].pop(),
        ):
            case=fixture(False)
            change(case)
            with self.assertRaises(ValueError):
                m.records(case)

    def test_proof_required(self):
        with self.assertRaises(ValueError):
            m.prerequisite(None,{},'a'*64)
        with self.assertRaises(ValueError):
            m.prerequisite(b'{"settings":{}}',{},'a'*64)

    def test_build_seal(self):
        mock=dict(drivers={name:'a'*64 for name in m.DRIVERS},
                  binary={name:'b'*64 for name in m.BINARIES},
                  guards={'guards/'+name+'.log':'c'*64 for name in m.OPTIONS})
        pinned=m.seal_for(mock)
        self.assertTrue(m.r.valid_hash(pinned))
        for block in mock:
            key=next(iter(mock[block]))
            old=mock[block][key]
            mock[block][key]='d'*64
            self.assertNotEqual(pinned,m.seal_for(mock))
            mock[block][key]=old


if __name__=='__main__':
    unittest.main()
