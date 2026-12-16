"""Negative controls for source reconstruction, native parity and trace coverage."""
from copy import deepcopy
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import archive as a


class Tests(unittest.TestCase):
    def test_native_inventory(self):
        with TemporaryDirectory() as work:
            folder=Path(work)
            for name in ('integrated','serve','__pycache__','unknown'):
                (folder/name).mkdir()
            (folder/'build.json').touch()
            self.assertEqual(a.native_entries(folder),{'unknown','build.json'})
            (folder/'integrated').rmdir()
            (folder/'integrated').touch()
            self.assertIn('integrated',a.native_entries(folder))

    @classmethod
    def setUpClass(cls):
        cls.info=a.verify()
        blobs=a.inputs()
        cls.source=a.read(gzip.decompress(blobs['source.json.gz']))
        cls.release=gzip.decompress(blobs['release.patch.gz'])
        cls.logs=a.read(gzip.decompress(blobs['receipts.json.gz']))

    def test_source(self):
        self.assertEqual(self.info['tree'],a.TREE)
        self.assertEqual(len(self.info['sources']),23)
        self.assertEqual(self.info['prefetch_instructions'],
                         dict(scores_true=4,values_true=4,scores_false=0,values_false=0))
        bad=deepcopy(self.source)
        bad['directory']['files']['tests/paired_attention.inc'][1]='0'*64
        with self.assertRaises(a.p.c.Invalid):
            a.reconstruct(bad,self.release)
        with self.assertRaises(a.p.c.Invalid):
            a.reconstruct(self.source,self.release+b'\n')
        for name in a.SOURCES:
            with self.subTest(file=name),self.assertRaises(a.p.c.Invalid):
                a.reconstruct(self.source|{name:self.source[name]+' '},self.release)

    def test_dispatch(self):
        marker='llmcpu paired KV prefetch AVX-512\n'
        for name in a.CASES:
            damaged=deepcopy(self.logs)
            key=name+'.log'
            actual=damaged['guard'][key]
            damaged['guard'][key]=actual.replace(marker,'') if marker in actual else marker+actual
            with self.subTest(case=name),self.assertRaisesRegex(a.p.c.Invalid,'Isolated selector'):
                a.check_logs(damaged)

    def test_native_controls(self):
        for name in a.RUNS:
            key=a.TAG+'/'+name+'.log'
            damaged=deepcopy(self.logs)
            damaged['build'][key]=damaged['build'][key].replace('layout 3','layout 2')
            with self.subTest(case=name),self.assertRaisesRegex(a.p.c.Invalid,'Native partials'):
                a.check_logs(damaged)
        for key in ('kernels.txt','linked.sha256','receipts.sha256'):
            damaged=deepcopy(self.logs)
            damaged['guard'][key]+='\n'
            with self.subTest(record=key),self.assertRaises(a.p.c.Invalid):
                a.check_logs(damaged)

    def test_disassembly(self):
        body=self.logs['guard']['kernels.txt']
        with self.assertRaisesRegex(a.p.c.Invalid,'Prefetch offsets'):
            a.assembly(body.replace('prefetcht0','prefetchnta',1))


if __name__=='__main__':
    unittest.main()
