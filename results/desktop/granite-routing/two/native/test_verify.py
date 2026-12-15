"""Negative checks use in-memory copies of the original guard capture."""
from copy import deepcopy
import unittest
from verify import inputs,load,read_manifest,verify


class GuardEvidence(unittest.TestCase):
    def setUp(self):
        self.m=read_manifest()
        self.data=load(self.m)

    def test_original(self):
        inputs(self.m)
        self.assertEqual(verify(self.data,self.m),936)

    def test_active(self):
        for a,b in ((b"scores=319488",b"scores=319487"),
                    (b"pieces=480",b"pieces=481"),
                    (b"pieces=384",b"pieces=480"),
                    (b"positive_workers=288",b"positive_workers=289"),
                    (b"positive_workers=192",b"positive_workers=193"),
                    (b"declined_workers=2476",b"declined_workers=2475"),
                    (b"declined_workers=2970",b"declined_workers=2969"),
                    (b"declined_workers=3464",b"declined_workers=3465"),
                    (b"gate_calls=72",b"gate_calls=144"),
                    (b"gate_calls=144",b"gate_calls=108"),
                    (b"down_calls=480",b"down_calls=600"),
                    (b"down_calls=600",b"down_calls=480"),
                    (b"workers=4 enabled=1",b"workers=3 enabled=1"),
                    (b"workers=2 enabled=1",b"workers=4 enabled=1"),
                    (b"hints=96",b"hints=0"),
                    (b"Granite Q4_Kx8",b"Granite Q4_K"),
                    (b"Q8_K quantize AVX-512",b"Q8_K quantize AVX-256"),
                    (b"ffn_down_exps",b"ffn_gate_exps")):
            data={k:v.replace(a,b) for k,v in self.data.items()}
            self.assertNotEqual(data,self.data)
            with self.assertRaises(ValueError):
                verify(data,self.m)

    def test_control(self):
        for a,b in ((b"LLMCPU_VNNI=0",b"LLMCPU_VNNI=1"),
                    (b"LLMCPU_GRANITE_ROWS=01",b"LLMCPU_GRANITE_ROWS=0"),
                    (b"declined_workers=24",b"declined_workers=21"),
                    (b"declined_workers=16",b"declined_workers=0"),
                    (b"declined_workers=32",b"declined_workers=24"),
                    (b"hints=0",b"hints=1")):
            data=deepcopy(self.data)
            data["guard.log"]=data["guard.log"].replace(a,b,1)
            self.assertNotEqual(data,self.data)
            with self.assertRaises(ValueError):
                verify(data,self.m)

    def test_missing(self):
        for name in self.data:
            data=dict(self.data)
            del data[name]
            with self.assertRaises(ValueError):
                verify(data,self.m)
        data=dict(self.data)
        data["guard.log"]=data["guard.log"].rsplit(b"\n",2)[0]+b"\n"
        with self.assertRaises(ValueError):
            verify(data,self.m)

    def test_swapped_runs(self):
        for i,j in ((2,3),(2,4),(3,4)):
            data=dict(self.data)
            a,b=f"active{i}.log",f"active{j}.log"
            data[a],data[b]=data[b],data[a]
            with self.assertRaises(ValueError):
                verify(data,self.m)

    def test_inputs(self):
        for key in self.m["inputs"]:
            m=deepcopy(self.m)
            m["inputs"][key]="0"*64
            with self.assertRaises(ValueError):
                verify(self.data,m)
        m=deepcopy(self.m)
        m["executable"]="0"*64
        with self.assertRaises(ValueError):
            verify(self.data,m)
        m=deepcopy(self.m)
        m["patch_sha256"]="0"*64
        with self.assertRaises(ValueError):
            inputs(m)


if __name__=="__main__":
    unittest.main()
