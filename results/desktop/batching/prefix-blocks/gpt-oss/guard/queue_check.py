"""Check the selected Python queue functions and the b13171 single-slot ring invariant."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest


def funcs(source):
    # Load only the plain queue functions, without model or server imports.
    selected={"prompt_ids","reusable","complete_ids","oss_prefix_queue"}
    tree=ast.parse(source)
    defs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in selected]
    if len(defs)!=len(selected):
        raise ValueError("Expected a single definition of every queue helper")
    body=ast.Module(body=defs,type_ignores=[])
    env=dict(local=SimpleNamespace(PREFIX_BLOCK=256))
    exec(compile(body,"batch_prompts.py","exec"),env)
    return SimpleNamespace(**{name:env[name] for name in selected})


def rows():
    # Each tuple gives a prompt length, the actual sampled count and the
    # number of committed tokens independently expected to be credited.
    out=[(255,1,0),(256,1,0),(257,1,0),(257,1,256),(512,1,256),(513,1,256),
         (513,1,512),(510,2,0),(510,3,256),(510,4,256),(257,1,0),
         (1022,2,256),(1022,3,768),(1022,4,768),(769,1,0),(769,1,768)]
    for cut in range(256,1793,256):
        out.extend([(1,1,0),(cut+1,1,0),(cut+1,1,cut)])
        if cut<1792:
            out.extend([(cut+255,2,cut),(cut+255,3,cut),(cut+1,1,0)])
        else:
            out.extend([(2045,1,cut),(1793,1,cut)])
    return out


def reply(size,requested,sampled,cached):
    return dict(id_slot=0,index=0,stop=True,truncated=False,content="text",tokens_predicted=sampled,
                stop_type="limit" if sampled==requested else "eos",
                timings=dict(prompt_n=size-cached,predicted_n=sampled,cache_n=cached),
                generation_settings=dict(temperature=0,n_predict=requested,
                                         ignore_eos=False,backend_sampling=False))


class Ring(unittest.TestCase):
    def test_boundaries(self):
        # A valid state has all positions [first,total) in their modulo
        # slots. After one or more rewinds, first can exceed total-512.
        legal=states=0
        for cut in range(256,1793,256):
            for total in range(cut+1,cut+257):
                old=(total-1)%512+1
                begin=cut%512
                self.assertEqual(min(old,begin),begin)
                self.assertEqual(old-begin,total-cut)
                self.assertLessEqual(old,512)
                # The last possible occupied old position that could be
                # reused by a full new microbatch is already SWA-masked.
                self.assertGreaterEqual(cut-(cut+255-512),128)
                for first in range(max(0,total-512),cut-256+1):
                    used=cut-first
                    if begin>used+2 or first>=cut-128+2:
                        self.fail("would reset or be declined by b13171")
                    states+=1
                legal+=1
        self.assertEqual((legal,states),(1792,197632))

    def test_queue(self):
        cases=rows()
        for reuse in (False,True):
            expected=[]
            calls=[]
            responses=[]
            for i,(size,sampled,credit) in enumerate(cases):
                steps=min(4,2046-size)
                ids=list(range(size))
                expected.append(("/tokenize",dict(content=str(i),add_special=True,parse_special=True)))
                expected.append(("/completion",dict(id_slot=0,prompt=ids,n_predict=steps,seed=1,
                                 temperature=0,cache_prompt=bool(reuse and i),ignore_eos=False)))
                responses.extend(({"tokens":ids},reply(size,steps,sampled,credit if reuse else 0)))
            def request(endpoint,args):
                calls.append((endpoint,args))
                return responses[len(calls)-1]
            items=[SimpleNamespace(line=i+1,key=i,prompt=str(i),steps=min(4,2046-size))
                   for i,(size,_,_) in enumerate(cases)]
            got=list(queue.oss_prefix_queue(SimpleNamespace(json=request),items,2048,True,reuse))
            self.assertEqual(calls,expected)
            self.assertEqual([(r["id"],r["prompt_tokens"],r["generated_tokens"]) for r in got],
                             [(i,n,k) for i,(n,k,_) in enumerate(cases)])

    def test_common_prefix_edges(self):
        for cut in range(256,1793,256):
            p=list(range(cut+1))
            self.assertEqual(queue.reusable(p,p),cut)
            self.assertEqual(queue.reusable(p,p[:-1]),cut-256)
            self.assertEqual(queue.reusable(p[:-1],p),cut-256)
            for changed in (cut-1,cut):
                other=p.copy()
                other[changed]=-5
                self.assertEqual(queue.reusable(p,other),cut if changed==cut else cut-256)

    def test_generated_token_credit(self):
        # Prefix covers previous input and its answer, but only the last
        # complete non-final prompt blocks are candidates for reuse.
        old=list(range(257))
        now=list(range(513))
        item=SimpleNamespace(steps=3,line=2,key=2)
        for total,cached in [(512,256),(513,0)]:
            client=SimpleNamespace(json=lambda _,req:reply(513,3,1,cached))
            got=queue.complete_ids(client,item,0,now,old,ring_total=total)
            self.assertEqual(got["generated_tokens"],1)

    def test_credit_mismatch(self):
        item=SimpleNamespace(steps=3,line=2,key=2)
        for total,cached in ((512,0),(513,256),(512,512),(512,True),(512,256.0)):
            client=SimpleNamespace(json=lambda _,req:reply(513,3,1,cached))
            with self.assertRaisesRegex(RuntimeError,"line 2"):
                queue.complete_ids(client,item,0,list(range(513)),list(range(510)),ring_total=total)
        for value in (False,1.0,0,4):
            client=SimpleNamespace(json=lambda _,req:reply(513,3,value,256))
            with self.assertRaisesRegex(RuntimeError,"line 2"):
                queue.complete_ids(client,item,0,list(range(513)),list(range(510)),ring_total=512)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",type=Path,required=True)
    args=p.parse_args()
    source=(args.candidate/"scripts/batch_prompts.py").read_bytes()
    queue=funcs(source)
    print(json.dumps(dict(queue_sha256=sha256(source).hexdigest(),requests_per_mode=len(rows())),
                     sort_keys=True),flush=True)
    unittest.main(argv=[__file__])
