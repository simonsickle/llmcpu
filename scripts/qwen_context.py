"""Verify CPU reductions on long, nontrivial prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from qwen_bench import OUT, MODELS


def check(model,threads):
    folder = 'tiny' if model=='tiny' else 'qwen'
    ids = Path('tests', folder,'validation.ids').read_text().split()
    vocab = 32000 if model=='tiny' else 151936
    blocks = {}
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp,'input')
        dump = Path(tmp,'logits')
        for group, length in [(512,582), (257,292)]:
            # One case tests two tiled batches. The other also switches
            # from tiled to scalar online attention beyond 256 positions.
            inputs.write_text(' '.join((ids*2)[:length+1])+'\n')
            hashes={}
            for name in ('llama-reference','qwen'):
                args = [f'build/{name}',f'models/{model}/bf16.gguf','--input',inputs,
                        '--threads',str(threads),'--score','--batch-math','--group',str(group),'--dump',dump]
                res = subprocess.run(args, text=True, capture_output=True, check=True)
                if json.loads(res.stdout)['positions']!=length or dump.stat().st_size!=vocab*length*4:
                    raise ValueError('Unexpected logit count')
                with dump.open('rb') as f:
                    hashes[name]=hashlib.file_digest(f, "sha256").hexdigest()
                print(model,name,group,hashes[name],flush=True)
            if len(set(hashes.values()))!=1:
                raise AssertionError('Tiled attention differs from reference')
            blocks[group]={'positions':length,'logits':vocab*length,'sha256':hashes}
    (OUT / f'{model}-context.json').write_text(json.dumps(blocks,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',nargs='+',choices=MODELS)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    for model in a.models:
        check(model,a.threads)
