"""Check every logit against the saved EPYC llama.cpp reference on the same inputs."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def check(model, threads, output):
    result = {}
    for label, args in [('quality', []), ('grouped', ['--batch-math', '--group', '48'])]:
        expected_path = Path('results/bf16', f'{model}-{label}.json')
        expected = json.loads(expected_path.read_text())['summary']['llama']
        inputs = 'tests/tiny/validation.ids' if model=='tiny' else 'tests/qwen/validation.ids'
        with tempfile.TemporaryDirectory() as tmp:
            logits = Path(tmp, 'logits.f32')
            command = ['build/qwen-avx2', f'models/{model}/bf16.gguf', '--threads', str(threads),
                       '--input', inputs, '--score', '--dump', str(logits), *args]
            proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, check=True)
            rows = [json.loads(line) for line in proc.stdout.splitlines()]
            with logits.open('rb') as f:
                digest = hashlib.file_digest(f,'sha256').hexdigest()
            actual = {'positions':sum(r['positions'] for r in rows), 'logits':logits.stat().st_size//4,
                      'logit_sha256':digest, 'reference':str(expected_path),
                      'equal':digest==expected['logit_sha256']}
            result[label] = actual
            print(model,label,actual,flush=True)
    if output:
        output.mkdir(parents=True,exist_ok=True)
        (output/f'{model}-avx2.json').write_text(json.dumps(result,indent=2)+'\n')
    if not all(x['equal'] for x in result.values()):
        raise AssertionError(f'{model} AVX2 logits differ from saved native llama.cpp')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('models',nargs='*',default=['q05'])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    for m in args.models:
        check(m,args.threads,args.output)
