"""Real-model regression checks. Run from the project root."""
import subprocess
import tempfile
from pathlib import Path

model = 'models/stories15M.bin'
tok = 'models/tokenizer.bin'
prompt = 'Once upon a time'


def run(*args, ok=True):
    result = subprocess.run(['build/llm', *args], capture_output=True, text=True)
    if ok:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, (result.returncode, result.stderr)
    return result


reference = run(model, tok, 'fp32', prompt, '64')
assert reference.stdout.startswith(prompt + ', there was a little girl named Lily.')
auto = run(model, tok, 'auto', prompt, '64')
assert auto.stdout == run(model, tok, 'portable', prompt, '64', '2').stdout
vnni = 'backend=vnni' in auto.stderr
if vnni or 'backend=avx2' in auto.stderr:
    assert auto.stdout == run(model, tok, 'avx2', prompt, '64', '2').stdout
with tempfile.TemporaryDirectory() as folder:
    for bits, mode in [('8', 'auto'), ('4', 'q4')]:
        if bits == '4' and not vnni:
            run(model, tok, mode, ok=False)
            continue
        packed = Path(folder) / bits
        run('pack'+bits, model, packed, '2')
        run('pack'+bits, model, packed, '2', ok=False)
        a = run(model, tok, mode, prompt, '64')
        b = run(packed, tok, 'auto', prompt, '64', '2')
        assert a.stdout == b.stdout
        if vnni:
            result = run(packed, tok, 'prefill', prompt + ' a cat fell asleep', '32', '2', '1')
            assert 'kv_cache=identical' in result.stdout
        run(packed, tok, 'fp32', ok=False)
        with packed.open('r+b') as f:
            f.truncate(packed.stat().st_size-1)
        run(packed, tok, ok=False)
    broken = Path(folder) / 'broken'
    broken.write_bytes(bytes(128))
    run(broken, tok, ok=False)
    run(model, broken, ok=False)
    run(model, tok, 'fp32', prompt, '257', ok=False)
    run(model, tok, 'auto', '🌲', '2')
print("Generation, fallback, saved weights, and invalid-input checks passed")
