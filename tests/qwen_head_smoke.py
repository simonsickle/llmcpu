"""Optional native Qwen2.5 0.5B smoke check. Requires AVX-512 BF16 and VNNI."""
from pathlib import Path
import re
import subprocess
import tempfile

from qwen_integration import DEV, MODEL, PROGRAM, outputs, run


def check(directory):
    ids = directory / 'inputs.ids'
    prompt = Path(DEV).read_text().splitlines()[0]
    ids.write_text(f'785\n{prompt}\n785\n')
    options = ['--input', ids, '--steps', 4, '--threads', 3, '--repeat', 2, '--profile']
    direct, log = run(*options)
    assert 'head_screen=' not in log and 'screen_rows=' not in log and 'head_storage=' not in log
    packed = re.findall(r'\bvocab_bytes=(\d+)$', log, re.MULTILINE)
    assert len(packed) == 1 and int(packed[0]) > 0
    assert len(direct) == 6
    assert outputs(direct[:3]) == outputs(direct[3:])
    assert direct[0]['outputs'] == direct[2]['outputs']
    expected = 151936 * sum(row['generated'] for row in direct)
    survivors = []
    for flag, mode in [('--screen-head', 'greedy'), ('--shadow-head', 'shadow')]:
        rows, log = run(*options, flag)
        assert outputs(rows) == outputs(direct)
        assert f'head_screen={mode} plane_bytes={151936 * (896 + 16)}' in log
        storage = 'mapped' if mode == 'greedy' else 'packed'
        assert re.findall(r'^head_storage=(\w+)$', log, re.MULTILINE) == [storage]
        head_bytes = re.findall(r'\bvocab_bytes=(\d+)$', log, re.MULTILINE)
        assert head_bytes == (['0'] if mode == 'greedy' else packed)
        counts = re.findall(r'^screen_rows=(\d+) screen_kept=(\d+) screen_errors=0 screen_fallbacks=0$',
                            log, re.MULTILINE)
        assert len(counts) == 1
        total, kept = map(int, counts[0])
        assert total == expected and 0 < kept < total
        checked = expected if mode == 'shadow' else 0
        assert re.findall(r'^screen_checked=(\d+)$', log, re.MULTILINE) == [str(checked)]
        survivors.append(kept)
    assert survivors[0] == survivors[1]

    # Qwen2.5 chat prompt asking for only the answer to 2 + 2. The model
    # ends before the 12-token cap. Count only the positions it used.
    ids.write_text('151644 8948 198 2610 525 264 10950 17847 13 151645 198 151644 872 198 '
                   '3838 374 220 17 488 220 17 30 17841 448 1172 279 1372 13 151645 198 151644 77091 198\n')
    for extra in ([], ['--screen-head'], ['--shadow-head']):
        rows, log = run('--input', ids, '--steps', 12, '--stop', '--threads', 2, '--repeat', 2, *extra)
        assert len(rows) == 2 and all(r['outputs'] == [[19, 151645]] for r in rows)
        if extra:
            assert 'screen_rows=607744 ' in log
            assert 'screen_checked=' + ('607744' if extra[0] == '--shadow-head' else '0') in log

    # Reject incompatible modes before loading weights or opening a dump.
    dump = directory / 'existing.f32'
    dump.write_bytes(b'unchanged')
    for flag in ['--screen-head', '--shadow-head']:
        for args in [('--score', '--dump', dump), ('--draft', MODEL), ('--raw',),
                     ('--lookup', 4), ('--streams', 2), ('--shadow-head',)]:
            p = subprocess.run([PROGRAM, MODEL, flag, *map(str, args)], capture_output=True, text=True)
            assert p.returncode == 1 and not p.stdout and 'screening' in p.stderr
    assert dump.read_bytes() == b'unchanged'


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        check(Path(temp))
    print('Direct, screened and shadow outputs agree. Incompatible modes leave dumps untouched.')
