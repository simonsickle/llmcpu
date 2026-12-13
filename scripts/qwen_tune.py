"""Choose lookahead on four development prompts separate from the speed tests."""
from pathlib import Path
import argparse
import csv
from qwen_bench import run, verify, rates, OUT, MODELS

# depth, gap for alternative leaves, alternatives per position, confidence,
# and number of draft vocabulary rows to search (0 uses the entire vocabulary).
TRIALS = [
    (0,0,0,0,0),
    (3,1.5,2,0,0),
    (3,1.5,2,0,32768),
    (4,1.25,1,0,32768),
    (5,1.5,2,0.50,32768),
    (5,2.0,2,0.40,65536),
    (5,2.0,1,0.25,0),
    (5,2.0,2,0,0),
]


def tune(model, steps):
    work = Path('tests','tiny' if model=='tiny' else 'qwen','dev.ids')
    draft = 'tiny' if model=='tiny' else 'q05'
    with (OUT/f'{model}-tuning.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['depth','margin','branches','confidence','shortlist','decode_tps',
                         'including_prefill_tps','passes','drafts','accepted','leaves','hits'])
        for i,trial in enumerate(TRIALS):
            depth,margin,branches,confidence,shortlist = trial
            extra = []
            if depth:
                extra=['--draft',f'models/{draft}/bf16.gguf','--speculate',depth,
                       '--margin',margin,'--branches',branches,'--confidence',confidence,
                       '--shortlist',shortlist]
            rows = run(model,f'dev-{i}',['--input',work,'--steps',steps,*extra])
            if not depth:
                control=rows
            verify(control,rows)
            stats=[sum(r[k] for r in rows) for k in ('passes','drafts','accepted','leaves','hits')]
            row=[*trial, *map(lambda x:round(x,3),rates(rows)), *stats]
            writer.writerow(row)
            print(row,flush=True)
            f.flush()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',nargs='+',choices=MODELS)
    p.add_argument('--steps',type=int,default=48)
    a=p.parse_args()
    for model in a.models:
        tune(model,a.steps)
