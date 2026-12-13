"""Shared choices for the demo and benchmarks. All generated tokens are verified."""

# Depth, logit margin, alternate leaves per node, confidence cutoff, draft vocabulary.
OPTIONS = {
    'q05': (4,1.25,1,0,32768),
    'q15': (5,2,2,0.4,65536),
    'q30': (5,2,2,0.4,65536),
    'tiny': (3,1.5,2,0,0),
}


def draft_args(model):
    draft = 'tiny' if model=='tiny' else 'q05'
    depth,gap,branches,confidence,shortlist=OPTIONS[model]
    return ['--draft',f'models/{draft}/bf16.gguf','--speculate',str(depth),
            '--margin',str(gap),'--branches',str(branches),
            '--confidence',str(confidence),'--shortlist',str(shortlist)]
