"""Summarize medians, retaining raw samples under results/."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['model','threads','bits','positions','top1_matches','mean_kl_nats',
                 'mean_tv','fp32_tps','assembly_tps','paired_speedup','llama_cpp_tps'])
for model in ('stories15M','stories110M','tinyllama'):
    for bits, mode in ((8,'bench'),(4,'bench4')):
        path = Path(f'results/{model}-{mode}.txt')
        if not path.exists():
            continue
        config, quality, *trials = [
            dict(field.split('=') for field in line.split())
            for line in path.read_text().splitlines()]
        assert len(trials) == 5
        external, = json.loads(Path(f'results/{model}-q{bits}_0.json').read_text())
        assert external['n_threads'] == int(config['threads'])
        assert external['n_gen'] == int(quality['steps'])
        assert external['n_gpu_layers'] == 0
        writer.writerow([model,config['threads'],bits,quality['steps'],quality['matches'],
                         quality['mean_kl'],quality['mean_tv'],
                         *(median(float(t[k]) for t in trials)
                           for k in ('fp32_tps','quant_tps','speedup')),
                         median(external['samples_ts'])])
