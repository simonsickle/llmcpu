"""Validate a complete timing transcript and print paired ratios."""
from pathlib import Path
from statistics import median
import sys

orders=((0,1,2),(1,2,0),(2,0,1),(0,2,1),(2,1,0),(1,0,2))
def need(value,detail):
    if not value:
        raise ValueError(detail)

def parse(lines):
    it=iter(lines)
    need(next(it)=='PASS 36 worker chunks, 74880 FP32 per arm, 14 explicit declines','guard')
    current=None
    all_cases={}
    for columns,visible in ((2304,2049),(3840,3585)):
        records=[]
        for r in range(-1,12):
            order=(0,1,2) if r<0 else orders[r%6][::1 if r<6 else -1]
            times={}
            for place,arm in enumerate(order):
                line=next(it)
                fields=line.split()
                need(len(fields)==9 and fields[0]=='interval','record')
                cpu,padded,positions,run,pos,mode,wall,thread=map(int,fields[1:])
                need((padded,positions,run,pos,mode)==(columns,visible,r,place,arm),'order')
                if current is None:
                    current=cpu
                need(cpu==current and cpu>=0 and wall>0 and thread>0,'timers or migration')
                need(line=='interval '+' '.join(map(str,[cpu,padded,positions,run,pos,mode,wall,thread])),
                     'noncanonical row')
                times[mode]=(place,wall,thread)
            if r>=0:
                records.append(times)
        need(next(it)==f'PASS {visible} visible rows, 8 layers, 12 rotations, all partials exact','footer')
        all_cases[visible]=records
    need(next(it,None) is None,'trailing data')
    return current,all_cases

def summarize(lines):
    cpu,cases=parse(lines)
    print('CPU',cpu,'three serial partial chunks, eight synthetic layers')
    names=['original','heads','blocks']
    for visible,rows in cases.items():
        for field,metric in enumerate(['wall','thread'],1):
            for first,second in ((0,1),(0,2),(1,2)):
                ratios=[t[first][field]/t[second][field] for t in rows]
                split=lambda earlier: median(v for v,t in zip(ratios,rows)
                                          if (t[first][0]<t[second][0])==earlier)
                ms=lambda arm: median(t[arm][field] for t in rows)/8e6
                m=median(ratios)
                mad=median(abs(v-m) for v in ratios)
                print(visible,metric,names[first],f'{ms(first):.4f}',names[second],f'{ms(second):.4f}',
                      'ms/layer',f'{m:.4f}x',f'{sum(v>1 for v in ratios)}/12',
                      f'MAD {mad:.4f}',f'first arm earlier {split(True):.4f}x',
                      f'second arm earlier {split(False):.4f}x')

if __name__=='__main__':
    path=Path(sys.argv[1])
    summarize(path.read_text(encoding='ascii').splitlines())
