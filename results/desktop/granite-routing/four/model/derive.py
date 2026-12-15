"""Reproduce the four-worker adaptation of the earlier pinned three-worker driver."""
from pathlib import Path
from hashlib import sha256
import json
import sys

D = Path(__file__).resolve().parent
ROOT = next(p for p in D.parents if (p/"results/desktop/granite-routing/model/run.py").is_file())
prior = ROOT/"results/desktop/granite-routing/model"


def original(file, digest):
    raw = (prior/file).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Changed input "+file)
    return raw.decode()


def derive():
    x = original("study.py","087a00924b1d5ec39e18ec151fc4f88741b2fa27c5bd4abfd43d4bb36ed36898")
    x = x.replace("three-worker", "four-worker").replace("import importlib.util",
          "from contextlib import contextmanager\nfrom unittest.mock import patch")
    x = x[:x.index('BASE = "')] + '''CPUS = [0,1,2,3,4]
THREADS = 4
MASK = "0x1f"
LATE = "509x32"
BATCH = dict(req.BATCH,threads=THREADS,mask=MASK)
MANIFEST = (HERE/"sources.json").read_bytes()
need(sha256(MANIFEST).hexdigest()=="e8349c92b66450ef2383cb24d590c0fe6e6d21c2771d2dc81f8c187a6cdf2e7d",
     "Changed candidate manifest")
PINS = json.loads(MANIFEST)
BASE, PATCH = PINS["base"], PINS["patch_sha256"]
SOURCE = {name:pair["after"] for name,pair in PINS["files"].items()}
SOURCE["tests/desktop_logits.cpp"]="984dd7a9c6d24a654925cbc5788c2ee58e712fe6777448bbe2b35a05bfd7735e"
''' + x[x.index("HELPERS = "):]
    x = x.replace('HELPERS = (','HELPERS = ("scripts/tune_workers.py",')
    x = x.replace("def settings(layout):",'''@contextmanager
def workload(short):
    need(type(short) is bool, "Unexpected profile")
    with (patch.dict(req.CASES, {} if short else {LATE:(509,32)}),
          patch.multiple(req, BATCH=BATCH, CPUS=CPUS)):
        need((LATE in req.CASES) != short, "Wrong replay coverage")
        yield


def settings(layout, short):''')
    x = x.replace('width=WIDTH, threads=3, cpus=req.CPUS, mask="0x15", batch=req.BATCH, ctx=4096,',
                  '''width=WIDTH, threads=THREADS, cpus=CPUS, mask=MASK, batch=BATCH, ctx=4096,
                short=short, ubatch=512 if short else 256, process_mask_check=True,''')
    x = x.replace('        yield number, ("rows" if', '''        if LATE in req.CASES:
            # Four consecutive rounds balance all positions and adjacent pairs.
            warm = (*req.WARM,LATE)
            i = number-1
            cases = (req.COLD, *(warm[(i+k)%4] for k in (0,1,-1,2)))
        yield number, ("rows" if''')
    x = x.replace('set(replays)=={req.B,req.C}', 'set(replays)==set(req.CASES)-{req.A,req.COLD}')
    x = x.replace('settings(layout),"Configuration"', 'settings(layout,LATE not in req.CASES),"Configuration"')
    x = x.replace('    verify(item,*(read(opts.proof) if opts.proof else ()))\n    show(item)',
          '''    with workload(item["identity"]["settings"]["short"]):
        verify(item,*(read(opts.proof) if opts.proof else ()))
        show(item)''')
    y = original("run.py","730d4fdeacb4805140192fb46e630ea4b35b5ed3a2c04f041b0c0170b1db0fd0")
    y = y.replace("Check Granite layouts", "Check four-worker Granite layouts")
    y = y.replace("from functools import partial", "from functools import partial\nfrom contextlib import contextmanager")
    y = y.replace('bench.check_logits(binary, mode, model, 3,', 'bench.check_logits(binary, mode, model, s.THREADS,')
    y = y.replace('"0x15"', 's.MASK').replace('model,"3","3","1"', 'model,str(s.THREADS),str(s.THREADS),"1"')
    y = y.replace('    # Preserve the established', '''    import tune_workers
    launch_server = local.running

    @contextmanager
    def checked(*args, **kw):
        with launch_server(*args,ubatch_size=settings["ubatch"],**kw) as client:
            need(client.ubatch_size==settings["ubatch"] and client.batch==s.BATCH,
                 "Microbatch or prompt pool changed")
            yield client
            tune_workers.check_masks(client.pid, dict(mask=s.MASK,threads=s.THREADS,
                                          batch_mask=s.MASK,batch_threads=s.THREADS))

    # Preserve the established''')
    y = y.replace('partial(local.running,extra=', 'partial(checked,extra=')
    y = y.replace('==req.CPUS','==s.CPUS').replace('s.settings(a.weights)', 's.settings(a.weights,a.short)')
    y = y.replace('if row["case"] in (req.B, req.C):', 'if row["case"] not in (req.COLD, req.A):')
    y = y.replace('    parser.add_argument("--repo"', '''    parser.add_argument("--short",action="store_true",help="Only 15 and 128 input tokens, microbatch 512")
    parser.add_argument("--repo"''')
    y = y.replace('build/granite55', 'build/rows456')
    i = y.index("    result=run(args)")
    y = y[:i] + "    with s.workload(args.short):\n" + "".join("    "+t for t in y[i:].splitlines(True))
    return {"study.py":x, "run.py":y}


if __name__=="__main__":
    for key,text in derive().items():
        compile(text,key,"exec")
        if len(sys.argv)==2:
            with (Path(sys.argv[1])/key).open("x") as f:
                f.write(text)
        if (D/key).read_text()!=text:
            raise ValueError("Changed generated file "+key)
    print("Two four-worker helpers match the original sources plus checked adaptations.")
