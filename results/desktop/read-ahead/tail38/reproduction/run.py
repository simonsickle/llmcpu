"""Direct comparison with the pinned look37 reader. Only the actual-demand sentinel changes."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from tail_trace import KEYS, validate

D=Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd() / "scripts"))
import bench_gguf_reads as b

def arms(stage):
    for base in ("observe","issue") if stage=="both" else (stage,):
        yield base
        yield base+"-tail"


def modes(next_plane=None,*,scores=False,route_metadata=False):
    if not route_metadata:
        raise ValueError("Both arms require metadata priority")
    result=dict.fromkeys(arms(next_plane),"stream-gguf")
    return {"mapped":"mapped","layer":"stream-gguf",**result} if scores else result


old_env=b.environment
old_proof=b.proof

def environment(mode,route_metadata=False):
    env=old_env(mode.removesuffix("-tail"),route_metadata)
    if mode.endswith("-tail"):
        env["LLMCPU_RAW_TAIL"]="1"
    return env


def proof(lines,mode,steps,*,checks=False,cold=False,route_metadata=False):
    base=mode.removesuffix("-tail")
    result=old_proof(lines,base,steps,checks=checks,cold=cold,route_metadata=route_metadata)
    rows=result.get("next_plane",[])
    caps=[4 if (b.CHUNKS[i]==1 if steps is None else checks or i%steps!=0) else 8 for i in range(len(rows))]
    result["tail"]=validate(lines,rows,mode!=base,caps)
    if result["tail"]:
        prefix=result["tail"] if checks else result["tail"][:steps]
        totals={k:sum(g[k] for g in prefix) for k in KEYS}
        print(mode,"tail only",totals,flush=True)
        result["tail_total"]=totals
    return result


def pair(args):
    model=args.model
    sha=b.fetch_desktop.PACKAGES[b.MODEL][2][model.name]
    server=b.local.runtime("cpu",None,{})
    identity=b.weight_cache.identity(server)
    order=list(arms(args.next_plane))
    reference=None
    rounds=[]
    with b.owned_gguf(model,sha,b.fetch_desktop.SINGLE_FILE_BYTES[b.MODEL],args.drop_gguf) as prepare:
        for i in range(args.rounds):
            group={}
            for mode in order:
                row=group[mode]=b.launch(args,mode,prepare)
                signature=(row["input_sha256"],row["first"]["output_sha256"],row["layer_selected_bytes"])
                if not reference:
                    reference=signature
                if (reference!=signature or row["repeat"]["output_sha256"]!=signature[1] or
                        b.weight_cache.identity(server)!=identity):
                    raise ValueError("Changed inputs, outputs, selection size or runtime")
                print(i+1,mode,"launch s",round(row["launch"]["wall_s"],3),"repeat s",
                      round(row["repeat"]["wall_s"],3),flush=True)
            rounds.append(group)
            order=order[1:]+order[:1]
    pairs={m:(m.removesuffix("-tail"),m) for m in order if m.endswith("-tail")}
    ratios=b.speedups(rounds,pairs,("launch","first","repeat"))
    print("paired speedups vs original trigger",ratios)
    return dict(threads=args.threads,mask=args.mask,ctx=b.CTX,steps=args.steps,cpus=sorted(os.sched_getaffinity(0)),
                stage=args.next_plane,route_metadata=True,prompt=args.prompt,drop_gguf=args.drop_gguf,
                model_sha256=sha,server_sha256=b.weight_cache.sha256(server),rounds=rounds,
                median_paired_speedup_over_look37=ratios)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True,help="Private llama-server with adjacent check-desktop-logits")
    p.add_argument("--stage",choices=("observe","issue","both"),default="observe")
    p.add_argument("--scores",choices=("decode","full"))
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--prompt",choices=b.PROMPTS,default="tiny")
    p.add_argument("--drop-gguf",action="store_true",help="Close other users first. Uses the pinned owned file only.")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if sys.platform!="linux" or args.rounds<1 or args.out.exists():
        p.error("Use Linux, a new report and positive rounds")
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)!=3 or cpus[-1]>255:
        p.error("Pin to three CPUs with taskset")
    exe=args.binary.resolve(strict=True)
    if exe.name!="llama-server" or not exe.is_file():
        p.error("An existing private server is required")
    args.threads=3
    args.mask=None if args.scores else hex(sum(1<<c for c in cpus))
    args.steps=16 if args.scores else 8
    args.model=b.local.resolve_model(b.MODEL)
    args.next_plane=args.stage
    args.route_metadata=True

    def runtime(backend,server,env):
        if backend!="cpu" or server:
            raise ValueError("Unexpected runtime override")
        return exe

    with patch.object(b.local,"runtime",runtime),patch.multiple(b,modes=modes,environment=environment,proof=proof):
        result=b.check_scores(args) if args.scores else pair(args)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
