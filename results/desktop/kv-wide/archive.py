"""Audit an incremental archive of grouped attention checks and paired timings."""
import argparse
from contextlib import redirect_stdout
from gzip import GzipFile, decompress
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"probe/direct"))
import control as direct
from control import r,eq,need

SOURCE="f9e9e3922f358bd491ec29f502f1475b48e12cdd21d3a9eb21c334431906222f"
RECEIPTS=HERE/"receipts"
DISABLED=("STOCK=1 GROUPED_KV=0 GROUPED_KV=01 KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 "
          "NO_F32=1 absent").split()
PHASES=("kvbench65-check","kvdirect65-check","kvbench65-time","kvdirect65-time")
LABELS={f"{part}-{alias}":(part,alias) for alias in r.MODELS for part in PHASES}
AUX=("sources.json","README.md","archive.py","test_archive.py","fresh.py")
GENERATED=("summary.json","summary.md","manifest.json")


def encode(value):
    return (json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode()


def packed(raw):
    sink=BytesIO()
    with GzipFile(filename="",mode="wb",fileobj=sink,compresslevel=5,mtime=0) as out:
        out.write(raw)
    data=sink.getvalue()
    need(decompress(data)==raw,"Lossy gzip stream")
    return data


def check_inputs():
    data=(HERE/"sources.json").read_bytes()
    need(r.sha(data)==SOURCE,"Changed source pins")
    source=r.read(data)
    for name,expected in source["files"].items():
        need(r.digest(HERE/name)==expected,"Changed evidence "+name)
    need(source["upstream"]==r.UPSTREAM and source["staff"]==r.digest(r.STAFF),"Upstream or staff ID")
    guard=RECEIPTS/"guard"
    expected_inputs={**r.hashes(r.HERE/"static.sha256"),
        **{k:v for k,v in r.hashes(r.HERE/"source.sha256").items()
           if k in ("src/desktop/cpu.hpp","src/desktop/grouped_attention.inc",
                    "src/desktop/kquants.S","src/desktop/dispatch.cpp")}}
    eq(r.hashes(guard/"inputs.sha256"),expected_inputs,"Guard and linked input mismatch")
    native=HERE/"native"
    eq(r.hashes(guard/"drivers.sha256"),{f:r.digest(native/f) for f in ("kvwide.cpp","guard.cpp","check.sh")},
       "Guard source mismatch")
    dump=decompress((guard/"dump.log.gz").read_bytes())
    need(r.sha(dump)==r.hashes(guard/"binary.sha256")["dump.log"] and
         dump.count(b"vcvtph2ps zmm")>=16 and dump.count(b"vfmadd")>=32,"Wrong AVX-512 disassembly")
    rows=5*sum(range(1,49))
    count=5*sum(2*n+256 for n in range(1,49))
    fallback=5*(2*49+256)+sum(2*n+512 for n in (1,3,48))
    enabled=f"PASS AVX512=1 rows={rows} checked={count} fallback={fallback}\n".encode()
    disabled=b"PASS AVX512=0 rows=0 checked=0 fallback=0\n"
    need((guard/"base.log").read_bytes()==enabled,"Wrong active guard counts")
    for key in DISABLED:
        need((guard/(key+".log")).read_bytes()==disabled,"Disabled guard "+key)
    need((guard/"session.log").read_bytes()==enabled+len(DISABLED)*disabled,"Guard transcript")
    static=r.hashes(r.HERE/"static.sha256")
    build={}
    for kind,owner in (("paired",r.HERE),("direct",direct.HERE)):
        root=RECEIPTS/kind
        drivers=r.hashes(root/"drivers.sha256")
        binary=r.hashes(root/"binary.sha256")
        need(binary["kvwide.cpp"]==r.WRAPPER==r.digest(native/"kvwide.cpp"),"Kernel source identity")
        values=dict(binary=binary,drivers=drivers)
        if kind=="paired":
            values.update(launcher=r.digest(owner/"run.py"),archives=static)
            r.validate_build(values)
        else:
            values["controller"]=r.digest(owner/"control.py")
            direct.validate_build(values)
        expected="".join(f"{n}: OK\n" for n in [*static,*r.hashes(r.HERE/"source.sha256")])
        expected=expected*2+"".join(f"{n}: OK\n" for n in drivers)
        need((root/"build.log").read_bytes()==expected.encode()+(root/"binary.sha256").read_bytes(),
             "Build transcript "+kind)
        build[kind]=values
    return source,build


def transcript(doc,is_direct):
    cfg=doc["settings"]
    text=StringIO()
    with redirect_stdout(text):
        if not is_direct:
            for phase in cfg["env"]:
                print(phase,"verified",cfg["lengths"],"singleton steps",r.STEPS)
            if cfg["check"]:
                for n in cfg["lengths"]:
                    print("b13171 matched",n,r.STEPS*r.WIDTH,"FP32 values")
            r.show(doc)
        else:
            for n in cfg["lengths"]:
                print("Verified both resident processes at",n,"tokens")
                if not cfg["check"]:
                    for i in range(1,len(r.FIRST)+1):
                        print(n,"pair",i,"complete")
            if cfg["check"]:
                print("PASS",doc["summary"]["fp32_per_arm"],"FP32 values per process vs primary")
            else:
                for n,totals in doc["summary"].items():
                    for clock in ("wall_ns","cpu_ns"):
                        s=totals[clock]
                        print(f"{n} {clock} default {s['default_ms']:.3f} to wide {s['wide_ms']:.3f} ms "
                              f"paired {s['paired']:.4f}x {s['wins']}/8 MAD {s['mad']:.4f} "
                              f"default first {s['default_first']:.4f}x wide first {s['wide_first']:.4f}x")
                print("PASS serial process windows with exact scores and coverage")
    return text.getvalue().encode()


def requirements(names,complete,requested):
    need(names and set(names)<=set(LABELS),"Empty study or unknown report")
    models={LABELS[k][1] for k in names}
    for name in names:
        phase,model=LABELS[name]
        need(PHASES[0]+"-"+model in names,"Missing primary check for "+name)
        if phase==PHASES[3]:
            need(PHASES[1]+"-"+model in names,"Missing direct check")
    if complete:
        for model in models:
            need(all(k+"-"+model in names for k in PHASES),"Missing proof or timing for "+model)
    need(set(requested)<=models,"Missing requested model")


def inspect(pairs,build,complete=False,requested=()):
    requirements(pairs,complete,requested)
    stats={}
    for name,(phase,model) in LABELS.items():
        if name not in pairs:
            continue
        raw,log=pairs[name]
        doc=r.read(raw)
        cfg=doc["settings"]
        check=phase.endswith("check")
        is_direct=phase.startswith("kvdirect")
        need(cfg["check"] is check and cfg["model"]==model,"Capture filename mismatch")
        eq(doc["build"],build["direct" if is_direct else "paired"],"Wrong measured build for "+name)
        primary=pairs[PHASES[0]+"-"+model][0]
        if is_direct:
            direct_raw=None if check else pairs[PHASES[1]+"-"+model][0]
            direct.verify(doc,primary,direct_raw)
        else:
            r.verify(doc,None if check else primary)
        need(transcript(doc,is_direct)==log,"Console output changed for "+name)
        stats[name]=dict(lengths=cfg["lengths"],summary=doc["summary"])
    return stats


def load(paths):
    pairs={}
    for path in paths:
        need(path.suffix==".json" and path.stem in LABELS and path.stem not in pairs,
             "Expected original report filenames")
        pairs[path.stem]=path.read_bytes(),path.with_suffix(".log").read_bytes()
    return pairs


def read_stored():
    directory=HERE/"raw"
    entries={p.name for p in directory.iterdir()}
    stored,pairs={},{}
    for label in LABELS:
        name,log=label+".json.gz",label+".log"
        if name not in entries:
            continue
        need(log in entries,"Missing log for "+label)
        entries.remove(name)
        entries.remove(log)
        data=(directory/name).read_bytes()
        need(data[:8]==bytes.fromhex("1f8b080000000000"),"Unexpected compression metadata")
        stored[label]=data
        pairs[label]=decompress(data),(directory/log).read_bytes()
    need(not entries,"Unexpected archive entries")
    return stored,pairs


def command(label,lengths):
    phase,model=LABELS[label]
    direct_stage=phase.startswith("kvdirect")
    timing=phase.endswith("time")
    runner="direct/control.py" if direct_stage else "run.py"
    work="direct" if direct_stage else "paired"
    name="time" if timing else "check"
    prefix=f" --prefix {lengths[0]}" if len(lengths)==1 and not timing else ""
    args=f'--primary "$out/{PHASES[0]}-{model}.json" ' if direct_stage else ""
    if timing:
        args+=f'--proof "$out/{PHASES[int(direct_stage)]}-{model}.json" '
    return (f'taskset -c 0,2,4 python3 -BuS "$fresh/probe/{runner}" {name} {model}{prefix} '
            f'--work "$work/{work}" {args}--out "$out/{label}.json" > "$out/{label}.log" 2>&1')


def render(stats):
    lines=["# Grouped KV results","","[Method and replay](README.md) · [Original records](manifest.json) · "
           "[All ratios](summary.json)","","## Byte comparisons","",
           "The local check compares the last prompt output and sixteen singleton decode vectors at each length. "
           "The independent b13171 checker replays the sixteen singleton inputs. "
           "The direct comparison checks both resident processes against the original local record.","",
           "| Model | Prompt lengths | Local FP32 values per path | Independent FP32 values | Direct FP32 per process |",
           "|---|---|---:|---:|---:|"]
    for alias in r.MODELS:
        label=PHASES[0]+"-"+alias
        if label not in stats:
            continue
        control=stats[label]
        nums=control["summary"]
        link=PHASES[1]+"-"+alias
        extra=(f"[{stats[link]['summary']['fp32_per_arm']:,}](raw/{link}.json.gz)" if link in stats else "Pending")
        lengths=", ".join(str(n) for n in control["lengths"])
        lines.append(f"| [{alias}](raw/{label}.json.gz) | {lengths} | {nums['values_per_path']:,} | "
                     f"{nums['upstream_values']:,} | {extra} |")
    measured=[k for k in stats if LABELS[k][0].endswith("time")]
    if not measured:
        lines+=["","These records establish score and dispatch agreement. Timing comparisons are pending."]
    else:
        lines+=["","## Single-token decode time","",
                "Each pair replays the same sixteen token IDs. A ratio above one favors grouped AVX-512. "
                "The time columns show the median of the eight per-pass graph averages. "
                "The table also reports median paired ratios and their median "
                "absolute deviations (MAD). Order splits show the median when the named baseline or the new "
                "kernels ran first. CPU ratios use process time summed over all workers.","",
                "| Baseline | Model | Prefix | Base ms | Wide ms | Wall ratio | Wins | MAD | Base first | Wide first | CPU ratio |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key in measured:
            phase,alias=LABELS[key]
            old=phase==PHASES[2]
            base="Grouped F16C" if old else "Default"
            for n,summary in stats[key]["summary"].items():
                w,c=summary["wall_ns"],summary["cpu_ns"]
                ms,first=(w["old_ms"],w["old_first"]) if old else (w["default_ms"],w["default_first"])
                lines.append(f"| [{base}](raw/{key}.json.gz) | {alias} | {int(n):,} | {ms:.3f} | "
                             f"{w['wide_ms']:.3f} | {w['paired']:.4f}× | {w['wins']}/8 | {w['mad']:.4f} | "
                             f"{first:.4f}× | {w['wide_first']:.4f}× | {c['paired']:.4f}× |")
        lines+=["","The grouped F16C comparison switches kernels within one warmed process. "
                "The default comparison alternates two synchronized resident processes. "
                "Compare arms within the same row. The same implementation can have different "
                "absolute times in separate runs on this shared host.","",
                "These observations cover fixed histories and one three-worker placement. "
                "The measurements exclude model loading, prefill, token sampling and HTTP serving."]
    return ("\n".join(lines)+"\n").encode()


def generated(source,stored,pairs,stats):
    reports={}
    for label,s in stats.items():
        raw,log=pairs[label]
        reports[label]=dict(bytes=len(raw),sha256=r.sha(raw),gzip_sha256=r.sha(stored[label]),
                            log_sha256=r.sha(log),command=command(label,s["lengths"]))
    inputs={f:r.digest(HERE/f) for f in AUX}
    outputs={"manifest.json":encode(dict(inputs=inputs,reports=reports)),
             "summary.md":render(stats),"summary.json":encode(stats)}
    entries={**source["files"],**inputs,**{f:r.sha(data) for f,data in outputs.items()}}
    for label,data in reports.items():
        entries[f"raw/{label}.json.gz"]=data["gzip_sha256"]
        entries[f"raw/{label}.log"]=data["log_sha256"]
    outputs["SHA256SUMS"]="".join(f"{h}  {name}\n" for name,h in sorted(entries.items())).encode()
    return outputs


def update(paths,complete=False,requested=()):
    source,build=check_inputs()
    stored,pairs={},{}
    folder=HERE/"raw"
    if folder.exists() or any((HERE/n).exists() for n in (*GENERATED,"SHA256SUMS")):
        stored,pairs=read_stored()
        old=inspect(pairs,build,complete and not paths,requested if not paths else ())
        for name,raw in generated(source,stored,pairs,old).items():
            need((HERE/name).read_bytes()==raw,"Changed archive, checker or "+name)
        if not paths:
            return pairs,old
    new=load(paths)
    need(all(k not in pairs or pairs[k]==v for k,v in new.items()),"Refusing changed measurement")
    fresh=set(new)-set(pairs)
    pairs.update(new)
    stats=inspect(pairs,build,complete,requested)
    if fresh:
        for label in fresh:
            stored[label]=packed(pairs[label][0])
        outputs=generated(source,stored,pairs,stats)
        folder.mkdir(exist_ok=True)
        for label in sorted(fresh):
            for suffix,raw in ((".json.gz",stored[label]),(".log",pairs[label][1])):
                with (folder/(label+suffix)).open("xb") as out:
                    out.write(raw)
        for name,raw in outputs.items():
            (HERE/name).write_bytes(raw)
    return pairs,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--add",type=Path,nargs="+",help="Append the original capture files with their logs")
    group.add_argument("--extract",type=Path,help="Restore the original JSON and logs in a new directory")
    group.add_argument("--commands",action="store_true",help="Produce shell commands for the archived schedule")
    parser.add_argument("--complete",action="store_true",help="Require four reports per recorded model")
    parser.add_argument("--require",action="append",choices=r.MODELS,default=[])
    parser.add_argument("--sources-only",action="store_true",help="Check source and native guard receipts only")
    args=parser.parse_args()
    if args.sources_only:
        need(not args.add and not args.extract and not args.commands and not args.complete and not args.require,
             "Source-only mode cannot process reports")
        check_inputs()
        print("PASS native source receipts, guard checks and probe builds")
        return
    pairs,stats=update(args.add or [],args.complete,args.require)
    if args.commands:
        for key,s in stats.items():
            print(command(key,s["lengths"]))
        return
    if args.extract:
        args.extract.mkdir()
        for key,(raw,log) in pairs.items():
            (args.extract/(key+".json")).write_bytes(raw)
            (args.extract/(key+".log")).write_bytes(log)
    print("PASS",len(stats),"KV records with original source, guard, launch and output checks")


if __name__=="__main__":
    try:
        main()
    except (OSError,KeyError,RuntimeError,ValueError,TypeError,IndexError,EOFError) as exc:
        raise SystemExit("DECLINED KV evidence. "+str(exc)) from exc
