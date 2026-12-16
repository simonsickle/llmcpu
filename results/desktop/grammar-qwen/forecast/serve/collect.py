"""Replay Qwen schema checks, including rejected proposals and timing eligibility."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import schema_protocol as p
from schema_protocol import digest, need

HERE = Path(__file__).resolve().parent
DESKTOP = next(f/"results/desktop" for f in HERE.parents if (f/"results/desktop/grammar-qwen.md").is_file())
BUILD = DESKTOP/"avx512/prompt-attention/variants"
MODELS = {"q3":"qwen3-0.6b", "q2":"qwen2.5-1.5b"}
CASES = {m+"-"+step:(model,step) for m,model in MODELS.items() for step in ("proof","avx2","time")}
FIXED = ("README.md","run.py","schema_protocol.py","test_protocol.py","collect.py","test_collect.py")
OUTPUT = ("captures.json","summary.md","SHA256SUMS")
PINS = "launch.sha256"


def check_manifest(pins):
    obj = json.loads((BUILD/"schema108.json").read_bytes())
    need(obj["candidate"]=="schema108","Wrong link record")
    entries = {k:h for h,k in (s.split("  ",1) for s in (BUILD/"source.sha256").read_text().splitlines())}
    src = entries | obj["changed"]
    paths = {k:v for k,v in src.items() if Path(k).parent==Path("src/desktop") or
             (Path(k).parent==Path("scripts") and k.endswith(".py"))}
    paths[p.BINARY] = obj["products"]["bin/llama-server"]
    for key in ("run.py","schema_protocol.py"):
        paths["driver/"+key] = digest(Path(p.__file__).with_name(key).read_bytes())
    need(pins=="".join(h+"  "+k+"\n" for k,h in sorted(paths.items())).encode(),"Different driver, source or server")
    for model in MODELS.values():
        p.config(model,pins)


def name(key,ext):
    return "schema108-"+key+"."+ext


def original(path):
    need(path.name in {name(k,"json") for k in CASES},"Unknown report name")
    need(not path.with_suffix(".rejected.json").exists(),"Rejected capture")
    return {f.name:f.read_bytes() for f in (path,path.with_suffix(".log"))}


def replay(files,pins):
    keys = [k for k in CASES if name(k,"json") in files]
    need(keys and set(files)=={name(k,e) for k in keys for e in ("json","log")},"Incomplete or unknown capture")
    captures = {}
    for key in keys:
        model,step = CASES[key]
        prefix = key.split("-")[0]
        proof = None
        if step!="proof":
            need(prefix+"-proof" in captures,"Missing automatic comparison")
            proof = files[name(prefix+"-proof","json")]
        if step=="time":
            need(prefix+"-avx2" in captures,"Missing fallback comparison")
        raw = files[name(key,"json")]
        doc = p.validate(raw,pins,proof)
        need(doc["phase"]==step and doc["config"]["model"]==model,"Wrong model or phase")
        need(p.console(doc)==files[name(key,"log")],"Different console output")
        data = {name(key,e):digest(files[name(key,e)]) for e in ("json","log")}
        captures[key] = dict(originals=data,summary=doc["summary"])
        if step=="proof":
            captures[key]["eligible"] = p.approved(doc["summary"])
    return captures


def complete(captures):
    for key in MODELS:
        need(key+"-proof" in captures and key+"-avx2" in captures,"Incomplete checks for "+key)
        need(bool(captures[key+"-proof"]["eligible"])==(key+"-time" in captures),"Timing eligibility for "+key)


def summary(captures):
    lines = ["# Qwen JSON list generation", "",
             "[Method](README.md) · [Launch files](launch.sha256) · [All statistics](captures.json)", "",
             "Each score comparison checks delivered IDs, text, stopping conditions and every committed vocabulary "
             "vector against direct decoding on the same CPU path. The plain request runs before and after the "
             "other cases and is counted once below. The clipped list must hit the 27-token limit.", "",
             "Values checks the decoded answer. Strict also checks line breaks on arrays. Accepted / offered counts "
             "draft IDs in the combined arm after clipping. A rejected suffix stays in the raw trace.", ""]
    for key,item in captures.items():
        model,step = CASES[key]
        rows = item["summary"]
        lines.extend([f"## {model} · {step}", "",
                      f"[Report](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)", ""])
        if step!="time":
            eligible = item.get("eligible")
            if eligible is not None:
                lines.extend(["Eligible for the timing total — "+(", ".join(eligible) or "none"),""])
            lines.extend(["| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |",
                          "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"])
            for case,row in rows.items():
                pair = row["arms"]["both"]
                same = "—" if step=="proof" else row["same_as_auto"]
                lines.append(f"| {case} | {row['values']} | {row['strict']} | {row['answer']} | {row['fp32_per_arm']:,} | "
                             f"{pair['accepted']} / {pair['offered']} | {max(pair['widths'],default=0)} | {same} |")
            lines.append("")
            continue
        lines.extend(["A is the existing schema setting. Each B is compared with A in all four rounds. "
                      "Ratios are medians of A time divided by B time. Values below one favor A. "
                      "Only eligible tasks enter the total.", "",
                      "| Task | Eligible | B | A ms | B ms | Paired | B wins | A first | B first | Total time ratio |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for case in (*p.TIMED,"total"):
            result = rows[case]
            arms = result["arms"]
            for arm in ("seed","wide","both"):
                m = arms[arm]
                lines.append(f"| {case} | {result['eligible']} | {arm} | {arms['schema']['median_s']*1000:.2f} | "
                             f"{m['median_s']*1000:.2f} | {m['median']:.3f}× | {m['wins']}/{len(m['ratios'])} | "
                             f"{m['schema_first']:.3f}× | {m['other_first']:.3f}× | {m['combined']:.3f}× |")
        lines.extend(["","| Task | Setting | Median first visible ms | Median longest gap ms | Worst gap ms |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for case in p.TIMED:
            for arm,m in rows[case]["arms"].items():
                lines.append(f"| {case} | {arm} | {m['visible_s']*1000:.2f} | {m['median_max_gap_ms']:.2f} | {m['worst_gap_ms']:.2f} |")
        lines.append("")
    return ("\n".join(lines).rstrip()+"\n").encode()


def generate(folder,packed,pins):
    check_manifest(pins)
    captures = replay({k:gzip.decompress(v) for k,v in packed.items()},pins)
    index = dict(launch_sha256=digest(pins),captures=captures)
    out = {"captures.json":(json.dumps(index,indent=2,sort_keys=True,allow_nan=False)+"\n").encode(),
           "summary.md":summary(captures)}
    all_files = {k:(folder/k).read_bytes() for k in FIXED} | out | {PINS:pins}
    all_files.update({"raw/"+k+".gz":v for k,v in packed.items()})
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(all_files.items())).encode()
    return out,captures


def check(folder):
    paths = list((folder/"raw").iterdir())
    need(all(f.is_file() and f.suffix==".gz" for f in paths),"Unknown raw file")
    packed = {f.stem:f.read_bytes() for f in paths}
    pins = (folder/PINS).read_bytes()
    out,captures = generate(folder,packed,pins)
    need(out=={k:(folder/k).read_bytes() for k in OUTPUT},"Changed archive")
    return packed,pins,captures


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--require",choices=CASES)
    cli.add_argument("--complete",action="store_true")
    cli.add_argument("--preflight",action="store_true")
    args = cli.parse_args(argv)
    if args.preflight:
        need(args.pins and not (args.add or args.compare or args.require or args.complete),"Supply --pins alone")
        check_manifest(args.pins.read_bytes())
        print("PASS driver, Qwen source files and variant server")
        return
    fresh = not (folder/"SHA256SUMS").exists()
    if fresh:
        need(args.add and args.pins and not any((folder/k).exists() for k in (*OUTPUT,"raw",PINS)),"Fresh archive required")
        old,pins = {},args.pins.read_bytes()
    else:
        old,pins,captures = check(folder)
        need(not args.pins or args.pins.read_bytes()==pins,"Launch manifest mismatch")
    packed = old.copy()
    for path in args.add:
        for k,body in original(path).items():
            if k in packed:
                need(gzip.decompress(packed[k])==body,"Conflicting original "+k)
            else:
                packed[k] = gzip.compress(body,mtime=0)
    if packed!=old:
        outputs,captures = generate(folder,packed,pins)
    need(not args.require or args.require in captures,"Required case missing")
    if args.complete:
        complete(captures)
    if args.compare:
        for k in captures:
            for filename,body in original(args.compare/name(k,"json")).items():
                need(gzip.decompress(packed[filename])==body,"Changed original "+filename)
    if packed!=old:
        if fresh:
            (folder/"raw").mkdir()
            with (folder/PINS).open("xb") as f:
                f.write(pins)
        for k in sorted(packed.keys()-old.keys()):
            with (folder/"raw"/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,body in outputs.items():
            (folder/k).write_bytes(body)
        need(check(folder)==(packed,pins,captures),"Archive readback failed")
    print("PASS schema reports, proof references and transcripts",list(captures))


if __name__=="__main__":
    main()
