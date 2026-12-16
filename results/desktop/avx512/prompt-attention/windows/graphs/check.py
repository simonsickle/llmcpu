"""Verify two original server links, three operator builds and 189 CPU graph pairs."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"probe"), str(BASE/"mask")]
import guard
import integration as driver
from integration import CPU, GGML, OBJECT, SERVER, need, sha

MODES = {"normal":"linux", "external":"linux", "restricted":"desktop-avx2"}
SEALS = ("graphs.md","check.py","native.json.gz","build.json")
ARTIFACTS = ("report.json", *(variant+"/"+k for variant in MODES for k in ("link.json","guard/proof.json")))


def emit(data):
    return (json.dumps(data,sort_keys=True,indent=2)+"\n").encode()


def digest(body):
    return sha256(body).hexdigest()


def sums():
    return "".join(sha(HERE/key)+"  "+key+"\n" for key in sorted(SEALS)).encode()


def collect(work, log):
    # Preserve all original JSON and compiler output, including whitespace.
    return {k:(work/k).read_bytes().decode() for k in ARTIFACTS} | {"integration.log":log.read_bytes().decode()}


def source_checks(report, physical):
    parent = json.loads((HERE.parent/"build.json").read_bytes())
    old = json.loads((BASE.parent/"windows-paired/build.json").read_bytes())
    kv, fa = report["objects"]["kv512"],report["objects"]["fa512"]
    need(kv == old["objects"]["standalone"],"Windows decode object")
    need(set(fa) == set(kv) and all(parent["direct"][k] == v for k,v in fa.items()),"Windows prompt object")
    names = sorted([*kv["offsets"],*fa["offsets"]])
    need(len(set(names)) == 8 and (fa["bytes"],kv["bytes"]) == (5039,1945),"Windows entry points")
    pins = report["sources"]
    for k in driver.SOURCES:
        key = "src/desktop/"+k
        values = [h for path,h in pins.items() if path.endswith("/"+key)]
        need(values == [parent["sources"][key]], "Source "+k)
    for path in (HERE.parent/"probe/integration.py", HERE.parent/"probe/objects.py",
                 BASE/"mask/guard.py", BASE/"mask/probe.cpp"):
        need([h for k,h in pins.items() if Path(k).name == path.name] == [sha(path)], path.name)
    for obj in (kv, fa):
        need(all(h in pins.values() for h in (obj["elf_sha256"],obj["coff_sha256"])), "Object files")
    if physical:
        need(all(sha(Path(p)) == h for p,h in pins.items()),"Original source or object bytes")
    return names


def verify_server(server, old, dest, inputs, symbols, candidate, log, physical):
    cmd = ["/usr/bin/c++","-O3","-DNDEBUG","-o",str(dest/SERVER)]
    if symbols:
        cmd.append("-Wl,-z,noexecstack")
    for key in inputs:
        folder = dest if candidate and key == CPU else old
        cmd.append(key if key.startswith("-") else str(folder/key))
    need(server["command"] == cmd and shlex.join(cmd) in log, "Different link command")
    need(server["windows"] == symbols and server["stack"] == "RW", "Symbol or stack check")
    if physical:
        need(sha(dest/SERVER) == server["sha256"], "Physical server")


def compare_graph(graph, build, previous, previous_data, mode, physical):
    wide = mode != "restricted"
    need(graph["wide"] is wide and graph["pack"] is True, "Mode")
    guard.audit(graph, physical)
    for arm,inputs in (("candidate",build["libraries"]), ("previous",previous)):
        logged = graph["links"][arm]["files"]
        for lib in GGML:
            need([h for k,h in logged.items() if k.endswith("/"+lib)] == [inputs[lib]],"Graph libraries")
    cases = graph["cases"]
    for a,b in zip(cases,previous_data["cases"],strict=True):
        need(a["test"] == b["test"] and all(a["candidate"][k] == b["candidate"][k] for k in ("inputs","outputs")),
             "Mismatch with earlier row comparison")
    def hits(mark):
        return sum(row["candidate"]["trace"].count(mark) for row in cases)
    result = dict(pairs=len(cases),outputs=sum(row["test"]["values"] for row in cases),
                  products=hits(guard.GEMM),transpose=hits(guard.PACK),mask=hits(guard.MASK))
    need((result["pairs"],result["outputs"]) == (63,10971136), "Graph coverage")
    need((result["products"],result["transpose"],result["mask"]) == ((25,21,9) if wide else (0,0,0)),
         "Dispatch counts")
    return result


def inspect(raw, work=None):
    need(set(raw) == {*ARTIFACTS,"integration.log"}, "Original record inventory")
    report = json.loads(raw["report.json"])
    log = raw["integration.log"].splitlines()
    names = source_checks(report, work is not None)
    earlier = json.loads(gzip.decompress((BASE/"mask/rows/native.json.gz").read_bytes()))
    expected, controls, results, servers = [], {}, {}, {}
    for mode,flavour in (("normal","linux"),("restricted","desktop-avx2")):
        control = report["controls"][flavour]
        prior = earlier["links"][mode]
        pins = control["inputs"]
        need(pins == prior["control"] and control["link"] == prior["link"], "Changed library or link inputs")
        path = control["server"]["command"]
        destination = Path(path[4]).parents[2]
        old = Path(path[5].removesuffix(control["link"][0]))
        need((not work or destination == work) and old.name == flavour, "Build paths")
        verify_server(control["server"],old,destination/("control-"+flavour),control["link"],[],False,log,work)
        need(control["server"]["sha256"] == pins[SERVER], "Changed original server")
        if work:
            need(all(sha(old/k) == h for k,h in pins.items()), "Original links on disk")
        controls[flavour] = pins[SERVER]
        expected.append("PASS control "+flavour+" "+pins[SERVER])

    for mode,flavour in MODES.items():
        ext = mode == "external"
        prior_mode = "restricted" if mode == "restricted" else "normal"
        control = report["controls"][flavour]
        link = report["builds"][mode]
        need(raw[mode+"/link.json"].encode() == emit(link), "Individual link receipt")
        path = control["server"]["command"]
        dest = Path(path[4]).parents[2]/mode
        old = Path(path[5].removesuffix(control["link"][0]))
        src = Path(link["compile"][-1]).parents[2]
        cmd = shlex.split(earlier["links"][prior_mode]["compile"].replace("ROOT",str(src)))
        # Ninja adds the dependency output flags omitted by compile_commands.json.
        idx = cmd.index("-MD")
        need(cmd[idx:idx+5] == ["-MD","-MT",OBJECT,"-MF",OBJECT+".d"],"Unexpected dependency flags")
        del cmd[idx:idx+5]
        cmd[cmd.index("-o")+1] = str(dest/Path(OBJECT).name)
        if ext:
            cmd[1:1] = driver.DEFINES
        need(link["compile"] == cmd and shlex.join(cmd) in log, "Compiler command")
        need(link["references"] == (names if ext else []) and link["evex"] == (739 if mode=="normal" else 0),
             "Instructions and externals")
        need(set(link["libraries"]) == GGML and
             all(link["libraries"][k] == control["inputs"][k] for k in GGML-{CPU}), "Other libraries")
        verify_server(link["server"], old, dest, control["link"], link["references"], True, log, work)
        if work:
            need(sha(dest/Path(OBJECT).name) == link["operator"] and
                 all(sha(dest/k) == h for k,h in link["libraries"].items()), "Physical libraries")
            if ext:
                for family,obj in report["objects"].items():
                    need(sha(dest/(family+"-windows.o")) == obj["elf_sha256"], "Embedded input object")
                    file, = (Path(k) for k,h in report["sources"].items() if h == obj["elf_sha256"])
                    parser,_,actual = driver.leaf(family,file)
                    need(actual == obj,"Original object identity")
                    parser.caller((dest/SERVER).read_bytes(),*parser.elf(file.read_bytes()))
        text = raw[mode+"/guard/proof.json"].encode()
        need(digest(text) == link["graph_sha256"], "Graph digest")
        graph = json.loads(text)
        result = compare_graph(graph, link, control["inputs"], earlier["graphs"][prior_mode], mode, bool(work))
        results[mode] = result | dict(evex=link["evex"], references=link["references"], graph_sha256=digest(text))
        servers[mode] = link["server"]["sha256"]
        expected += [f"PASS {row['test']['name']} {row['test']['values']}" for row in graph["cases"]]
        expected += [f"PASS 63 graph pairs, 10,971,136 FP32 outputs, {result['products']} wide, "
                     f"{result['transpose']} K packs, {result['mask']} masks"]*2
        expected.append(f"PASS {mode} {servers[mode]} {link['evex']} {len(link['references'])}")
    expected.append("PASS two identical control links, three operators, eight Windows functions, 189 graph pairs")
    need(expected == [line for line in log if line.startswith("PASS ")], "Console checks")
    return dict(controls=controls, builds=results, servers=servers, transcript_sha256=digest(emit(raw)))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--log",type=Path)
    args = cli.parse_args()
    if args.record:
        need(args.log and not any((HERE/k).exists() for k in ("native.json.gz","build.json","SHA256SUMS")),
             "Fresh archive and original log required")
        raw = collect(args.record,args.log)
        summary = inspect(raw,args.record.resolve())
        for name,data in [("build.json",emit(summary)),("native.json.gz",gzip.compress(emit(raw),mtime=0))]:
            with (HERE/name).open("xb") as f:
                f.write(data)
        with (HERE/"SHA256SUMS").open("xb") as f:
            f.write(sums())
    need((HERE/"SHA256SUMS").read_bytes() == sums(),"Archive digests")
    raw = json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes()))
    if args.compare:
        log = args.log or driver.ROOT/"local-runs/slot99/integration.log"
        need(collect(args.compare,log) == raw, "Original reports or log changed")
    summary = inspect(raw,args.compare.resolve() if args.compare else None)
    need(emit(summary) == (HERE/"build.json").read_bytes(), "Archived summary")
    print("PASS two control links and 189 graph comparisons",summary["servers"]["external"])


if __name__ == "__main__":
    main()
