"""Validate Qwen3 prefill proofs and append exact console and HTTP captures."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PINS = "after.sha256"
TABLE = "summary.md"
INDEX = "captures.json"
HASHES = "SHA256SUMS"


def need(ok,label):
    if not ok:
        raise ValueError(label)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def compare(first,second):
    """The pack experiment must reproduce the complete earlier score run."""
    for field in ("settings","bank","summary"):
        need(canonical(first[field])==canonical(second[field]),"Changed tile baseline "+field)
    for a,b in zip(first["rows"],second["rows"],strict=True):
        for key in ("case","input_sha256","tokens","text","finish","truncated"):
            need(a[key]==b[key],"Different baseline trajectory "+key)


class Archive:
    def __init__(self,folder,run,stem,baseline=None):
        self.folder = folder
        self.run = run
        self.base = baseline
        self.labels = {"check":stem+"-mapped-check","avx2":stem+"-mapped-avx2-check","time":stem+"-mapped-time"}
        name = "pack" if baseline else "prefill"
        self.fixed = (name+".py","test_"+name+".py","collect.py","test_collect.py","README.md")

    def names(self,key):
        return tuple("raw/"+self.labels[key]+"."+ext+".gz" for ext in ("json","log"))

    def native(self):
        parent = self.folder.parent
        data = (parent/"build.json").read_bytes()
        binary = json.loads(data)["binary"]
        need(re.fullmatch("[0-9a-f]{64}",binary),"Invalid server SHA-256")
        pins = (parent/PINS).read_bytes()
        self.run.read_pins(parent/PINS)
        return dict(binary=binary,build_sha256=digest(data),pins_sha256=digest(pins)),pins

    def summary(self,docs):
        run = self.run
        title = "AVX-512 key transpose" if self.base else "AVX-512 prompt attention"
        paths = ("Both paths run the wide matrix products. B also transposes each key panel with AVX-512."
                 if self.base else "A uses the original attention path. B requests AVX-512 matrix products.")
        out = [f"# {title} on Qwen3 0.6B","",
               "[Method](README.md) · [Native build](../build.json) · [Capture identities](captures.json)","",
               paths+" Each request recomputes its entire prompt. The executable, mapped Q8_0 weights and three Linux "
               "workers are the same for both paths. The AVX2 control disables both wide paths.","",
               "| Check | Requests per path | Prompt IDs per path | FP32 values per path | Tile markers A / B |"+
               (" Pack markers A / B |" if self.base else ""),
               "| --- | ---: | ---: | ---: | ---: |"+(" ---: |" if self.base else "")]
        for key,label in (("check","Automatic"),("avx2","AVX2 control")):
            if key not in docs:
                continue
            doc = docs[key]
            paths = [doc["launches"][arm] for arm in run.ARMS]
            counts = doc["summary"]
            markers = [run.MARK,run.PACK] if self.base else [run.MARK]
            columns = [" / ".join(str(path["events"].count(marker)) for path in paths) for marker in markers]
            out.append(f'| [{label}]({self.names(key)[0]}) | {counts["requests_per_arm"]} | '
                       f'{paths[0]["counts"]["prompt_tokens_total"]:,} | {counts["compared_fp32"]:,} | '+
                       " | ".join(columns)+" |")
        out.extend(["","Each marker records first use in a process. All sampled positions matched on pre-sampling "
                    "FP32 score hashes. Each pair also agreed on response text, token IDs and the stop reason. "+
                    ("Each check matched the [earlier tile comparison](../../serve/summary.md) at all three lengths."
                     if self.base else "The 2,048-token prompt also matched four score vectors and winning IDs from "
                     "the [earlier CPU server](../../../kv-wide/server/summary.md)."),""])
        if "time" not in docs:
            return "\n".join(out).encode()
        out.extend([f"[Timing data]({self.names('time')[0]}) · [Console log]({self.names('time')[1]})","",
                    "Prompt times are medians reported by the server. Rates use the prompt length divided by each "
                    "median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. "
                    "The order columns split the six pairs by which server ran first. Combined divides total A time "
                    "by total B time.","",
                    "| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        details = []
        for n in run.LENGTHS:
            measurements = docs["time"]["summary"][str(n)]
            prompt = measurements["prompt"]
            a,b = prompt["plain_ms"],prompt["wide_ms"]
            out.append(f'| {n:,} | {a:.2f} | {b:.2f} | {1000*n/a:.2f} | {1000*n/b:.2f} | '
                       f'{prompt["median"]:.4f}× | {prompt["wins"]}/{len(run.FIRST)} | '
                       f'{prompt["plain_first"]:.4f}× | {prompt["wide_first"]:.4f}× | {prompt["combined"]:.4f}× |')
            first,total = measurements["first"],measurements["overall"]
            details.append(f'| {n:,} | {first["plain_ms"]:.2f} | {first["wide_ms"]:.2f} | {first["median"]:.4f}× | '
                           f'{total["plain_ms"]:.2f} | {total["wide_ms"]:.2f} | {total["median"]:.4f}× |')
        out.extend(["","The client clock starts before the HTTP request. The first interval ends at the first "
                    "streamed ID. The full interval includes the remaining three IDs and the end of the response.","",
                    "| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",*details,""])
        return "\n".join(out).encode()

    def generate(self,info,pins,entries):
        need("check" in entries and set(entries)<=set(self.labels),"Supply the automatic check first")
        sources = {name:(self.folder/name).read_bytes() for name in self.fixed}
        sources[PINS] = pins
        if self.base:
            earlier,controls = self.base.previous(*self.base.native())
        docs,records = {},{}
        proof = None
        with self.run.driver(self.run.read_pins(self.folder.parent/PINS)) as (p,_,_,anchors):
            for key in self.labels:
                if key not in entries:
                    continue
                raw,console = map(gzip.decompress,entries[key])
                doc = p.read(raw)
                timing = key=="time"
                self.run.verify(p,doc,info["binary"],"time" if timing else "check",anchors,
                                proof if timing else None,key=="avx2")
                with redirect_stdout(StringIO()) as out:
                    self.run.show(p,doc,raw)
                need(console==out.getvalue().encode(),"Changed console "+key)
                if key=="check":
                    proof = raw
                files = {name:dict(sha256=digest(data),bytes=len(data))
                         for name,data in zip(self.names(key),(raw,console),strict=True)}
                records[key] = dict(files=files,proof_sha256=doc["proof_sha256"])
                if self.base and not timing:
                    need(key in controls,"Missing earlier tile proof "+key)
                    compare(controls[key],doc)
                    records[key]["tile_sha256"] = digest(gzip.decompress(earlier[key][0]))
                sources.update(zip(self.names(key),entries[key],strict=True))
                docs[key] = doc
        generated = {INDEX:canonical(dict(native=info,captures=records)),TABLE:self.summary(docs)}
        contents = sources | generated
        generated[HASHES] = "".join(f"{digest(body)}  {name}\n" for name,body in sorted(contents.items())).encode()
        return generated,docs

    def previous(self,info,pins):
        need((self.folder/PINS).read_bytes()==pins,"Changed native manifest")
        files = {p.relative_to(self.folder).as_posix() for p in (self.folder/"raw").iterdir()}
        entries = {}
        for key in self.labels:
            names = self.names(key)
            if set(names)<=files:
                entries[key] = tuple((self.folder/name).read_bytes() for name in names)
        need(files=={name for key in entries for name in self.names(key)},"Unknown or incomplete capture")
        expected,docs = self.generate(info,pins,entries)
        for name,data in expected.items():
            need((self.folder/name).read_bytes()==data,"Changed archive "+name)
        return entries,docs

    def ingest(self,entries,path):
        keys = [key for key,stem in self.labels.items() if path.name==stem+".json"]
        need(len(keys)==1,"Unknown capture "+path.name)
        key = keys[0]
        need(not path.with_suffix(".rejected.json").exists(),"Unresolved rejection "+key)
        data = (path.read_bytes(),path.with_suffix(".log").read_bytes())
        if key in entries:
            need(tuple(map(gzip.decompress,entries[key]))==data,"Cannot replace "+key)
        else:
            entries[key] = tuple(gzip.compress(raw,mtime=0) for raw in data)

    def main(self,argv=None):
        cli = ArgumentParser(description=__doc__)
        cli.add_argument("--initialize",action="store_true")
        cli.add_argument("--add",nargs="+",type=Path)
        cli.add_argument("--server-sha")
        cli.add_argument("--pins",type=Path)
        cli.add_argument("--compare",type=Path)
        cli.add_argument("--complete",action="store_true",help="Require timing and its automatic proof")
        cli.add_argument("--require",choices=tuple(self.labels),action="append",default=[])
        args = cli.parse_args(argv)
        info,pins = self.native()
        if args.server_sha:
            need(args.server_sha==info["binary"],"Unexpected executable")
        if args.pins:
            need(args.pins.read_bytes()==pins,"Changed source pins")
        if args.initialize:
            need(args.add and all(not (self.folder/k).exists() and not (self.folder/k).is_symlink()
                                  for k in ("raw",PINS,INDEX,TABLE,HASHES)),"Require empty archive and --add")
            old = {}
        else:
            old,_ = self.previous(info,pins)
        entries = old.copy()
        for path in args.add or []:
            self.ingest(entries,path)
        wanted = {"check",*args.require}
        if args.complete:
            wanted.add("time")
        need(wanted<=entries.keys(),"Missing "+str(sorted(wanted-entries.keys())))
        if args.compare:
            for key in entries:
                self.ingest(entries,args.compare/(self.labels[key]+".json"))
        if entries!=old:
            generated,_ = self.generate(info,pins,entries)
            if args.initialize:
                (self.folder/"raw").mkdir()
                with (self.folder/PINS).open("xb") as out:
                    out.write(pins)
            for key in entries.keys()-old.keys():
                for name,data in zip(self.names(key),entries[key],strict=True):
                    with (self.folder/name).open("xb") as out:
                        out.write(data)
            for name,data in generated.items():
                (self.folder/name).write_bytes(data)
        verified,docs = self.previous(info,pins)
        need(verified==entries,"Archive comparison")
        print("PASS",sorted(docs),info["binary"])


if __name__=="__main__":
    import prefill
    Archive(HERE,prefill,"fa97").main()
