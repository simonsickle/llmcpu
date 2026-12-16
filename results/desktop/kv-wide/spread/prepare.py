"""Generate a worker allowlist patch and one immutable server driver per CPU placement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/serve.py").is_file())
STUDY = ROOT/"results/desktop/kv-wide/server"
NATIVE = "src/desktop/kv512.inc"
TEST = "tests/paired_attention.inc"
PARENT = {
    NATIVE: "1654fd0bea9a9455230b3dc0b97078da7f24940db28ae4004bc7563c45f1651e",
    TEST: "b25818380d55840e851673c34d5ba1b5c0859840274d621fb87ad402df580214",
    "src/desktop/attention.inc": "4aaeb4763db7149442aba0258609552a8a627f103e42a741369d85f8c95f39ac",
    "src/desktop/grouped_attention.inc": "592d0420127704888420e45fbe06cc71fbc0d2de8e109039dcc0dddf9f8cd82e",
    "src/desktop/CMakeLists.txt": "1ad4363e634258774d6735380e9116a8a40a66987a0a412b4eea4d26e5b9732f",
    "tests/kquants.cpp": "b02363e49d933eeb474fa4ac3d6229e89a6f0934158cefcda8f4e53cad8a24f4",
}
ORIGINAL = {
    "serve.py": "43867299aaa152c176218a0c908069cf060d5fae8473f9c561f0ccb6836409ce",
    "protocol.py": "5d8080d23411e6fa4ae16aaf516f659a76933ade8f796ce37f8955db3e237e1f",
    "test_serve.py": "d0e387f2ced70b2c3592e1e529d5ae8e535cbe8fde85aac6ae2edcf8255f8a8a",
}
PATCH = "e1c4cda93317b681ea16381602391a511b2b3d4397df43c9a5fb1dd796df58ba"
PLACEMENTS = {1:[0], 2:[0,2], 3:[0,2,4], 4:[0,2,3,4]}


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin):
    data = path.read_bytes()
    need(digest(data) == pin, "Original source differs "+str(path))
    return data


def edit(text, old, new):
    need(text.count(old) == 1, "Wrong original fragment "+old[:76])
    return text.replace(old, new)


def selected(enabled):
    need(all(type(n) is int and n in PLACEMENTS for n in enabled)
         and 3 in enabled and sorted(set(enabled)) == list(enabled), "List distinct ascending counts including 3")
    patch = read(HERE/"candidate.patch", PATCH).decode()
    gate = "params->nth<1 || params->nth>4"
    allowed = "workers==1 || workers==2 || workers==3 || workers==4"
    if list(enabled) != list(PLACEMENTS):
        chosen = " && ".join("params->nth!="+str(n) for n in enabled)
        if len(enabled)>1:
            chosen = "("+chosen+")"
        patch = edit(patch, gate, chosen)
        patch = edit(patch, allowed, " || ".join("workers=="+str(n) for n in enabled))
    return patch.encode()


def native(base, patch):
    # The pilot has two single-hunk edits. Recover the expected source hashes
    # independently of the Git index or checkout used to build the executable.
    files = {name:read(base/name, pin) for name, pin in PARENT.items()}
    entries = patch.decode().split("diff --git ")
    need(entries[0] == "" and len(entries) == 3, "Patch coverage")
    for entry, name in zip(entries[1:], (NATIVE, TEST), strict=True):
        lines = entry.splitlines(keepends=True)
        need(lines[:3] == [f"a/{name} b/{name}\n", f"--- a/{name}\n", f"+++ b/{name}\n"], "Patch path")
        h = re.fullmatch(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n", lines[3])
        need(h and h[1] == h[3] and all(x[0] in " +-" for x in lines[4:]), "Hunk layout")
        old, new = ([x[1:] for x in lines[4:] if x[0] in (" ", sign)] for sign in "-+")
        need((len(old),len(new)) == (int(h[2]),int(h[4])), "Hunk sizes")
        data = files[name].decode().splitlines(keepends=True)
        start = int(h[1])-1
        need(data[start:start+len(old)] == old, "Unexpected original bytes")
        data[start:start+len(old)] = new
        files[name] = "".join(data).encode()
    return {name:digest(data) for name,data in files.items()}


def drivers(workers, enabled, pins):
    cpus = PLACEMENTS[workers]
    mask = hex(sum(1<<cpu for cpu in cpus))
    cpulist = ",".join(map(str,cpus))
    scripts = {name:read(STUDY/name, pin).decode() for name,pin in ORIGINAL.items()}
    p = scripts["protocol.py"]
    p = edit(p, '''SOURCES=(*PINS,"src/desktop/CMakeLists.txt","src/desktop/grouped_attention.inc",
         "src/desktop/kv512.inc","src/desktop/attention.inc")
CPUS=[0,2,4]''', f'''PINS.update({json.dumps(pins,indent=4)})
SOURCES=tuple(PINS)
CPUS={cpus}
SUPPORTED={list(enabled)}
ACTIVE=len(CPUS) in SUPPORTED''')
    p = edit(p, 'cpus=CPUS,mask="0x15",threads=3,',
             f'cpus=CPUS,mask="{mask}",threads={workers},supported=SUPPORTED,')
    p = edit(p, '    return dict(model=MODEL,',
             '    need(kind!="time" or (ACTIVE and not avx2),"No AVX-512 trial for a fallback")\n    return dict(model=MODEL,')
    p = edit(p, '-t 3 -tb 3 --cpu-mask 0x15 --cpu-mask-batch 0x15',
             f'-t {workers} -tb {workers} --cpu-mask {mask} --cpu-mask-batch {mask}')
    p = edit(p, '    active=cfg["kind"]!="smoke"', '    active=ACTIVE and cfg["kind"]!="smoke"')
    p = edit(p, '''        need({"0","2","4"}<=set(masks) and set(masks)<={"0","2","4","0,2,4"} and''',
             '''        dedicated=set(map(str,CPUS))
        need(dedicated<=set(masks)<=dedicated|{",".join(map(str,CPUS))} and''')
    s = edit(scripts["serve.py"], '    args.threads=3', '    args.threads=cfg["threads"]')
    s = edit(s, '"Use taskset -c 0,2,4"', f'"Use taskset -c {cpulist}"')
    t = edit(scripts["test_serve.py"], 'masks={"0":1,"2":1,"4":1}', 'masks={str(i):1 for i in p.CPUS}')
    t = edit(t, 'if arm=="wide" and not avx2', 'if p.ACTIVE and arm=="wide" and not avx2')
    t = edit(t, 'threads=3,mask="0x15"', f'threads={workers},mask="{mask}"')
    t = edit(t, '        doc=p.verify(fixture("time",proof=proof),proof)',
             '''        if not p.ACTIVE:
            with self.assertRaises(ValueError):
                fixture("time",proof=proof)
            return
        doc=p.verify(fixture("time",proof=proof),proof)''')
    t = edit(t, 'lambda d:d["launches"]["wide"]["events"].remove(p.MARK),',
             '''lambda d:d["launches"]["wide"]["events"].remove(p.MARK) if p.ACTIVE else
                     d["launches"]["wide"]["events"].append(p.MARK),''')
    t = edit(t, '        events.remove(p.MARK)', '        if p.ACTIVE: events.remove(p.MARK)')
    t = edit(t, '    def test_adapter(self):', '''    def test_placement_and_threshold(self):
        self.assertEqual(len(p.CPUS),p.config("check","mapped",False)["threads"])
        for weights in ("mapped","repack"):
            for action in ("smoke","check"):
                for avx2 in (False,True):
                    doc=p.verify(fixture(action,avx2,weights=weights))
                    self.assertEqual(doc["launches"]["wide"]["events"].count(p.MARK),
                                     int(p.ACTIVE and not avx2 and action=="check"))
        for move in (
            lambda d:d["settings"].update(threads=5),
            lambda d:d["settings"].update(mask="0x1f"),
            lambda d:d["settings"].update(supported=[3,5]),
            lambda d:d["launches"]["plain"]["masks"].update({"1":1}),
            lambda d:d["launches"]["wide"]["flags"].append("--threads"),
            lambda d:d["rows"][0]["case"].update(length=2034),
        ):
            doc=fixture()
            move(doc)
            with self.assertRaises(ValueError): p.verify(doc)
        doc=fixture("smoke")
        doc["launches"]["wide"]["events"].append(p.MARK)
        with self.assertRaises(ValueError): p.verify(doc)
        if p.ACTIVE:
            doc=fixture()
            events=doc["launches"]["wide"]["events"]
            events.remove(p.MARK)
            before=next(j for j,line in enumerate(events) if line.startswith("llmcpu slots scores 0 2047 "))
            events.insert(before,p.MARK)
            with self.assertRaises(ValueError): p.verify(doc)
            with self.assertRaises(ValueError): p.config("time","mapped",True)

    def test_adapter(self):''')
    return {"serve.py":s.encode(), "protocol.py":p.encode(), "test_serve.py":t.encode()}


def generate(base, enabled):
    patch = selected(enabled)
    pins = native(base,patch)
    files = {"candidate.patch":patch}
    for workers in PLACEMENTS:
        for name,data in drivers(workers,enabled,pins).items():
            files[f"{workers}/{name}"] = data
    meta = dict(enabled=list(enabled), placements=PLACEMENTS, originals=ORIGINAL,
                before=PARENT, after=pins, pilot_sha256=PATCH, generator=digest(Path(__file__).read_bytes()),
                chunks=180, expected_enabled=5*sum(enabled),
                files={name:digest(data) for name,data in sorted(files.items())})
    files["manifest.json"] = (json.dumps(meta,indent=2)+"\n").encode()
    return files, meta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,default=ROOT,help="Frozen three-worker source export")
    cli.add_argument("--out",type=Path,required=True,help="New driver directory below the llmcpu checkout")
    cli.add_argument("--enable",type=int,nargs="+",required=True,help="Ascending list of worker counts including 3")
    cli.add_argument("--check",action="store_true",help="Verify existing outputs without writing")
    cli.add_argument("--candidate",type=Path,help="Verify an already patched source export")
    args = cli.parse_args()
    files, meta = generate(args.base,args.enable)
    if args.candidate:
        for name,pin in meta["after"].items():
            read(args.candidate/name,pin)
    if not args.check:
        args.out.mkdir(parents=True)
        for name, raw in files.items():
            path = args.out/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    for name, raw in files.items():
        need((args.out/name).read_bytes() == raw, "Changed output "+name)
    print("Workers",meta["enabled"],"chunks",meta["chunks"],"enabled",meta["expected_enabled"])
    print("Patch SHA-256",digest(files["candidate.patch"]))


if __name__ == "__main__":
    main()
