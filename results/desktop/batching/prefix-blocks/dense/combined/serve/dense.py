"""Compare full prompt recomputation and dense Qwen block reuse with the bundled launcher."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import json
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/batching/prefix-blocks/audit.py").is_file())
BASE = ROOT/"results/desktop/batching/prefix-blocks/long/requests"
MODELS = ("qwen2.5-1.5b", "qwen3-4b")
CTX = 2048
STEPS = 4
REQUIRED = {"scripts/local.py", "scripts/batch_prompts.py", "src/desktop/slots.hpp",
            "src/desktop/slot_context.inc", "src/desktop/prefix_blocks.cmake"}
DRIVER = "fd88cca6b68e53c7633083b5540e1d33abf004e67b11fe47d707606b09bf6a37"
PROTOCOL = "fe089a684821d72cf097d554603d576d2d99b037f07914cc5762ecd81419708a"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def pins(raw, repo=None):
    files = {}
    for line in raw.decode().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)", line)
        need(m and m[2] not in files and ".." not in m[2].split("/"), "Invalid source manifest")
        if repo:
            need(digest((repo/m[2]).read_bytes()) == m[1], "Source changed "+m[2])
        files[m[2]] = m[1]
    need(REQUIRED <= files.keys(), "Missing dense source pins")
    return files


def script_hashes(p, manifest):
    # The dense launcher replaces two scripts from the previous source export.
    table = json.loads((ROOT/"results/desktop/kv-wide/long/build.json").read_bytes())["sources"]
    table.update(pins(manifest))
    return {k:table["scripts/"+k+".py"] for k in p.SCRIPTS}


def shapes(rows, ctx, arm, scores):
    need(ctx == CTX and len(rows) == 3, "Dense queue shape")
    prompts = [r["ids"] for r in rows]
    need(len({tuple(ids) for ids in prompts}) == 3, "Duplicate prompt")
    shared = next((i for i, col in enumerate(zip(*prompts)) if len(set(col)) > 1), min(map(len,prompts)))
    need(550 <= shared < min(map(len,prompts)) and max(map(len,prompts)) <= 850, "Directory length")
    # The shared protocol checks exact per-request credits and forbids credit for answers.
    if arm == "reuse":
        need(rows[0]["cache_n"] == 0 and all(r["cache_n"] >= 512 for r in rows[1:]), "Missing blocks")


def pinned(name, checksum, edits=()):
    path = BASE/name
    data = path.read_bytes()
    need(digest(data) == checksum, "Changed helper "+name)
    body = data.decode()
    for before, after in edits:
        need(body.count(before) == 1, "Changed hook "+before)
        body = body.replace(before, after)
    module = ModuleType("dense_"+path.stem)
    module.__file__ = str(path)
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module


def adapter(manifest):
    p = pinned("protocol.py", PROTOCOL)
    p.CONTEXTS = {name:(CTX,) for name in MODELS}
    p.STEPS, p.BRANCHES, p.EDGE_NAMES = STEPS, ("East","West"), ()
    p.QUESTIONS = (("Amina",0,"city"), ("Willem",1,"desk"), ("Clara",1,"team"))
    p.shapes = shapes
    expected = script_hashes(p, manifest)
    original_meta, original_contract, original_launch = p.metadata, p.contract, p.launch

    def metadata(alias, ctx, avx2, binary, operator):
        p.exact(operator, expected, "Wrong launcher scripts")
        m = original_meta(alias,ctx,avx2,binary,operator)
        return m | dict(adapter=p.file_sha(Path(__file__)), source_manifest=digest(manifest),
                        documents_sha256=p.audit.digest(p.documents(ctx)))

    def contract(m, arm, scores):
        spec = original_contract(m,arm,scores)
        if arm != "fresh":
            spec["controls"]["LLMCPU_PREFIX_DENSE"] = m["model"]
            spec["slot"]["llmcpu_prefix_dense"] = m["model"]
        return spec

    def launch(m, arm, data, scores, reference=None):
        run = data.copy()
        status = run.pop("exit_status",None)
        need(type(status) is int and status in (0,-15), "Server exit status")
        return original_launch(m,arm,run,scores,reference)

    p.metadata, p.contract, p.launch = metadata, contract, launch
    # Reuse the actual argument parser, queue and fixed-budget HTTP transport.
    # Only the fresh arm removes both block switches. All other CPU settings match.
    edits = (
        ('del child["LLMCPU_PREFIX_BLOCKS"]',
         'del child["LLMCPU_PREFIX_BLOCKS"]\n            need(child.pop("LLMCPU_PREFIX_DENSE")==args.alias,"Fresh selector")'),
        ('independent_alias=None,independent_prefix=args.alias)',
         'independent_alias=None,independent_prefix=args.alias,independent_partial=False)'),
        ('"llmcpu_prefix_oss","llmcpu_prefix_dense")',
         '"llmcpu_prefix_oss","llmcpu_prefix_dense","llmcpu_prefix_partial")'),
        ('local.PREFIX_CONTEXTS[args.alias]==(2048,*p.CONTEXTS[args.alias])',
         'local.PREFIX_CONTEXTS[args.alias]==p.CONTEXTS[args.alias]'),
        ('if args.scores:\n                challenges(ctx,client,rows,send)\n            else:',
         'if not args.scores:'),
        ('    current=None\n', '    current=None\n    processes=[]\n'),
        ('return popen(cmd,*a,**kw)',
         'child=popen(cmd,*a,**kw)\n        processes.append(child)\n        return child'),
        ('    lines=current.evidence', '    proc,=processes\n    data["exit_status"]=proc.returncode\n    lines=current.evidence'),
    )
    with patch.dict(sys.modules, {"protocol":p}):
        driver = pinned("run.py", DRIVER, edits)
    return p, driver


def transcript(p, doc):
    lines = []
    for i, group in enumerate(doc["rounds"],1):
        for arm, run in group.items():
            hits = [r["cache_n"] for r in run["rows"]]
            sizes = [len(r["ids"]) for r in run["rows"]]
            clock = "" if doc["scores"] else f" queue {run['queue_s']:.6f}s"
            lines.append(f"{i} {arm} prompts {sizes} cache {hits}{clock}")
    lines.append("PASS "+json.dumps(p.summarize(doc),separators=(",",":")))
    return ("\n".join(lines)+"\n").encode()


def audit(p, raw, alias, avx2, server, manifest, proof=None):
    doc = p.audit.decode(raw)
    need(doc["scores"] is (proof is None) and doc["meta"]["model"] == alias and
         doc["meta"]["avx2"] is avx2 and not (avx2 and proof is not None), "Experiment identity")
    p.verify(doc, server, script_hashes(p,manifest), proof)
    return doc


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit"))
    cli.add_argument("alias",choices=MODELS)
    cli.add_argument("--repo",type=Path)
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--server-sha",required=True,dest="binary_sha")
    cli.add_argument("--pins",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--proof",type=Path)
    group.add_argument("--avx2",action="store_true")
    args = cli.parse_args()
    need(re.fullmatch("[a-f0-9]{64}",args.binary_sha), "Invalid server digest")
    manifest = args.pins.read_bytes()
    p, driver = adapter(manifest)
    proof = args.proof.read_bytes() if args.proof else None
    if args.action != "audit":
        need(args.repo and args.binary and (args.action=="time") == bool(args.proof), "Expected binary, repo and timing proof")
        args.ctx, args.scores = CTX, args.action == "check"
        pins(manifest,args.repo)
        p.exact(p.sources(args.repo),script_hashes(p,manifest),"Unexpected source export")
        driver.run(args)
        pins(manifest,args.repo)
        need(args.pins.read_bytes()==manifest, "Manifest changed")
    doc = audit(p,args.out.read_bytes(),args.alias,args.avx2,args.binary_sha,manifest,proof)
    if args.action == "audit":
        sys.stdout.buffer.write(transcript(p,doc))


if __name__=="__main__":
    main()
