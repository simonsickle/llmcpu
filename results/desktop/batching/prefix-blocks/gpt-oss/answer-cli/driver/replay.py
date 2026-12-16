"""Check GPT-OSS answer filtering offline or through the exact CLI. Never echo the stream."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/document-alignment/staff.csv").is_file())
DOC = ROOT / "results/desktop/batching/prefix-blocks/gpt-oss"
SCORE = dict(chat="524e4ec3b73e0268569eb11b2caeb6f6a3f49a47a303c11996a0636f6c5dfce2",
             final="abd871da1c12f2c21e15b1804f34d21472c91e316552dd92c0dab3afc56b4202")
CHANGES = dict(batch_prompts="617f464dda255f98babe41840a6849f3765a72fe312856a132c4da89a3d1b8c6",
               oss_answer="508bf722769ea0a5877e62edfc73680405aa458dd43a32d68a4e2a8ade4eeab3")
MARKERS = (200002, 200012, 200006, 200005, 200008, 200007, 200003, 199999)
EXPECTED = ((17, "2"), (20, "5"), (22, "7"))
NAMES = ("sum1", "sum2", "difference")
SERVER = "llama-server"
MODEL = "gpt-oss-20b-MXFP4.gguf"
MODEL_SHA = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"


class Invalid(Exception):
    pass


def need(ok, label):
    if not ok:
        raise Invalid(label)


def read(p, h):
    raw = p.read_bytes()
    need(sha256(raw).hexdigest() == h, "input digest " + p.name)
    return raw


def payload():
    sys.path.insert(0, str(DOC/"commands"))
    import validate
    return validate.payload("chat", ROOT/validate.a.FIXTURE)


def offline():
    import batch_prompts as bp
    import oss_answer as o
    data = {kind: json.loads(read(DOC/f"integrated/raw/ossblocks58-{kind}.json", h))
            for kind, h in SCORE.items()}
    probe = [dict(id=i, piece=piece) for i, piece in zip(MARKERS, o.MARKERS, strict=True)]
    tail = data["final"]["inputs"][0]["pieces"][-12:]
    calls = 0
    for kind, doc in data.items():
        simple = kind == "final"
        for group in doc["launches"]:
            client = Mock(think=False)
            rows = group["rows"]
            need(len(rows) == 3, "shape")
            replies = [dict(tokens=probe), dict(tokens=[p["id"] for p in tail] if simple else tail)]
            for q, rec, (digit, answer) in zip(doc["inputs"], rows, EXPECTED, strict=True):
                ids = [p["id"] for p in q["pieces"]]
                need(rec["payload"]["prompt"] == ids, "input IDs")
                output = [t for part in rec["stream"] for t in part["tokens"]]
                need(output[-2:] == [digit, MARKERS[0]], "final token or stop")
                content = "".join(part["content"] for part in rec["stream"])
                n = rec["final"]["tokens_predicted"]
                cached = rec["counts"]["cache_n"]
                need(n == len(output) and rec["final"]["stop_type"] == "eos", "natural stop")
                result = dict(id_slot=0, index=0, stop=True, truncated=False, stop_type="eos",
                              tokens=output, content=content, tokens_predicted=n,
                              timings=dict(cache_n=cached, prompt_n=len(ids)-cached, predicted_n=n),
                              generation_settings=dict(temperature=0, n_predict=96, ignore_eos=False,
                                                       backend_sampling=False))
                replies.extend([dict(prompt=q["rendered"]), dict(tokens=ids), result, dict(content=answer)])
            client.json.side_effect = replies
            items = [bp.Request(i, k, "replay", 96) for i, k in enumerate(NAMES, 1)]
            out = list(bp.oss_prefix_queue(client, items, 2048, False, group["arm"] == "reuse",
                                           answer_only=simple))
            need([(r["id"], r["response"], r["answer_status"]) for r in out] ==
                 [(k, value, "complete") for k, (_, value) in zip(NAMES, EXPECTED, strict=True)], "final text")
            inputs = [params["tokens"] for (route, params), _ in client.json.call_args_list
                      if route == "/detokenize"]
            need(inputs == [[t] for t, _ in EXPECTED], "non-final tokens sent for decoding")
            calls += len(inputs)
            if not simple:
                for record in rows:
                    tokens = [t for p in record["stream"] for t in p["tokens"]]
                    c = Mock(think=False)
                    c.json.side_effect = [dict(tokens=probe), dict(tokens=tail)]
                    parser = o.FinalAnswer(c, answer_only=False)
                    for n in range(1, len(tokens)):
                        reply = dict(tokens=tokens[:n], tokens_predicted=n, stop_type="limit")
                        need(parser.extract(reply) == (None, "limit"), "incomplete prefix")
                    need(c.json.call_count == 2, "truncated output sent for decoding")
    need(calls == 18, "expected all rows")
    print("PASS 18 archived responses and 153 truncated prefixes")


def live(args, base):
    import fcntl
    need(sorted(os.sched_getaffinity(0)) == [0, 2, 4], "use taskset -c 0,2,4")
    server = args.server.resolve(strict=True)
    model = args.model.resolve(strict=True)
    with model.open("rb") as weights, server.open("rb") as binary:
        fcntl.flock(weights, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(model.name == MODEL and file_digest(weights, "sha256").hexdigest() == MODEL_SHA, "model")
        need(file_digest(binary, "sha256").hexdigest() == args.server_sha, "server")
        (base/"models").mkdir()
        (base/"models"/MODEL).symlink_to(model)
        bindir = base/"build/linux/bin"
        bindir.mkdir(parents=True)
        (bindir/SERVER).symlink_to(server)
        data = payload()
        short, final = args.profile == "short", args.profile == "final"
        cmd = [sys.executable, "-BS", "-X", "utf8", "scripts/batch_prompts.py", "gpt-oss-20b",
               "--threads", "3", "--mask", "0x15", "--slots", "1", "--ctx", "2048",
               "--weights", "mapped", "--steps", "4" if short else "96", "--"+args.mode+"-prefix"]
        if final:
            cmd.append("--answer-only")
        env = dict(PATH=os.environ["PATH"], TMPDIR=str(base), OPENBLAS_NUM_THREADS="1",
                   LC_ALL="C.UTF-8", PYTHONDONTWRITEBYTECODE="1")
        with subprocess.Popen(cmd, cwd=base, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True) as child:
            try:
                out, err = child.communicate(data, timeout=1800)
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                raise
        need(child.returncode == 0 and not err, f"command rc {child.returncode}, stderr bytes {len(err)}")
        expected = [dict(id=name, response=None if short else value, stop="limit" if short else "eos",
                         prompt_tokens=349 if final else 339, generated_tokens=4 if short else 2 if final else 18,
                         answer_status="limit" if short else "complete")
                    for name, (_, value) in zip(NAMES, EXPECTED, strict=True)]
        encoded = "".join(json.dumps(row) + "\n" for row in expected).encode()
        need(encoded == out, "different final responses or counts")
        print("PASS", args.profile, args.mode, "three results",
              "stdin", sha256(data).hexdigest(), "stdout", sha256(out).hexdigest(), "server", args.server_sha)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT/"local-runs/index-check/bundle76")
    p.add_argument("--overlay", type=Path, default=HERE/"candidate")
    p.add_argument("--profile", choices=("offline", "chat", "short", "final"), default="offline")
    p.add_argument("--mode", choices=("reuse", "recompute"), default="reuse")
    p.add_argument("--server", type=Path)
    p.add_argument("--server-sha")
    p.add_argument("--model", type=Path, default=ROOT/"models/gpt-oss-20b"/MODEL)
    args = p.parse_args()
    sys.path.insert(0, str(ROOT/"local-runs/partial64/promote76/real"))
    import contract
    with TemporaryDirectory() as t:
        base = Path(t)
        target = base/"scripts"
        target.mkdir()
        for name, digest in (contract.SCRIPTS["bundle"] | CHANGES).items():
            src = args.overlay if name in CHANGES else args.repo
            (target/(name+".py")).write_bytes(read(src/"scripts"/(name+".py"), digest))
        sys.path.insert(0, str(target))
        if args.profile == "offline":
            offline()
        else:
            need(args.server and args.server_sha, "supply server and digest")
            live(args, base)


if __name__ == "__main__":
    try:
        main()
    except Invalid as error:
        print("FAIL", str(error), file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print("FAIL", type(error).__name__, file=sys.stderr)
        sys.exit(1)
