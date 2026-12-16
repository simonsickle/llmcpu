"""Run the normal Python CLI and copy its three JSON exchanges per question. No request hooks."""
import json
import os
from pathlib import Path
import runpy
import sys

CLI = "scripts/batch_prompts.py"
SERVER = Path("build/linux/bin/llama-server")
ROUTES = ("/apply-template","/tokenize","/completion")


def observe(archive):
    # Profile Python calls and returns only. No global or local variable is
    # replaced. In particular, the client's request headers are never copied.
    def profile(frame,event,value):
        if event not in ("call","return"):
            return
        function = frame.f_code.co_qualname
        if event=="call":
            if function=="HTTPConnection.request" and frame.f_back.f_code.co_qualname=="Client.request":
                args = frame.f_locals
                if args["url"] in ROUTES:
                    archive["http"].append(dict(route=args["url"],method=args["method"],
                                                request=args["body"].decode("utf-8")))
            elif frame.f_code is json.loads.__code__ and frame.f_back.f_code is json.load.__code__:
                parent = frame.f_back.f_back
                if parent.f_code.co_qualname=="Client.json" and parent.f_locals["route"] in ROUTES:
                    record = archive["http"][-1]
                    if record["route"]!=parent.f_locals["route"] or "reply" in record:
                        raise ValueError("Mismatched request and response")
                    record["reply"] = frame.f_locals["s"].decode("utf-8")
        elif function=="verify_pool" and Path(frame.f_code.co_filename).name=="batch_prompts.py" and value is None:
            args = frame.f_locals
            slot, = args["rows"]
            client = args["client"]
            exe = Path("/proc") / str(client.pid) / "exe"
            if not (SERVER.samefile(client.binary) and SERVER.samefile(exe) and
                    Path(args["props"]["model_path"]).samefile(args["model"])):
                raise ValueError("Different server or model")
            archive["slots"].append(dict(
                id=slot["id"], context=slot["n_ctx"], width=slot["llmcpu_prefix_block"],
                alias=slot["llmcpu_prefix_dense"], weights=client.weights, batch=client.batch,
                model=args["model"].name, ubatch=client.ubatch_size, total=args["props"]["total_slots"],
                client_cpus=sorted(os.sched_getaffinity(0)),
                server_cpus=sorted(os.sched_getaffinity(client.pid))))
        elif function=="running" and Path(frame.f_code.co_filename).name=="local.py" and value is None:
            proc = frame.f_locals.get("proc")
            if proc is not None:
                archive["server_exit"].append(proc.returncode)
    return profile


def main():
    out = Path(sys.argv[1])
    sys.argv = [CLI,*sys.argv[2:]]
    sys.path[0] = str(Path(CLI).resolve().parent)
    record = dict(argv=list(sys.argv),slots=[],http=[],server_exit=[])
    sys.setprofile(observe(record))
    try:
        runpy.run_path(CLI,run_name="__main__")
    finally:
        sys.setprofile(None)
    with out.open("x",encoding="utf-8") as f:
        json.dump(record,f,ensure_ascii=False,allow_nan=False)


if __name__=="__main__":
    main()
