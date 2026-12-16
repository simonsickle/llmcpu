"""Exercise the opt-in singleton assembly via the Linux-to-Win64 adapters."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

SETTINGS = {
    "q4": ("LLMCPU_Q4_GEMV4", "--raw-q4", "llmcpu Q4_K dense x4 AVX-512 VNNI",
           "llmcpu_q4raw4_512", "Raw Q4_K dots, panels and 36 full GGML graphs match stock."),
    "q6": ("LLMCPU_Q6_GEMV", "--q6-gemv", "llmcpu Q6_K dense strip AVX-512 VNNI",
           "llmcpu_q6_gemv_512", "Q6_K dense strip controls and guarded rows match stock."),
}


def need(cond, why):
    if not cond:
        raise ValueError(why)


def run(root, mixed):
    sys.path.insert(0, str(root/"scripts"))
    import check_win64_abi as abi
    need(abi.ROOT==root, "Different build helper")
    build = root/"build/linux"
    config = abi.build_config(build)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1")
    groups = ["q4","q6"] if mixed else ["q4"]
    reports = []
    with TemporaryDirectory(dir=build, prefix="win64-check-") as tmp:
        binary = abi.link(config,build,Path(tmp))
        names = (Path(tmp)/"names").read_text().splitlines()
        control = sp.run([binary], capture_output=True, text=True,env=env|{"LLMCPU_ABI_CLOBBER":"1"})
        need(control.returncode==90 and "Win64 ABI mismatch in abi_probe, xmm6" in control.stderr,
             "Missed XMM6 clobber")
        for name in groups:
            setting,flag,marker,symbol,proof = SETTINGS[name]
            need(f"{symbol} win_{symbol}" in names, "Missing adapter "+symbol)
            for tag,value,expected in [
                ("disabled", {}, False),
                ("wide", {setting:"1"}, True),
                ("restricted", {setting:"1","LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"}, False),
            ]:
                child = sp.run([binary,flag], env=env|value, capture_output=True, text=True, check=True)
                lines = child.stderr.splitlines()
                need(child.stdout.splitlines().count(proof)==1 and lines.count(marker)==int(expected),
                     (name,tag,child.stdout,child.stderr))
                if tag=="restricted":
                    need(not any("AVX-512" in s or "VNNI" in s for s in lines), "Wide fallback")
                entered = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$", child.stderr, re.M)
                need(len(entered)==1 and int(entered[0][1])==len(names), "Wrapper count")
                reports.append(dict(kernel=name, case=tag, markers=lines.count(marker), flags=value,
                                    entered=int(entered[0][0]), proof=proof))
    return dict(negative="XMM6 clobber detected", adapters=len(names), runs=reports)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--mixed", action="store_true", help="Also check the Q6_K experiment")
    cli.add_argument("--pins", type=Path, help="Verify the exact launch sources and server on the original host")
    a = cli.parse_args()
    folder = a.source.resolve(strict=True)
    if a.pins:
        pairs = [row.split("  ",1) for row in a.pins.read_text().splitlines()]
        for h,k in pairs:
            if not k.startswith("driver/"):
                need(sha256((folder/k).read_bytes()).hexdigest()==h,k)
    print(json.dumps(run(folder,a.mixed), indent=2, sort_keys=True))
