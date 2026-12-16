"""Exercise the schema proposal gate, clipping and rollback for each supported Qwen alias."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory


TRACE = Path("results/desktop/grammar-qwen/forecast/trace.cpp")
TRACE_SHA = "ead09b3fe7d3c56664cfe9884edb1b7d88bd37634ea88a94022b3577c5d2ea5e"
MODELS = ("qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b")
CONFIGS = {"optimized": ["-O3", "-DNDEBUG"],
           "ubsan": ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all"]}
MESSAGES = b"""PASS independent controls, exact flag values and unsupported combinations
PASS exact JSON prefix, first three values, rejection, retry, clipping and request reset
PASS 120 aligned budgets, exact tail, suffix recovery and rollback
"""


def expected():
    return b"".join(f"{mode} {model}\n".encode() + MESSAGES for mode in CONFIGS for model in MODELS)


def fixture():
    root = next(p for p in Path(__file__).resolve().parents if (p/TRACE).is_file())
    data = (root/TRACE).read_bytes()
    if sha256(data).hexdigest() != TRACE_SHA:
        raise ValueError("Different schema planner fixture")
    text = data.decode()
    # Keep the historical tests, replacing the old exclusion of 4B with
    # controls that are still unsupported. Read the actual gate before
    # every aligned width trial instead of constructing the flags directly.
    aliases = '''    setenv("LLMCPU_QWEN_GRAMMAR","qwen3-4b",1);
    select(false,false);'''
    trials = '''    setenv("LLMCPU_QWEN_GRAMMAR","qwen3-4b",1);
    select(true,true);
    for (auto preset : {"q15","qwen3-4b ","qwen2.5-1.5b-q5","qwen3-4b-q8"}) {
        setenv("LLMCPU_QWEN_GRAMMAR",preset,1);
        select(false,false);
    }'''
    config = '''        setenv("LLMCPU_SCHEMA_WIDE",wide ? "1" : "0",1);
        auto f=SchemaForecast::configured(true);
        require(f.seed && f.wide==wide && !f.tried,"configured budget");'''
    setup = '''    const std::string model=std::getenv("LLMCPU_QWEN_GRAMMAR");
    controls();
    setenv("LLMCPU_QWEN_GRAMMAR",model.c_str(),1);'''
    for previous, updated in ((aliases, trials), ("    controls();", setup),
                              ("        SchemaForecast f{true,wide,false};", config)):
        if text.count(previous) != 1:
            raise ValueError("Different fixture anchor")
        text = text.replace(previous, updated)
    return text


def run(source):
    rows = bytearray()
    with TemporaryDirectory() as work:
        root = Path(work)
        test = root/"trace.cpp"
        test.write_text(fixture())
        for mode, flags in CONFIGS.items():
            exe = root/mode
            sp.run(["c++", "-std=c++17", *flags, "-Wall", "-Wextra", "-Werror",
                    "-I", source/"src/desktop", test, "-o", exe], check=True)
            for model in MODELS:
                env = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_STOCK="0", LLMCPU_STABLE="15",
                           LLMCPU_SUFFIX="schema", LLMCPU_SCHEMA_SOURCE="1", LLMCPU_QWEN_GRAMMAR=model)
                rows.extend(f"{mode} {model}\n".encode())
                rows.extend(sp.check_output([exe], stderr=sp.STDOUT, env=env))
    if rows != expected():
        raise ValueError("Unexpected schema planner output")
    return rows


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(run(args.source))
