"""Exercise the desktop kernels' Win64 calling convention from Linux x86-64.

Compile the actual _WIN32 assembly with ELF section names and without PE
unwind directives. Relink the Linux check-kquants suite through SysV to
Win64 adapters. This cannot test Windows exception handling or the loader.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build_config(build):
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise ValueError("Build the desktop runtime with scripts/build_desktop.sh first")
    config = dict(re.findall(r"^(\w+):\w+=(.+)$", cache.read_text(), re.M))
    for key in ("CMAKE_HOME_DIRECTORY", "CMAKE_COMMAND", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_NM", "CMAKE_OBJCOPY"):
        if not config.get(key):
            raise ValueError(f"Missing {key} in {cache}")
    if Path(config["CMAKE_HOME_DIRECTORY"]).resolve() != (ROOT / "src/desktop").resolve():
        raise ValueError("Select a desktop build of this checkout")
    for option in ("LLMCPU_REFERENCE_ONLY", "LLMCPU_TEST_AVX2_ONLY", "BUILD_SHARED_LIBS"):
        if config.get(option, "OFF").upper() not in {"OFF", "0", "FALSE", "NO"}:
            raise ValueError(f"Use the normal static desktop build with {option}=OFF")
    return config


def adapter(name, index):
    # Coverage counts distinct wrappers. Only the first entry needs
    # a locked operation when several workers enter the same function.
    return f"""
.text
.globl {name}
.type {name},@function
{name}:
    cmp byte ptr [rip+coverage+{index}],0
    jne .Lseen{index}
    lock or byte ptr [rip+coverage+{index}],1
.Lseen{index}:
    lea r11,[rip+.Llabel{index}]
    lea r10,[rip+win_{name}]
    jmp .Lenter
.size {name},.-{name}
.section .rodata
.Llabel{index}: .asciz "{name}"
"""


def for_elf(text):
    text = re.sub(r"^[ \t]*\.seh_\w+.*$", "", text, flags=re.M)
    text = text.replace('.section .rdata,"dr"', '.section .rodata')
    return text + '\n.section .note.GNU-stack,"",@progbits\n'


def link(config, build, out):
    cc = config["CMAKE_C_COMPILER"]
    names = set()
    objects = []
    for stem in ("kquants", "kquants_vl"):
        src = ROOT / "src/desktop" / (stem + ".S")
        asm, obj = out / (stem + ".s"), out / (stem + ".o")
        source = subprocess.check_output([cc, "-E", "-P", "-x", "assembler-with-cpp", "-D_WIN32=1", src],
                                         text=True)
        asm.write_text(for_elf(source))
        subprocess.run([cc, "-c", asm, "-o", obj], check=True)
        symbols = subprocess.check_output([config["CMAKE_NM"], "--defined-only", "--extern-only", obj], text=True)
        found = set(re.findall(r"^[0-9a-fA-F]+ T (llmcpu_\w+)$", symbols, re.M))
        if not found or names.intersection(found):
            raise ValueError(f"Missing or duplicate Win64 kernel symbols in {stem}")
        names.update(found)
        objects.append(obj)

    # Keep the original names for callers. Rename definitions and calls
    # inside the Win64 objects together, including jumps to the VL copies.
    entries = sorted(names)
    rename = out / "names"
    rename.write_text("".join(f"{name} win_{name}\n" for name in entries))
    for obj in objects:
        subprocess.run([config["CMAKE_OBJCOPY"], "--redefine-syms", rename, obj], check=True)
    bridge = (ROOT / "tests/win64_abi.S").read_text()
    bridge += f"\n.bss\n.globl coverage\ncoverage: .zero {len(entries)}\n"
    bridge += "".join(adapter(name, i) for i, name in enumerate(entries))
    asm = out / "bridge.s"
    asm.write_text(bridge)
    subprocess.run([cc, "-c", asm, "-o", out / "entry.o"], check=True)
    subprocess.run([cc, "-O2", "-c", f"-DENTRY_COUNT={len(entries)}",
                    ROOT / "tests/win64_abi.c", "-o", out / "driver.o"], check=True)

    ggml = build / "llama/ggml/src"
    archives = [ggml / f"libggml{s}.a" for s in ("", "-cpu", "-base")]
    tests = sorted((build / "CMakeFiles/check-kquants.dir").rglob("*.cpp.o"))
    if not any(p.name == "kquants.cpp.o" for p in tests) or not all(p.is_file() for p in archives):
        raise ValueError("Expected the static Linux check-kquants object files and GGML archives")
    binary = out / "check-win64"
    subprocess.run([config["CMAKE_CXX_COMPILER"], "-o", binary, *tests, *objects, out / "entry.o", out / "driver.o",
                    "-Wl,--start-group", *archives, "-Wl,--end-group", "-ldl", "-pthread", "-lm"], check=True)
    return binary


def verify(binary, env):
    control = subprocess.run([binary], capture_output=True, text=True,
                             env=dict(env, LLMCPU_ABI_CLOBBER="1"))
    if control.returncode != 90 or "Win64 ABI mismatch in abi_probe, xmm6" not in control.stderr:
        raise ValueError("The Win64 checker failed to detect a deliberate XMM6 clobber")
    print("Detected the deliberate XMM6 clobber", flush=True)
    for title, options, args in (
        ("default", {}, []),
        ("256-bit", {"LLMCPU_AVX512": "256", "LLMCPU_Q50_PROMPT_256": "1"}, []),
        ("AVX2", {"LLMCPU_VNNI": "0", "LLMCPU_Q50_PROMPT_256": "1"}, []),
        ("stock", {"LLMCPU_STOCK": "1"}, ["--stock"]),
    ):
        print(f"Checking Win64 calls with {title} dispatch", flush=True)
        subprocess.run([binary, *args], env={**env, **options}, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/linux")
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("This check requires Linux x86-64")
    build = args.build_dir.resolve()
    config = build_config(build)
    subprocess.run([config["CMAKE_COMMAND"], "--build", build, "--target", "check-kquants"], check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_CPU_TILED_MM"))}
    env["LLMCPU_STOCK"] = "0"
    features = json.loads(subprocess.check_output([build / "bin/check-kquants", "--features"], env=env))
    if not features.get("AVX2"):
        parser.error("Use an AVX2 host supported by the desktop build")
    with tempfile.TemporaryDirectory(dir=build, prefix="abi-") as tmp:
        verify(link(config, build, Path(tmp)), env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
