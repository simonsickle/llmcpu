"""Compare b13171's four token passes on the original and filtered map."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BEGIN = "        // auto-detect special tokens by text"
END = "        if (pre_type == LLAMA_VOCAB_PRE_TYPE_SOPRANO)"
DIGEST = "e2ae31da66f1ebd0cf411c546f0b7a6e0c430d1ca027bfb89c7653290efa7dc5"
LOOP = "for (const auto & t : token_to_id)"
NEW = "for (const auto & t : llmcpu_specials)"
MODES = {
    "optimized": ["-O3"],
    "ASan+UBSan": ["-O1","-fno-omit-frame-pointer","-fno-pie","-no-pie",
                   "-fsanitize=address,undefined","-fno-sanitize-recover=all"],
}


def line(mode, literals, checks, active):
    return (f"PASS {mode}, {literals} literals, {checks} cases ({active} indexed), "
            "attributes, special IDs, EOG sets, iteration and log order\n").encode()


def expected():
    return (b"PASS pinned, CRLF and changed literal controls\n" +
            b"".join(line(mode,69,28,15) for mode in MODES))


def block(text):
    first = text.index(BEGIN)
    return text[first:text.index(END,first)]


def setup(root, tmp, env):
    # Run the real CMake transformation in isolation, including a changed
    # predicate that would make an ordinary word a control token.
    cmake = (root/"src/desktop/CMakeLists.txt").read_text()
    helper = cmake[cmake.index("function(replace_once "):].split("endfunction()",1)[0]+"endfunction()"
    hooks = cmake[cmake.index('file(READ "${VOCAB}" VOCAB_TEXT)'):cmake.index('set(PRIVATE_VOCAB ')]
    body = (root/".deps/llama.cpp/src/llama-vocab.cpp").read_text()
    original = block(body)
    if sha256(original.encode()).hexdigest() != DIGEST or original.count(LOOP) != 4:
        raise ValueError("Unexpected b13171 passes")
    literals = sorted(set(re.findall(r't\.first == "([^"]+)"', original)))
    if len(literals) != 69:
        raise ValueError("Unexpected special-token literals")
    (tmp/"literals.inc").write_text(",\n".join(json.dumps(s,ensure_ascii=False) for s in literals))
    (tmp/"passes.inc").write_text(original)
    script = ('cmake_minimum_required(VERSION 3.24)\n'+helper+'\nset(VOCAB "pinned.cpp")\n'+hooks+
              'file(WRITE "result.cpp" "${VOCAB_TEXT}")\n')
    (tmp/"check.cmake").write_text(script)
    expected_unit = original.replace(LOOP,NEW)
    for content,valid in [(body,True), (body.replace("\n","\r\n"),True),
                          (body.replace('t.first == "<|eom_id|>"','t.first == "plain"'),False)]:
        (tmp/"pinned.cpp").write_bytes(content.encode())
        proc = sp.run(["cmake","-P","check.cmake"],cwd=tmp,env=env,capture_output=True,text=True,timeout=20)
        if valid:
            if proc.returncode or block((tmp/"result.cpp").read_text()) != expected_unit:
                raise ValueError(f"Failed CMake comparison: {proc.stderr}")
        elif not proc.returncode or "Unexpected b13171 special-token predicates" not in proc.stderr:
            raise ValueError("Expected a change to reject the transform")
    unit = root/"build/linux/desktop-vocab.cpp"
    if unit.is_file() and block(unit.read_text()) != expected_unit:
        raise ValueError("Generated vocabulary does not use the expected loops")


def run(root):
    src = root/".deps/llama.cpp"
    includes = [src/"include",src/"src",src/"ggml/include",src/"ggml/src"]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(LC_ALL="C",ASAN_OPTIONS="halt_on_error=1",UBSAN_OPTIONS="halt_on_error=1")
    with TemporaryDirectory(prefix="bpe-specials-") as directory:
        tmp = Path(directory).resolve()
        setup(root,tmp,env)
        log = b"PASS pinned, CRLF and changed literal controls\n"
        for mode,flags in MODES.items():
            binary = tmp/mode
            sp.run(["c++","-std=c++17",*flags,"-Wall","-Wextra","-Werror","-I",root/"src/desktop","-I",tmp,
                    *(x for inc in includes for x in ("-isystem",inc)),HERE/"native.cpp","-o",binary],
                   cwd=tmp,env=env,check=True)
            proc = sp.run([binary],env=env,capture_output=True,text=True,timeout=120)
            if proc.returncode or proc.stderr:
                raise RuntimeError(f"{mode} exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
            log += line(mode,*map(int,proc.stdout.split()))
            binary.unlink()
    if log != expected():
        raise ValueError(f"Unexpected index test counts: {log!r}")
    print(log.decode(),end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True,type=Path)
    run(parser.parse_args().source.resolve(strict=True))
