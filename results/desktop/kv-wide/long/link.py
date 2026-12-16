"""Link the checked CPU libraries into the unchanged server, verifying the control link first."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import shlex
import subprocess as sp

LIB = "llama/ggml/src/"
GGML = {LIB + "libggml" + suffix + ".a" for suffix in ("", "-cpu", "-base")}
OBJECT = LIB + "CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o"
SERVER = "bin/llama-server"
MARK = b"llmcpu paired KV long AVX-512"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def ninja(folder, *options):
    return sp.check_output(["ninja", "-t", *options], cwd=folder, text=True)


def link_command(folder):
    body = ninja(folder, "commands", "llama-server").splitlines()[-1]
    words = shlex.split(body)
    need(words[:2] == [":", "&&"] and words[-2:] == ["&&", ":"], body)
    need(words[2:5] == ["/usr/bin/c++", "-O3", "-DNDEBUG"], "Link flags")
    need(words[5].startswith("-Wl,--dependency-file=") and words[7:9] == ["-o", SERVER], "Link outputs")
    inputs = [words[6], *words[9:-2]]
    for word in inputs:
        if word in ("-ldl", "-lm"):
            continue
        need(not word.startswith(("-", "@", "/")) and ".." not in Path(word).parts and
             Path(word).suffix in (".a", ".o"), "Link input " + word)
    need(all(inputs.count(f) == 1 for f in GGML), "GGML libraries")
    # Only the attention translation unit includes the changed native headers.
    seen = {}
    for line in ninja(folder, "deps").splitlines():
        if ": #deps" in line:
            obj = line.partition(": #deps")[0]
        if line.rstrip().endswith(("/src/desktop/kv512.inc", "/src/desktop/grouped_attention.inc")):
            need(obj == OBJECT, "Additional affected object " + obj)
            seen[Path(line.strip()).name] = True
    need(len(seen) == 2, "Incomplete attention dependency graph")
    return inputs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    before, after = args.original.resolve(), args.candidate.resolve()
    need(before != after and not (after / SERVER).exists(), "Fresh build directory required")
    inputs = link_command(before)
    need(inputs == link_command(after), "Link commands differ")
    work = args.scratch.resolve()
    work.mkdir()
    paths = {before / path for path in inputs if not path.startswith("-")} | {after / path for path in GGML}
    paths.add(before / SERVER)
    pins = {path: sha(path) for path in sorted(paths)}
    for path, h in pins.items():
        print(h, path)
    for active, output in ((False, work / "control"), (True, after / SERVER)):
        command = ["/usr/bin/c++", "-O3", "-DNDEBUG", "-o", output]
        for token in inputs:
            folder = after if active and token in GGML else before
            command.append(token if token.startswith("-") else folder / token)
        print(shlex.join(map(str, command)))
        sp.run(command, check=True)
        need((MARK in output.read_bytes()) == active, "Long selector in wrong server")
        need((pins[before / SERVER] == sha(output)) != active, "Control or candidate binary")
        print(sha(output), output)
    need(all(sha(path) == h for path, h in pins.items()), "Link inputs changed")
    sp.run([after / SERVER, "--version"], check=True)
    print("Verified identical control relink and replacement of the three tested GGML archives")


if __name__ == "__main__":
    main()
