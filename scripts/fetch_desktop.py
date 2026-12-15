"""Optional one-time acquisition of pinned text GGUFs. Chat never calls this."""
import argparse
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

MODELS = Path(__file__).resolve().parents[1] / "models"
CUDA_RELEASE = "b13171"
CUDA = {
    "llama-b13171-bin-win-cuda-13.5-x64.zip":
        "a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a",
    "cudart-llama-bin-win-cuda-13.5-x64.zip":
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}
SMOLLM2 = ("bartowski/SmolLM2-135M-Instruct-GGUF", "09816acd5d99df7be770d85ea30822623dab342c")
DANUBE3 = ("h2oai/h2o-danube3-500m-chat-GGUF", "73d306884d4f4ed09fa6d146fe3260e3b739dc74")
QWEN25 = ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9")
QWEN = ("ggml-org/Qwen4-35B-A3B-GGUF", "3491e7cd686ae33d406931faf76db98fc6cb9c06")
PACKAGES = {
    "smollm2-135m": (*SMOLLM2, {
        "SmolLM2-135M-Instruct-Q4_K_M.gguf":
            "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    }),
    "smollm2-135m-q4-0": (*SMOLLM2, {
        "SmolLM2-135M-Instruct-Q4_0.gguf":
            "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03",
    }),
    "danube3-0.5b": (*DANUBE3, {
        "h2o-danube3-500m-chat-Q4_K_M.gguf":
            "021f78849c5670ecb2aa4cd7c5972eee0a3c9e41e33e5902c408a2ab989f0b43",
    }),
    "danube3-0.5b-q5": (*DANUBE3, {
        "h2o-danube3-500m-chat-Q5_K_M.gguf":
            "32645ff099bb40bf1f9d5035b5cda887ed54d3760e0ab1b5ac2dc8cdd2f7ab42",
    }),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B-GGUF",
                   "23749fefcc72300e3a2ad315e1317431b06b590a", {
        "Qwen3-0.6B-Q8_0.gguf":
            "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    }),
    "granite-moe": ("bartowski/granite-3.0-1b-a400m-instruct-GGUF",
                    "0e1c3cecaa6e49ac0721be91ef441ec72eae62d4", {
        "granite-3.0-1b-a400m-instruct-Q4_K_M.gguf":
            "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc",
    }),
    "qwen2.5-1.5b": (*QWEN25, {
        "qwen2.5-1.5b-instruct-q4_k_m.gguf":
            "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    }),
    "qwen2.5-1.5b-q4-0": (*QWEN25, {
        "qwen2.5-1.5b-instruct-q4_0.gguf":
            "dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb",
    }),
    "qwen2.5-1.5b-q5": (*QWEN25, {
        "qwen2.5-1.5b-instruct-q5_k_m.gguf":
            "b46661073c18e5b56a41fa320975f866a00def1ff08feef4718e013258896f8c",
    }),
    "qwen3-4b": ("unsloth/Qwen3-4B-Instruct-2507-GGUF",
                 "a06e946bb6b655725eafa393f4a9745d460374c9", {
        "Qwen3-4B-Instruct-2507-Q4_K_M.gguf":
            "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
    }),
    "gpt-oss-20b": ("ggml-org/gpt-oss-20b-GGUF",
                    "41e8a94d15d62070b36cf4553a0250717ecf46b8", {
        "gpt-oss-20b-MXFP4.gguf":
            "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    }),
    "inkling2": ("lmstudio-community/Inkling-2-Mini-GGUF",
                 "23c938b028945d4b0fa9f71fb603b5cd1a683e71", {
        "Inkling-2-Mini-Q4_K_M.gguf":
            "dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de",
    }),
    "qwen38": ("lmstudio-community/Qwen3.8-27B-GGUF",
               "5a7da681f60570ab5b439a587e912d2e5eddb582", {
        "Qwen3.8-27B-Q4_K_M.gguf":
            "e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520",
    }),
    "qwen4": (*QWEN, {
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf":
            "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf":
            "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf":
            "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
    }),
    "qwen4-q8": (*QWEN, {
        "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf":
            "b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97",
        "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf":
            "3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7",
        "Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf":
            "1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d",
    }),
    "qwen4-mtp": (*QWEN, {
        "mtp-Qwen4-35B-A3B-Q4_0.gguf":
            "a0ffbc982c16e9a51d47a1cd71259ee1aef68bcf37f1435b1d6df23949e2ae57",
    }),
    "inkling2-dspark": ("Ninnix96/Inkling-2-Mini-DSpark-GGUF",
                         "6b8850b2637ab06f21695d392c797c2232050d9a", {
        "Inkling-2-Mini-DSpark-333M.gguf":
            "89cddd423e0b05a55ee97384c6cc3b45e608e683f5a70030892bfceb9dfa6f05",
    }),
}

# These single-file models use local.py's ordinary GGUF path, with no preset.
SINGLE_FILE_BYTES = {
    "smollm2-135m": 105_454_432,
    "smollm2-135m-q4-0": 91_893_088,
    "danube3-0.5b": 317_877_408,
    "danube3-0.5b-q5": 368_454_816,
    "qwen3-0.6b": 639_446_688,
    "granite-moe": 821_845_024,
    "qwen2.5-1.5b": 1_117_320_736,
    "qwen2.5-1.5b-q4-0": 1_066_227_232,
    "qwen2.5-1.5b-q5": 1_285_494_304,
    "qwen3-4b": 2_497_281_120,
    "gpt-oss-20b": 12_109_566_624,
}


def chat_command(model):
    """Use the same Python and the verified file, including LM Studio paths."""
    args = [sys.executable, str(Path(__file__).resolve().with_name("local.py")), str(model)]
    if sys.platform == "win32":
        # PowerShell needs the call operator for a quoted executable.
        return "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in args)
    return shlex.join(args)


def fetch(package, offline=False):
    if package == "cuda":
        dest = MODELS.parent / ".deps" / ("cuda-" + CUDA_RELEASE)
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{CUDA_RELEASE}"
        files = CUDA
    else:
        repo, revision, files = PACKAGES[package]
        dest = MODELS / package
        base = f"https://huggingface.co/{repo}/resolve/{revision}"
    dest.mkdir(parents=True, exist_ok=True)
    expected = SINGLE_FILE_BYTES.get(package)
    for name, digest in files.items():
        target = dest / name
        if package != "cuda" and not target.exists():
            # Verify an existing LM Studio file in place. Never write there.
            installed = list((Path.home() / ".lmstudio/models").rglob(name))
            if len(installed) == 1 and installed[0].is_file():
                target = installed[0]
        path = target
        if not target.exists():
            if offline:
                raise FileNotFoundError(target)
            path = dest / (name + ".part")
            print(f"Downloading {name}", flush=True)
            subprocess.run(["curl", "-fLsS", "--retry", "4", "--continue-at", "-",
                            "--connect-timeout", "30", "--output", path,
                            f"{base}/{name}"], check=True)
        if expected is not None:
            size = path.stat().st_size
            if size != expected:
                raise ValueError(f"Incorrect size for {path} ({size} bytes, expected {expected})")
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Incorrect SHA-256 for {path}: {actual}, expected {digest}")
        if path != target:
            path.rename(target)
        print(f"Verified {digest}  {name}", flush=True)
        if expected is not None:
            print(chat_command(target), flush=True)
        if package == "cuda" and not offline:
            with zipfile.ZipFile(target) as archive:
                archive.extractall(dest)


def main(argv=None):
    sizes = ", ".join(f"{name} ({size / 2**20:.0f} MiB)" for name, size in SINGLE_FILE_BYTES.items())
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Single-file downloads include {sizes}.")
    parser.add_argument("packages", nargs="+", choices=[*PACKAGES, "cuda"])
    parser.add_argument("--offline", action="store_true", help="Only verify existing files")
    args = parser.parse_args(argv)
    for package in args.packages:
        fetch(package, args.offline)


if __name__ == "__main__":
    main()
