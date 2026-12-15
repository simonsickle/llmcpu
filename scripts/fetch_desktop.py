"""Optional one-time acquisition of pinned text GGUFs. Chat never calls this."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import zipfile

MODELS = Path(__file__).resolve().parents[1] / "models"
CUDA_RELEASE = "b13171"
CUDA = {
    "llama-b13171-bin-win-cuda-13.5-x64.zip":
        "a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a",
    "cudart-llama-bin-win-cuda-13.5-x64.zip":
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}
QWEN = ("ggml-org/Qwen4-35B-A3B-GGUF", "3491e7cd686ae33d406931faf76db98fc6cb9c06")
PACKAGES = {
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
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Incorrect SHA-256 for {path}: {actual}, expected {digest}")
        if path != target:
            path.rename(target)
        print(f"Verified {digest}  {name}", flush=True)
        if package == "cuda" and not offline:
            with zipfile.ZipFile(target) as archive:
                archive.extractall(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", nargs="+", choices=[*PACKAGES, "cuda"])
    parser.add_argument("--offline", action="store_true", help="Only verify existing files")
    args = parser.parse_args()
    for package in args.packages:
        fetch(package, args.offline)
