"""One-turn local Qwen2.5 chat. Tokenization is outside the inference timer."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from qwen_inputs import chat, Tokenizer
from decoding import draft_args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--model", choices=["q05","q15","q30"], default="q15")
    p.add_argument("--threads", type=int, help="Default uses the OpenMP or cgroup CPU allowance")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--serial", action="store_true", help="Disable speculative decoding")
    args = p.parse_args()
    folder = Path("models",args.model)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    prompt = tokenizer.encode(chat(args.prompt)).ids
    exe = "build/qwen"
    with tempfile.NamedTemporaryFile("w") as f:
        print(*prompt,file=f,flush=True)
        command = [exe,folder/"bf16.gguf","--steps",str(args.steps),"--input",f.name,"--stop","--no-warmup"]
        if args.threads is not None:
            command += ["--threads", str(args.threads)]
        if not args.serial:
            command += draft_args(args.model)
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, check=True)
    row = json.loads(result.stdout)
    print(tokenizer.decode(row["outputs"][0], skip_special_tokens=True))
    print(f'\n{row["generated"]} steps, {row["tps"]:.2f} decode tokens/s, '
          f'{row["prefill_s"]:.3f} s prefill, {row["passes"]} target passes')


if __name__ == "__main__":
    main()
