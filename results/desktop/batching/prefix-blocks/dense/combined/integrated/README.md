# Prompt attention and shared documents in one CPU server

[Server link](link.json) · [Checked source changes](versions.json) · [Combined patch](release.patch.gz) · [Source hashes](source.sha256)

The [Qwen3 command](../../../../../avx512/prompt-attention/command/rebuild/README.md) and the [dense prefix comparison](../serve/README.md) each used a server with a different set of changes. This check puts both into one executable. Its client also includes a preset for the [current layer’s expert reads](../../../../../read-ahead.md#reading-gpt-oss-without-a-pack) on GPT-OSS.

The [link driver](link.py) checks the three generated C++ files against their original contents, allowing for the different source directory. It also checks compiler flags, the complete list and order of link inputs, and every static library. Three control links must reproduce the exact original executables.

| Build | Changed libraries relative to the clean control |
| --- | --- |
| Clean | None |
| Prompt | `libggml-cpu.a` with the regular GCC implementation |
| Dense | `libllama.a` and `libserver-context.a` with the prefix changes |
| Combined | All three libraries |

The combined server carries both the prompt mask trace and the native dense-prefix marker. The expert preset uses the existing kernel and issues Linux read hints for expert weights after routing. It requires no fourth library.

The [verifier](verify.py) starts from the archived prompt launcher and applies the six-file queue change and the two-file expert change in both orders. Both touch `scripts/local.py`. The resulting seven files must have identical SHA-256 digests in either order and agree with the combined patch. All native files must match the inputs to the final link. The [dense](dense.sha256) and [expert](oss.sha256) command manifests cover the same executable and implementation files.

The integrated build passed 252 native selector checks. The combined Python suite ran 396 tests, including every test in both parent suites. The 395 Linux tests passed and the Windows processor registry test was skipped. The [original records](originals.json.gz) include the changed parent files and the build and test transcripts. These results establish build identities and test coverage. Model outputs and timings require separate measurements.

## Verify offline

Use Python 3.11 or newer and GNU patch from the project root. No server or model is required.

```bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/combined/integrated
python3 -BS "$d/link.py"
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Reconstruct the source

Use the [command export](../../../../../avx512/prompt-attention/command/rebuild/README.md#repeat-the-command) as `$source`. Make a new directory for the combined build. The manifest covers the source and tests used in the experiment. It excludes local model files and build products.

```bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/dense/combined/integrated"
joint=$(mktemp -d)
cp -a "$source"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$joint/"
gzip -dc "$d/release.patch.gz" | patch -d "$joint" -p1 -F0 --batch --forward -s
(cd "$joint" && sha256sum -c --quiet "$d/source.sha256")
for k in .deps models results; do ln -s "$PWD/$k" "$joint/$k"; done
cmake -S "$joint/src/desktop" -B "$joint/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$joint/build/linux" llama-server fit-screen
```

The original link used the three build directories in [the link record](link.json). Its `--build` option expects those existing libraries and the recorded Ninja configurations. A clean build can embed different source paths and produce a different executable hash. The optional `--source` and `--build` checks of `verify.py` compare original exports against the recorded binary and generated source hashes.
