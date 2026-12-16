# AVX-512 prompt maxima with the Microsoft x64 ABI

[Operator change](release.patch.gz) · [Build identities](build.json) · [Original records](native.json.gz) · [Verifier](verify.py)

The Windows prompt object gains a fifth function, `llmcpu_fa512_maxima`. On a supported build and CPU, set `LLMCPU_FA512=1` and `LLMCPU_FA512_MAX=1` to request it. The ordinary caller still checks the CPU, operating system and tile shape. The AVX2-only build omits both external attention objects.

The function reads 1–64 rows of 64 FP32 scores. It uses the [Linux maximum algorithm](../../max/README.md#reduction) and returns one bit per completed row. It leaves rows containing a signed zero, subnormal or NaN untouched for the original ordered reduction. The caller passes `0x7fffffff` as the fourth integer argument so the Windows object can do the sign transformation without referencing a constant pool.

## What ran

Zig 0.15.2 produced the same `x86_64-windows-msvc` object through CMake and the standalone compiler. Its 5,325 bytes of instructions have five entry points, zero text relocations and no imports. After GNU objcopy converted the code to ELF, the object reader checked the instruction bytes and entry offsets in two direct probes and the linked graph executable. **All execution was on Linux.** These checks cover arithmetic, dispatch and the Microsoft x64 calling convention. Native MSVC compilation of the caller, Windows loading, unwinding and Windows performance remain unmeasured.

* The [register test](../../../windows/probe/registers.S) checked eight nonvolatile integer registers and the low halves of XMM6–XMM15 across six calls, including both fallback and successful maximum tiles.
* The [maximum probe](../../max/maximum.cpp) checked 2,097,152 rows and 2,048 guarded tiles containing 66,560 mixed rows against b13171 `ggml_vec_max_f32`. It checked output bits, untouched slots, the validity bitmap and MXCSR across four rounding modes and four DAZ/FTZ combinations.
* The [other four entries](../../../windows/probe/README.md) passed 512 product cases, 262,144 transposed values, 8,388,608 mask lane checks and 5,120 strided mask classifications.
* The Windows GNU cross-compiled callers contained no EVEX or `vpdp` instructions. The ordinary caller had five prompt and four decode references. The restricted caller had zero. Eight compile-time exclusions independently removed the prompt references.
* With source paths normalized, GCC 14.2 produced byte-identical Linux operator objects to the [previous combined build](../../both/README.md) in ordinary and restricted configurations.

## Exact graph comparisons

Each graph ran against the previous CPU library. Its input and output hashes also matched the earlier [row-bound study](../../../mask/rows/README.md). Counts in the last four columns are graphs that used each operation at least once.

| Linux process | Pairs | FP32 outputs | Products | Key packs | Masks | Maxima |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary GCC | 66 | 11,364,352 | 28 | 24 | 12 | 25 |
| GCC calling Windows code | 66 | 11,364,352 | 28 | 24 | 12 | 25 |
| AVX2 only | 66 | 11,364,352 | 0 | 0 | 0 | 0 |

In three additional visible-mask comparisons, both maximum and softmax were requested. The ordinary operator selected both, the external caller selected only maximum and the restricted build selected neither. All three outputs matched the previous operator.

## Verify offline

From the project root, use Python 3.11 or later and GNU patch. The [verifier](verify.py) regenerates the source change, applies both patch representations to five archived parent files, checks the probe receipts and replays all graph audits. No models or executables are bundled. Add `--history` with the full SHA-256 Git history to check the [351-file selection](../../../variants/source.sha256) at [the parent revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) and regenerate the exact patched Git tree in a temporary index.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/reductions/windows/max"
python3 -BS "$p/verify.py"
(cd "$p" && sha256sum -c SHA256SUMS)
```

On the original Linux machine, `python3 -BS "$p/record.py" --compare` also reads the source exports, static libraries, object files, linked callers and original transcripts. It regenerates the compressed records with fixed timestamps and checks them byte for byte.

## Repeat on Linux

Use the [Windows object study's prerequisites](../../../../windows-paired/README.md#reproduce-on-linux) with AVX-512 VNNI and an executable temporary directory. Keep `old` set to the [clean control export with both Linux builds](../../README.md#run-an-experiment). The graph driver checks the exact control archive hashes in the previous combined study. A fresh build with different embedded paths or compiler versions can fail that identity check. The [direct checks](direct.sh) can also run separately.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/reductions/windows/max"
work=$(mktemp -d)
s="$work/src"
mkdir "$s"
git archive 546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113 \
    src scripts tests examples Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps" "$s/.deps"
gzip -dc "$p/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$p/verify.py" --source "$s"
bash "$p/direct.sh" "$s" "$old" "$work/proof"
bash "$p/graphs.sh" "$s" "$old" "$work/proof"
```

The optional [GCC object check](linux.py) additionally needs the original combined study's source tree and its two pinned objects. With that tree in `prior`, run `python3 -BS "$p/linux.py" "$s" "$prior" "$work/unchanged"` after the graph comparison.
