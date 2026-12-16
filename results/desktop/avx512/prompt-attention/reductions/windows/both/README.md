# AVX-512 maximum and softmax with the Microsoft x64 ABI

[Complete change](all.patch.gz) · [Change after maximum](release.patch.gz) · [Build and test identities](build.json) · [Original records](native.json.gz)

The [five-entry object](../max/README.md) gains an independent softmax function. On an eligible processor and tile, request the prompt path with `LLMCPU_FA512=1`. Set `LLMCPU_FA512_SOFTMAX=1` to try the new function and `LLMCPU_FA512_MAX=1` to request maximum reduction. Only the exact value `1` requests either reduction. CPU and OS checks, layout decisions, fallback and tracing stay in the ordinary caller.

**All execution was on Linux.** This study checks the Windows-targeted code and its Microsoft x64 calling convention. Native Windows loading, unwinding, MSVC caller behavior and Windows throughput remain unmeasured. The per-row call, constant loads and register saves may affect short prompts and masks with few eligible rows.

## How the sixth function works

`llmcpu_fa512_softmax` receives a pointer to 64 scores, the maximum's FP32 bits, a pointer to the FP64 sum and a pointer to a 116-byte table. It subtracts the maximum and accepts the row when all 64 differences are finite with magnitude at most 86. On success it writes the 64 exponentials and their sum and returns one. It preserves the [b13171 polynomial and summation order](../../softmax/README.md). On failure it returns zero without writing the row or sum. The caller then evaluates the original function on the entire row.

The [initial generator](patch.py) used the literal `0x5555` for the masked addition that combines even lanes. Zig produced a reference to `__real@00000000ffffffff` with an `IMAGE_REL_AMD64_REL32` relocation at offset `0x1644` in `.text`. Copying just the instructions would have lost the referenced constant. The [revised generator](final.py) passes the mask in the same table as the polynomial coefficients and lane permutation. The addition stays masked so inactive lanes cannot set extra floating-point flags. The archived first build records the relocation and its object hash.

## Measured checks

Rebuilding the separate decode object changed its COFF timestamp. The [verifier](verify.py) reconstructs both file hashes by replacing just that four-byte field. The ELF object, instruction bytes and entry offsets matched the previous build.

The CMake and standalone Zig builds for `x86_64-windows-msvc` produced the same final object. Its 6,125 instruction bytes have six entry points, no imports and no text relocations. The object reader verified those bytes and offsets after conversion to ELF, in three direct probes and in the graph executable. The Windows GNU cross-compiled caller had six prompt and four decode references. The AVX2-only caller had zero. Neither contained EVEX or `vpdp` instructions. Eight separate compile-time exclusions removed the prompt references.

| Direct check | Coverage |
| --- | --- |
| Register preservation | Eight calls across six entries, with accepted and fallback cases for both reductions. Eight nonvolatile GPRs and XMM6–XMM15 low 128 bits |
| Softmax | 779,504 accepted rows and 368,928 unchanged fallback rows. The full caller matched 73,499,648 FP32 outputs, 1,148,432 FP64 sums and final MXCSR |
| Maximum | 2,097,152 rows and 2,048 guarded tiles covering 66,560 mixed rows |
| Other four functions | 512 product cases, 262,144 transposed FP16 values, 8,388,608 lane checks and 5,120 strided mask classifications |

The [probe adapters](checks.py) verify the 29 words in the table and the return status independently of the softmax sum. Both reductions were checked under four rounding modes and all four combinations of DAZ and FTZ with exceptions masked. A rejected row can set sticky flags before the fallback repeats the subtraction. The tests establish final MXCSR in that environment. Trapping with unmasked exceptions remains untested.

### Full GGML graphs

Each candidate ran against the original CPU library. Its graph inputs and outputs also matched the [combined Linux study](../../both/README.md) across 63 workloads and 15 extra switch controls per build. The visible-mask case and those controls exercise every combination of absent, `0`, `01` and `1` for both switches. Feature counts measure graphs with at least one use.

| Linux process | Pairs | FP32 outputs | Products | Key packs | Masks | Maxima | Softmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary GCC | 78 | 12,937,216 | 40 | 36 | 24 | 28 | 24 |
| GCC calling Windows code | 78 | 12,937,216 | 40 | 36 | 24 | 28 | 24 |
| AVX2 only | 78 | 12,937,216 | 0 | 0 | 0 | 0 | 0 |

After normalizing source paths, both GCC operator objects matched the combined Linux study byte for byte.

## Verify offline

From the project root, use Python 3.11 or newer with GNU patch. The [verifier](verify.py) replays the failed and revised source changes, checks the direct receipts and audits all 234 graph pairs. It uses the earlier archived studies and requires no models or native test executables. Add `--history` in a checkout with the SHA-256 Git history to check the 351-file selection at [the base revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) and regenerate the maximum, first softmax and final Git trees in a temporary index.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/reductions/windows/both"
python3 -BS "$p/verify.py"
(cd "$p" && sha256sum -c SHA256SUMS)
```

On the original machine `python3 -BS "$p/record.py" --compare` also compares the two source exports, reads the first object's text relocation, checks the final executable instruction spans and archive members and compares the compressed records byte for byte.

## Repeat the native checks

Use the [Windows object study's dependencies](../../../../windows-paired/README.md#reproduce-on-linux), including Zig 0.15.2, Linux x86-64 with AVX-512 VNNI and an executable temporary filesystem. Keep `old` set to the [clean control export with both Linux builds](../../README.md#run-an-experiment). The direct checks can run separately. The graph driver additionally requires the original control archive hashes, which can change with compiler versions and embedded source paths.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/reductions/windows/both"
work=$(mktemp -d)
s="$work/src"
mkdir "$s"
git archive 546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113 \
    src scripts tests examples Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps" "$s/.deps"
gzip -dc "$p/all.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$p/verify.py" --source "$s"
bash "$p/direct.sh" "$s" "$old" "$work/proof"
bash "$p/graphs.sh" "$s" "$old" "$work/proof"
```

For the separate [Linux operator comparison](../max/linux.py), set `prior` to the combined Linux study's original source and builds. Run `python3 -BS "$p/../max/linux.py" "$s" "$prior" "$work/unchanged"` in the same shell.

To reproduce the first relocation, use a separate fresh export from the base revision. Apply [the maximum change](../max/release.patch.gz), run `python3 -BS "$p/patch.py" "$s" "$work/first.patch"` with that export in `s`, and apply the generated diff. Configure the [Windows cross build](../../../../windows-paired/cross.sh) with the restricted flag set to `OFF`, build `fa512_external.obj` with Ninja and run `objdump -r -j .text` on that object.
