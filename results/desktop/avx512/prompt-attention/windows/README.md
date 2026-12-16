# AVX-512 prompt attention with the Microsoft x64 ABI

[Build identities](build.json) · [Source change](release.patch.gz) · [Original transcripts](native.json.gz) · [Direct test](probe/README.md) · [Graph results](graphs/graphs.md)

The [row-bound candidate](../mask/rows/README.md) keeps the CPU feature checks, layout checks, masking, softmax and tracing in the ordinary attention operator. This patch moves four operations behind a pointer and scalar interface. CMake and Zig produce a separate Windows object from the same arithmetic used by Linux GCC and Clang. A separate [paired attention object](../../windows-paired/README.md) handles decode. An AVX2-only build omits both objects.

| Function | Input | Result |
| --- | --- | --- |
| `llmcpu_fa512_scores` | FP32 query rows with 128 coordinates and a packed 128 by 64 key panel | Accumulate 64 scores per query |
| `llmcpu_fa512_values` | FP32 score rows of 64 coordinates and a 64 by 128 value panel | Accumulate 128 values per query |
| `llmcpu_fa512_pack` | 64 rows of 128 half values with a byte stride | Transpose to 128 rows of 64 FP32 keys |
| `llmcpu_fa512_classify` | 1 through 64 rows of 64 half mask entries, stride and a pair of hidden entries | Return 0 for mixed, 1 for negative infinity or 2 for positive zero |

Products update only valid rows in increasing coordinate order, starting with the original FP32 accumulator. The caller supplies `0xfc00fc00` to the classifier as a scalar so the Windows code can run without a constant pool.

## Evidence

The [baseline caller check](verify-consumer.py) inspects the generated Windows build and a Windows GNU cross-compiled operator. The ordinary build has four external prompt references and four paired decode references. The restricted build has zero. Neither caller contains EVEX or `vpdp` instructions. Eight compile-time exclusions also remove the prompt references.

The CMake and standalone Windows MSVC-target objects for the prompt functions matched byte for byte. The code section consists of 5,039 bytes with no relocations. The [direct probe](probe/README.md) compared those bytes and all entry offsets again after conversion to an ELF object and linking into a Linux process. It checked 1,597,440 product outputs, 262,144 key conversions, 8,388,608 single-lane cases, 5,120 strided masks and preservation of nonvolatile registers. The [full graph comparison](graphs/graphs.md) then exercised all four prompt functions inside a generated Linux operator.

This experiment ran on Linux. Native MSVC compilation of the caller, Windows loading, exception unwinding and speed on Windows still need a Windows machine.

## Verify offline

Start at the project root with Python 3.11 or newer and GNU patch. These checks reconstruct both patches, check content hashes and verify the stored test results.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/windows"
python3 -BS "$p/verify.py"
python3 -BS "$p/graphs/check.py"
(cd "$p" && sha256sum -c SHA256SUMS)
(cd "$p/graphs" && sha256sum -c SHA256SUMS)
```

## Build and run on Linux

Follow the [mask rebuild](../mask/README.md#verify-or-repeat) with `rows=1`. Keep the two clean parent builds at `$before`. Start with a new work directory on an executable filesystem with room for the temporary builds. Use the dependencies in the [direct test](probe/README.md) and the [paired study](../../windows-paired/README.md).

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/windows"
prior="$PWD/results/desktop/avx512/windows-paired"
old="$before"
work=$(mktemp -d)
s="$work/src"
mkdir "$s"
cp -a "$after"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$s/"
ln -s "$PWD/.deps" "$s/.deps"
gzip -dc "$p/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$p/verify.py" --source "$s"
for mode in OFF ON; do
    bash "$prior/cross.sh" "$work/$mode" "$s" "$mode"
    if [[ $mode == OFF ]]; then ninja -C "$work/$mode" -j1 fa512_external.obj; fi
    python3 -B "$prior/consumer.py" "$s" "$work/$mode" "$mode"
    python3 -B "$p/verify-consumer.py" "$s" "$work/$mode" "$mode"
done
d="$p/probe"
bash "$d/run.sh" "$s" "$work/direct" "$work/OFF/fa512_external.obj"
```

Continue with the [graph commands](graphs/graphs.md#repeat) in the same shell. The original [recorder](record.py) preserves the archived run’s source hashes, build logs and object identities. Rebuilt object hashes can depend on the toolchain and working directory.
