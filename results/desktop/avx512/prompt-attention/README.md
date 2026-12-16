# AVX-512 in Qwen3 prompt attention

This candidate changes the two FP32 products inside llama.cpp b13171's [tiled attention loop](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ops.cpp#L9206-L9511). The pinned [simd_gemm implementation](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/simd-gemm.h) uses 256-bit lanes for both products in the portable x64 build. Query and key vectors have 128 coordinates. Each active tile combines up to 64 queries with 64 keys.

| Product | Initial accumulator | Per-output FMA order |
| --- | --- | --- |
| Scores | Zero from the original tile clear | Dimensions 0 through 127 |
| Weighted values | Previous accumulator after rescaling | Keys 0 through 63 |

The replacement runs six query rows and 64 columns together. Each 512-bit register holds 16 independent outputs. The four vectors of right-hand values serve all six rows. This uses 24 accumulators. The last group decomposes into blocks of four, two or one row. Existing buffers, conversion, transposition, mask semantics, scaling, maxima, softmax, tile traversal and worker scheduling stay in place. In particular the original softmax still sums eight-lane groups. Compiling the entire operator with AVX-512 enabled could change that sum.

## Cost

For a full 64 by 64 tile, each product takes 524,288 scalar FMAs. Widening the output dimension halves the combined count from 131,072 vector FMAs to 65,536. Covering 64 columns per block instead of 16 reduces left-hand broadcasts by a factor of four in the loop. These are source-level operation counts. Conversion and packing costs remain and a CPU may split a 512-bit instruction internally.

The original routine may divide a query tile at a worker boundary. It runs the products over all 64 rows regardless. For example, on a non-NUMA run with three workers and 16 heads, 256 query positions give 4,096 rows. Twelve chunks of up to 342 rows produce 75 query tiles. Each fully visible key tile then costs the old routine 4,800 rows of products. The new path computes just the 4,096 valid rows. Padded query rows never enter a valid row's reduction or output. Both paths skip a completely masked tile before either product.

## Scope

Request with `LLMCPU_FA512=1`. The implementation checks the existing AVX-512 and FP32 controls at runtime. It compiles on x86-64 Linux with GCC or Clang and a baseline AVX2, F16C and FMA build. The restricted, external-object and fast-math paths keep the original products. The first actual multiply logs `llmcpu tiled attention AVX-512` once per process when `LLMCPU_TRACE` is present.

The selector accepts one sequence with 16 or 32 FP32 query heads and eight FP16 KV heads, one through four workers, 64 or more query positions and a multiple of 64 cached positions up to 8,192. It requires the standard FP16 mask, ordinary positive scaling and no sinks, indices, bias or soft cap. The existing choice of prompt versus verification or decode attention stays in charge.

## Native comparisons

[Build and binary hashes](build.json) · [Two source files](release.patch.gz) · [Link and graph records](native.json.gz) · [Earlier clean builds](../../kv-wide/four/rebuild/README.md)

For each of two Linux builds the [driver](relink.py) recompiled the generated operator with the same flags and replaced that single archive member. It also linked a control identical to the original server. The regular build contains 52 static ZMM FMA instructions per product, including tail paths. The restricted attention object contains zero EVEX instructions.

A [probe](probe.cpp) runs one b13171 CPU attention graph per process. The [comparison](guard.py) checks the complete physical inputs and every output byte against the clean parent build. It covers query tails, strided tensors, masks, rescaling, 8,192 and 8,256 cache columns and disabled paths. The long boundary checks leave only the first and last key tiles visible. Neither comparison requires a model.

| Linux build | Graph pairs | Matching FP32 outputs | Graphs using wide products |
| --- | ---: | ---: | ---: |
| Regular | 36 | 5,658,624 | 8 |
| Restricted | 36 | 5,658,624 | 0 |

These counts test arithmetic, selection and fallback. End-to-end throughput depends on the model, the prompt length and the other operations.

## Verify offline

From the repository root with Python 3.11 or newer and GNU patch, run the following.

~~~bash
d=results/desktop/avx512/prompt-attention
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

The verifier applies the source patch, checks both control builds, the instruction reports, the library hashes and all graph records. It can also compare a reconstructed source tree using `--source`.

## Repeat on an AVX-512 VNNI Linux CPU

Complete the [clean builds](../../kv-wide/four/rebuild/README.md#repeat-the-two-builds) first. Keep `s` set to the export containing both builds. Use the same CMake, GCC and Ninja tools and the project root. Set `variant=pack` before this block for the [additional key transpose](pack/README.md). Both variants start from the same original build.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention"
study="$d"
pack=()
if [[ ${variant:-products} == pack ]]; then study="$d/pack"; pack=(--pack); fi
work=$(mktemp -d)
new="$work/src"
mkdir "$new"
cp -a "$s"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$new/"
ln -s "$PWD/.deps" "$new/.deps"
gzip -dc "$study/release.patch.gz" | patch -d "$new" -p1 --batch --forward -s -F0
python3 -BS "$study/verify.py" --source "$new"
obj=llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o
for b in linux desktop-avx2; do
    opt=OFF
    mode=wide
    flags=()
    if [[ $b == desktop-avx2 ]]; then opt=ON; mode=restricted; flags=(--restricted); fi
    out="$new/build/$b"
    cmake -S "$new/src/desktop" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$opt" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    ninja -C "$out" -j 1 "$obj"
    python3 -BS "$d/relink.py" "$s/build/$b" "$out" "$work/link-$mode" "${flags[@]}" "${pack[@]}"
    python3 -BS "$d/guard.py" run "$out" "$s/build/$b" "$work/guard-$mode" "$mode" "${pack[@]}"
    python3 -BS "$d/guard.py" audit --files "$work/guard-$mode/proof.json"
done
if [[ $study == "$d/pack" ]]; then
    bash "$study/pack.sh" "$new" "$new/build/linux" "$work/transpose"
fi
~~~
