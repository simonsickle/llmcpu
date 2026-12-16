# Checking Windows prompt functions on Linux

[Driver](run.sh) · [Object comparison](objects.py) · [Numerical checks](probe.cpp) · [Register checks](registers.S)

The Windows build isolates AVX-512 in four functions that take only pointers and scalar arguments. This check compiles those functions for the Microsoft x64 ABI and calls the actual instructions from a Linux process. It covers arithmetic and calling conventions. Native Windows loading, unwinding and performance require separate tests.

The object checker uses the repository’s pinned Windows paired-attention reader with the four new symbol names. It requires one executable section and no text relocations. The compiler may emit the unused `_fltused` marker. GNU objcopy writes only the code to a relocatable ELF file. Before the first call, the checker compares the complete text bytes and all four entry offsets in the Windows object, ELF object and linked Linux executable. The original Windows file retains its metadata.

## Direct checks

| Operation | Inputs | Comparison |
| --- | --- | --- |
| Query times key | 1–64 query rows, 128 terms, 64 columns | 532,480 FP32 outputs |
| Attention times value | 1–64 query rows, 64 terms, 128 columns | 1,064,960 FP32 outputs |
| Key conversion and transpose | All 65,536 half encodings at 256, 274, 2,048 and 2,058 byte strides | 262,144 FP32 bit patterns, unchanged MXCSR |
| Mask classification | Each half encoding in each lane on two uniform backgrounds | 8,388,608 classifications |
| Strided masks | Both ends of guarded memory at four strides, 1–64 rows | 5,120 uniform and mixed cases |

The scalar products start from each original accumulator and use one `std::fma` per coordinate in ascending order. The 512 calls cover zero and nonzero seeds, shifted buffers, signed zeros and a cancellation case where rounding the product before addition would discard the residual. Product inputs are finite. Input pages are read-only during each product and transpose. Output canaries and inaccessible pages cover the boundaries.

The integer half converter preserves the sign and NaN payload and quiets signaling NaNs. The mask checker distinguishes positive and negative zero and accepts a fully hidden tile only for exact negative infinities. It also checks transitions between halves of the same row and changes at the last position.

A small assembly harness calls each entry again with the 32-byte Windows home space. It checks the low 128 bits of XMM6 through XMM15 and the full widths of RSI, RDI, RBP, RBX and R12 through R15.

## Run

Use the repository root and an x86-64 Linux CPU with AVX-512 F, BW, DQ, VL and VNNI, FMA and F16C. The driver expects the Zig 0.15.2 Python package, GCC, GNU binutils and an executable temporary filesystem. Set `s` to the source export with the Windows prompt change and `d` to this directory.

~~~bash
set -euo pipefail
work=$(mktemp -d)
bash "$d/run.sh" "$s" "$work/direct"
(cd "$work/direct" && sha256sum -c receipts.sha256)
sha256sum -c "$work/direct/inputs.sha256"
~~~

For an independent CMake object comparison, set `object` to that build’s `fa512_external.obj` and use the same shell.

~~~bash
python3 -BS "$d/objects.py" "$work/direct/external.obj" "$work/direct/external.o" \
    --caller "$work/direct/probe" --reference "$object"
~~~

The driver also accepts the CMake object as its third argument. A Linux toolchain that cannot assemble the register harness can use `WIN_PROBE_REGISTERS=0` with a fresh output directory for the numerical checks alone. That mode explicitly skips the register checks.
