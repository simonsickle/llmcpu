# AVX-512 MXFP4 panel checks

[Protocol](README.md) · [Native build](build.json) · [Native logs](native.json.gz) · [Sweep records](captures.json)

Both assembly paths reproduced the GGML row dot in 224 guarded cases. There were **52,416 FP32 comparisons** across the two paths, with 26,208 per path. Six software controls kept the compact kernel off. Zig assembled a Windows x64 object. Runtime checks used Linux only.

This record contains correctness checks only. It gives no timing result.
