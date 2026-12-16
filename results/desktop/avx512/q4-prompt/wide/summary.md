# Prompt processing with a 16×8 Q4_K tile

[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Native checks](native.log)

A uses the existing kernel. B requests the transposed 16×8 tile. The two settings must match on every checked score and generated token within each CPU path. Counts cover one setting and include the warm-up. The extra 8- and 16-token probes repeat a subset of the automatic check and are excluded from these totals.

| Model | CPU selection | Console | Requests | Input IDs | Output IDs | FP32 scores | B marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/fold141-q2-check.json.gz) | [Log](raw/fold141-q2-check.log.gz) | 13 | 2,527 | 50 | 7,596,800 | 1 |
| qwen2.5-1.5b | [AVX2](raw/fold141-q2-avx2.json.gz) | [Log](raw/fold141-q2-avx2.log.gz) | 5 | 724 | 18 | 2,734,848 | 0 |
| qwen3-4b | [Automatic](raw/fold141-q3-check.json.gz) | [Log](raw/fold141-q3-check.log.gz) | 13 | 2,506 | 50 | 7,596,800 | 1 |
| qwen3-4b | [AVX2](raw/fold141-q3-avx2.json.gz) | [Log](raw/fold141-q3-avx2.log.gz) | 5 | 703 | 18 | 2,734,848 | 0 |
