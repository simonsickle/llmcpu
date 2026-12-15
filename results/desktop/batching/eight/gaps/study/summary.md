# Fragmented CPU slots

## Full-vocabulary checks

Calls count executed graphs across the entire score trial, including reset probes. The three columns distinguish one slot, eight slots with the flag unset, and eight with it enabled. Gap widths count only graphs that actually used separated slot IDs. Graph counts alone cannot establish a speedup.

| Build | Model | Trial | ISA | FP32 values per arm | Solo | Default | Gaps | Gap widths | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|
| Stride pilot | granite-moe | [smoke](raw/gap62-stride-granite-smoke.json.gz) | default | 3,391,695 | 69 | 63 | 46 | 2, 3 | PASS |
| Stride pilot | granite-moe | [full](raw/gap62-stride-granite-full.json.gz) | default | 30,820,185 | 627 | 502 | 357 | 2, 3, 4 | PASS |
| Stride pilot | qwen3-0.6b | [smoke](raw/gap62-stride-q3-smoke.json.gz) | default | 10,483,584 | 69 | 64 | 46 | 2, 3 | PASS |
| Stride pilot | qwen3-0.6b | [full](raw/gap62-stride-q3-full.json.gz) | default | 95,263,872 | 627 | 502 | 350 | 2, 3, 4 | PASS |
| Rows pilot | granite-moe | [smoke](raw/gap62-rows-granite-smoke.json.gz) | default | 3,391,695 | 69 | 64 | 33 | 3 | PASS |
| Rows pilot | granite-moe | [full](raw/gap62-rows-granite-full.json.gz) | default | 30,820,185 | 627 | 505 | 272 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows pilot | qwen3-0.6b | [smoke](raw/gap62-rows-q3-smoke.json.gz) | default | 10,483,584 | 69 | 64 | 36 | 2, 3 | PASS |
| Rows pilot | qwen3-0.6b | [full](raw/gap62-rows-q3-full.json.gz) | default | 95,263,872 | 627 | 503 | 274 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | granite-moe | [smoke](raw/gap62-rows-granite-smoke-v3.json.gz) | default | 3,391,695 | 69 | 64 | 36 | 2, 3 | PASS |
| Rows v3 | granite-moe | [full](raw/gap62-rows-granite-full-v3.json.gz) | default | 30,820,185 | 627 | 506 | 273 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | granite-moe | [full](raw/gap62-rows-granite-full-v3-avx2.json.gz) | AVX2 | 30,820,185 | 627 | 501 | 275 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | qwen3-0.6b | [smoke](raw/gap62-rows-q3-smoke-v3.json.gz) | default | 10,483,584 | 69 | 64 | 36 | 2, 3 | PASS |
| Rows v3 | qwen3-0.6b | [full](raw/gap62-rows-q3-full-v3.json.gz) | default | 95,263,872 | 627 | 503 | 279 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | qwen3-0.6b | [full](raw/gap62-rows-q3-full-v3-avx2.json.gz) | AVX2 | 95,263,872 | 627 | 505 | 276 | 2, 3, 4, 5, 6, 7 | PASS |

One-slot token IDs and score traces matched across builds for each shared model, trial and ISA setting.

[Protocol and limitations](README.md) · [Capture records](captures.json)
