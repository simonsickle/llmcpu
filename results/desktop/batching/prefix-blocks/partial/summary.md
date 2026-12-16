# Aligned partial-prefix controls

A score row covers the complete pre-sampling FP32 vocabulary. The same-history column counts changed rows among positions up to and including the first changed token of each request. The ID and text columns compare the complete streams, including any later differences after histories diverge.

| Model | ISA | Test | Outcome | Captures |
|---|---|---|---|---|
| granite-moe | AVX-512 VNNI | directory | Reject | [JSON](raw/partial64-directory-granite-moe.json.gz) · [Console](raw/partial64-directory-granite-moe.log) |
| qwen3-0.6b | AVX-512 VNNI | directory | Controls only | [JSON](raw/partial64-directory-qwen3-0.6b.json.gz) · [Console](raw/partial64-directory-qwen3-0.6b.log) |
| granite-moe | AVX-512 VNNI | edges | Reject | [JSON](raw/partial64-edges-granite-moe.json.gz) · [Console](raw/partial64-edges-granite-moe.log) |
| qwen3-0.6b | AVX-512 VNNI | edges | Pass | [JSON](raw/partial64-edges-qwen3-0.6b.json.gz) · [Console](raw/partial64-edges-qwen3-0.6b.log) |
| qwen3-0.6b | AVX2 | edges | Pass | [JSON](raw/partial64-edges-qwen3-0.6b-avx2.json.gz) · [Console](raw/partial64-edges-qwen3-0.6b-avx2.log) |
| granite-moe | AVX-512 VNNI | quick | Reject | [JSON](raw/partial64-quick-granite-moe.json.gz) · [Console](raw/partial64-quick-granite-moe.log) |
| qwen3-0.6b | AVX-512 VNNI | quick | Pass | [JSON](raw/partial64-quick-qwen3-0.6b.json.gz) · [Console](raw/partial64-quick-qwen3-0.6b.log) |

## granite-moe · AVX-512 VNNI · directory

Each score row hashes 49,155 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 3 | 0/24 | 0/24 | 0/24 | 0/3 |
| Complete blocks | 1 | 0/8 | 0/8 | 0/8 | 0/1 |
| At least 64 queries | 1 | 8/8 | 8/8 | 0/8 | 0/1 |
| Outside proposed rule | 1 | 8/8 | 3/3 | 6/8 | 1/1 |

## qwen3-0.6b · AVX-512 VNNI · directory

Each score row hashes 151,936 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 3 | 0/24 | 0/24 | 0/24 | 0/3 |
| Complete blocks | 1 | 0/8 | 0/8 | 0/8 | 0/1 |
| Outside proposed rule | 2 | 16/16 | 16/16 | 0/16 | 0/2 |

## granite-moe · AVX-512 VNNI · edges

Each score row hashes 49,155 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 8 | 0/24 | 0/24 | 0/24 | 0/8 |
| Below 64 queries | 8 | 24/24 | 22/22 | 3/24 | 1/8 |
| At least 64 queries | 11 | 33/33 | 33/33 | 0/33 | 0/11 |
| Outside proposed rule | 4 | 12/12 | 11/11 | 3/12 | 2/4 |

## qwen3-0.6b · AVX-512 VNNI · edges

Each score row hashes 151,936 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 8 | 0/24 | 0/24 | 0/24 | 0/8 |
| Below 64 queries | 8 | 0/24 | 0/24 | 0/24 | 0/8 |
| At least 64 queries | 11 | 0/33 | 0/33 | 0/33 | 0/11 |
| Outside proposed rule | 4 | 9/12 | 9/12 | 1/12 | 1/4 |

## qwen3-0.6b · AVX2 · edges

Each score row hashes 151,936 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 8 | 0/24 | 0/24 | 0/24 | 0/8 |
| Below 64 queries | 8 | 0/24 | 0/24 | 0/24 | 0/8 |
| At least 64 queries | 11 | 0/33 | 0/33 | 0/33 | 0/11 |
| Outside proposed rule | 4 | 9/12 | 9/12 | 1/12 | 1/4 |

## granite-moe · AVX-512 VNNI · quick

Each score row hashes 49,155 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 4 | 0/12 | 0/12 | 0/12 | 0/4 |
| Below 64 queries | 2 | 6/6 | 6/6 | 0/6 | 0/2 |
| At least 64 queries | 5 | 15/15 | 13/13 | 3/15 | 1/5 |
| Outside proposed rule | 1 | 3/3 | 3/3 | 0/3 | 0/1 |

## qwen3-0.6b · AVX-512 VNNI · quick

Each score row hashes 151,936 FP32 values.

| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|
| Uncached | 4 | 0/12 | 0/12 | 0/12 | 0/4 |
| Below 64 queries | 2 | 0/6 | 0/6 | 0/6 | 0/2 |
| At least 64 queries | 5 | 0/15 | 0/15 | 0/15 | 0/5 |
| Outside proposed rule | 1 | 3/3 | 3/3 | 0/3 | 0/1 |
