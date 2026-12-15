# Complete 256-token blocks on the production CPU server

All comparisons use one slot, mapped weights and three workers. Each Blocks run matched fresh prefill on every output ID, text digest and full FP32 score-row digest. Each row covers the entire vocabulary. Automatic is the ordinary prefix cache. Its changes are relative to fresh prefill. The same-prefix subset includes the first changed ID.

Only time records contribute elapsed times. [Protocol and limitations](README.md).

## qwen3-0.6b · 151,936 scores per output

| Proof | Requests | IDs | FP32 values per arm | Blocks reused / later input | Automatic reused | Changed score rows | Same prefix | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [directory](raw/reuse51-directory_qwen3-0.6b.json.gz) | 8 | 64 | 9,723,904 | 7,168 / 7,619 | 7,574 | 56 | 56 | 0 | 0 |
| [edges](raw/reuse51-edges_qwen3-0.6b.json.gz) | 14 | 42 | 6,381,312 | 4,352 / 6,499 | 5,982 | 39 | 39 | 0 | 0 |
| [avx2](raw/reuse51-avx2_qwen3-0.6b.json.gz) | 8 | 64 | 9,723,904 | 7,168 / 7,619 | 7,574 | 56 | 56 | 0 | 0 |

[Four timing pairs](raw/reuse51-time_qwen3-0.6b.json.gz) covered eight requests per launch, including the uncached first request. The median fresh / Blocks wall-time ratio was **3.892×**. Blocks finished sooner in 4 of 4 pairs.

### Paired timings

Report SHA-256 is `0d881860b62cb0a2533eed29e48a3d812fcd42d894292142f71e9d31173cbc39`. Each pair uses two new servers.

| Phase | Fresh s | Blocks s | Ratio (wins) | Fresh first | Blocks first | Four launches (wins) | Saved s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequence wall | 38.231 | 9.564 | 3.892× (4/4) | 4.101× | 3.759× | 3.916× (2/2) | +28.043 |
| Later requests | 32.686 | 4.834 | 6.691× (4/4) | 7.185× | 6.110× | 6.584× (2/2) | +27.611 |
| Later first tokens | 31.076 | 3.275 | 9.365× (4/4) | 10.096× | 8.541× | 9.226× (2/2) | +27.745 |
| Later server prompts | 31.056 | 3.261 | 9.399× (4/4) | 10.131× | 8.580× | 9.264× (2/2) | +27.741 |
| Later generation | 1.648 | 1.558 | 1.073× (2/4) | 1.182× | 0.926× | 1.042× (1/2) | +0.102 |
| First request | 5.189 | 4.729 | 1.091× (3/4) | 1.139× | 1.091× | 1.113× (2/2) | +0.432 |
| Server setup | 0.335 | 0.396 | 0.787× (1/4) | 0.787× | 1.520× | 0.939× (1/2) | -0.090 |


## granite-moe · 49,155 scores per output

| Proof | Requests | IDs | FP32 values per arm | Blocks reused / later input | Automatic reused | Changed score rows | Same prefix | Changed IDs | Changed texts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [directory](raw/reuse51-directory_granite-moe.json.gz) | 8 | 64 | 3,145,920 | 7,168 / 8,321 | 8,260 | 56 | 38 | 22 | 5 |
| [edges](raw/reuse51-edges_granite-moe.json.gz) | 14 | 42 | 2,064,510 | 4,352 / 6,499 | 5,983 | 39 | 39 | 0 | 0 |
| [avx2](raw/reuse51-avx2_granite-moe.json.gz) | 8 | 64 | 3,145,920 | 7,168 / 8,321 | 8,260 | 56 | 38 | 22 | 5 |

[Four timing pairs](raw/reuse51-time_granite-moe.json.gz) covered eight requests per launch, including the uncached first request. The median fresh / Blocks wall-time ratio was **2.913×**. Blocks finished sooner in 4 of 4 pairs.

### Paired timings

Report SHA-256 is `ee3c117a45db09064a5e5257cdf305ae8a61f3747ffcad68aa5ac5ce6fb1fbcc`. Each pair uses two new servers.

| Phase | Fresh s | Blocks s | Ratio (wins) | Fresh first | Blocks first | Four launches (wins) | Saved s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequence wall | 25.384 | 8.744 | 2.913× (4/4) | 2.817× | 2.913× | 2.858× (2/2) | +16.541 |
| Later requests | 21.927 | 5.320 | 4.150× (4/4) | 3.973× | 4.150× | 4.054× (2/2) | +16.561 |
| Later first tokens | 20.578 | 3.954 | 5.245× (4/4) | 5.025× | 5.245× | 5.126× (2/2) | +16.482 |
| Later server prompts | 20.543 | 3.932 | 5.267× (4/4) | 5.039× | 5.267× | 5.144× (2/2) | +16.475 |
| Later generation | 1.332 | 1.372 | 0.969× (2/4) | 0.961× | 0.969× | 0.964× (1/2) | -0.051 |
| First request | 3.445 | 3.424 | 0.990× (2/4) | 0.957× | 1.007× | 0.979× (0/2) | -0.038 |
| Server setup | 0.142 | 0.119 | 1.101× (2/4) | 1.064× | 1.264× | 1.079× (2/2) | +0.010 |
