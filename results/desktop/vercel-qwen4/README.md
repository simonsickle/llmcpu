# Qwen4 35B A3B on Vercel Sandbox

On 15 December 2026, 12 workers generated **15.63 tokens/s** with mapped Q4_K_M weights. All three runs produced the same 128 tokens. The fastest single trial reached 18.05 tokens/s. Repacking with tuned operators reached a median of 15.81 tokens/s, but the output first differed at token 28. This comparison changes two settings, so it cannot isolate the effect of repacking.

The [Linux VM](machine.txt) reported 32 vCPUs across 16 Intel Xeon cores at 2.90 GHz, with two hardware threads per core and 64 GiB RAM. The CPU runtime detected AVX-512 VNNI. See the [kernel checks](checks.txt) and [model SHA-256 checks](verification.txt).

## Three trials of 128 output tokens

Each row links to the raw timings and token IDs. Rates and times are medians. Decode excludes prompt processing. Request throughput divides 128 by the elapsed seconds from sending the request to stream completion. Both exclude server setup.

| Configuration | Workers | Prompt tok/s | Decode tok/s | Request tok/s | First token ms | Setup s | Matches direct |
|---|---:|---:|---:|---:|---:|---:|---|
| [Mapped direct](direct.json) | 12 | 93.68 | 15.63 | 14.61 | 620 | 0.69 | Yes |
| [Mapped direct](t14.json) | 14 | 93.78 | 15.30 | 14.26 | 619 | 0.74 | Yes |
| [Mapped, low latency with hybrid drafting](hybrid.json) | 12 | 62.38 | 6.37 | 6.13 | 931 | 0.88 | Yes |
| [Repacked, tuned operators](repack.json) | 12 | 97.09 | 15.81 | 14.83 | 598 | 2.47 | No |

## Initial thread sweep

Each run generated 64 tokens once with mapped weights. All outputs matched the first 64 tokens of the 12-worker direct run. These short trials guided the choice of worker counts. They do not establish an optimum for other prompts or hosts.

| Workers | Decode tok/s |
|---:|---:|
| [8](t8.json) | 13.62 |
| [10](t10.json) | 14.50 |
| [12](t12.json) | 15.52 |
| [16](t16.json) | 10.11 |
| [32](t32.json) | 4.67 |

## Reproduce the run

Save [benchmark.sh](benchmark.sh) outside the checkout. On a fresh Ubuntu VM, check the CPU pairs with `lscpu -p=CPU,CORE`. The masks assume adjacent CPU numbers share a core. Run these commands from the directory that contains the script.

```sh
sudo apt-get update
sudo apt-get install -y g++ make ninja-build cmake git curl python3
git clone https://github.com/simonsickle/llmcpu.git
cd llmcpu
git checkout b4a94f303d04ae6500af0ec9cd2017fae582098caf0299ce87d83aaac171f9c3
JOBS=30 bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py qwen4 qwen4-mtp
bash ../benchmark.sh
```

The script writes JSON to `results-q4/`. Each configuration starts a new server with a 2,048-token context and runs a four-token warm-up. Each trial processes the same 58-token PostgreSQL prompt without prompt cache reuse. Generation uses greedy decoding and ignores EOS. The OS can cache model files between runs. These results cover one request at a time on one VM.
