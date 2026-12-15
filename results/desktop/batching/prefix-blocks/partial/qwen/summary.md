# Guarded Qwen3 0.6B final-chunk results

Evaluated IDs count actual prompt positions processed over the sequence. A hit here means a request that earned extra credit over complete blocks. EOS counts and FP32 values refer to the fresh arm. A row digest covers all 151,936 scores before sampling.

| Profile | Dispatch | Requests | Fresh | Blocks | Partial | Extra IDs reused | Hits | EOS | Outputs | FP32 values | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [quick](raw/qpartial66-quick.json.gz) | AVX-512 VNNI | 12 | 1,730 | 1,474 | 1,170 | 304 | 7 | 0 | 36 | 5,469,696 | [Pass](raw/qpartial66-quick.log) |
| [edges](raw/qpartial66-edges.json.gz) | AVX-512 VNNI | 31 | 5,718 | 3,926 | 2,646 | 1,280 | 19 | 0 | 93 | 14,130,048 | [Pass](raw/qpartial66-edges.log) |
| [directory](raw/qpartial66-directory.json.gz) | AVX-512 VNNI | 8 | 8,708 | 1,540 | 1,540 | 0 | 0 | 0 | 64 | 9,723,904 | [Pass](raw/qpartial66-directory.log) |
| [raw](raw/qpartial66-raw.json.gz) | AVX-512 VNNI | 8 | 3,792 | 2,256 | 1,344 | 912 | 6 | 0 | 64 | 9,723,904 | [Pass](raw/qpartial66-raw.log) |
| [chat](raw/qpartial66-chat.json.gz) | AVX-512 VNNI | 8 | 3,888 | 2,352 | 1,424 | 928 | 6 | 8 | 40 | 6,077,440 | [Pass](raw/qpartial66-chat.log) |
| [edges](raw/qpartial66-edges-avx2.json.gz) | AVX2 | 31 | 5,718 | 3,926 | 2,646 | 1,280 | 19 | 0 | 93 | 14,130,048 | [Pass](raw/qpartial66-edges-avx2.log) |
| [raw](raw/qpartial66-raw-avx2.json.gz) | AVX2 | 8 | 3,792 | 2,256 | 1,344 | 912 | 6 | 0 | 64 | 9,723,904 | [Pass](raw/qpartial66-raw-avx2.log) |
| [chat](raw/qpartial66-chat-avx2.json.gz) | AVX2 | 8 | 3,888 | 2,352 | 1,424 | 928 | 6 | 8 | 40 | 6,077,440 | [Pass](raw/qpartial66-chat-avx2.log) |
| [fields](raw/qpartial66-fields.json.gz) | AVX-512 VNNI | 8 | 3,928 | 1,368 | 1,176 | 192 | 6 | 8 | 37 | 5,621,632 | [Pass](raw/qpartial66-fields.log) |
| [fields](raw/qpartial66-fields-avx2.json.gz) | AVX2 | 8 | 3,928 | 1,368 | 1,176 | 192 | 6 | 8 | 37 | 5,621,632 | [Pass](raw/qpartial66-fields-avx2.log) |

## Exact answers on the eight natural questions

Each cell shows exact visible answers, answers matching after trimming surrounding whitespace, and EOS stops. These are three separate counts out of eight requests.

| Profile | Dispatch | Fresh | Blocks | Partial |
|---|---|---:|---:|---:|
| chat | AVX-512 VNNI | 2 / 2 / 8 | 2 / 2 / 8 | 2 / 2 / 8 |
| chat | AVX2 | 2 / 2 / 8 | 2 / 2 / 8 | 2 / 2 / 8 |
| fields | AVX-512 VNNI | 2 / 2 / 8 | 2 / 2 / 8 | 2 / 2 / 8 |
| fields | AVX2 | 2 / 2 / 8 | 2 / 2 / 8 | 2 / 2 / 8 |
| raw | AVX-512 VNNI | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| raw | AVX2 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
