# Sharing GPT-OSS 20B expert reads across three CPU workers

[Method](README.md) · [Source and program hashes](launch.sha256) · [Full statistics](captures.json)

Both arms issue reads for the experts chosen by the current layer. A uses worker zero. B lets the other two workers handle some of the same page checks and read requests. The table counts B’s qualifying layer routes and their windows across all launches and requests. Helper windows count those handled by the other two workers, including checks of pages already resident.

| Case | Transcript | Pairs | FP32 scores per arm | Cooperative routes | Windows | Helper windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [smoke](raw/team106-smoke.json.gz) | [Log](raw/team106-smoke.log.gz) | 1 | — | 46 | 7,284 | 4,898 |
| [full](raw/team106-full.json.gz) | [Log](raw/team106-full.log.gz) | 1 | 91,696,128 | 59 | 8,823 | 5,742 |
| [decode](raw/team106-decode.json.gz) | [Log](raw/team106-decode.log.gz) | 1 | 3,217,408 | 0 | 0 | 0 |
| [code](raw/team106-code.json.gz) | [Log](raw/team106-code.log.gz) | 4 | — | 184 | 29,136 | 19,301 |
| [short](raw/team106-short.json.gz) | [Log](raw/team106-short.log.gz) | 4 | — | 128 | 18,408 | 12,271 |
| [tiny](raw/team106-tiny.json.gz) | [Log](raw/team106-tiny.log.gz) | 4 | — | 0 | 0 | 0 |

The score checks compare full vocabulary digests with the [earlier runs](../../down/live/summary.md). Server checks compare generated token IDs. The smoke and score checks are excluded from timing.

## Cold starts

The Linux model file starts with zero resident pages for every launch. Each interval runs from launch to the first token or completion of the eight-token response. Times are medians in seconds. Ratios divide A’s time by B’s time within a pair. The paired and order columns report median ratios. Combined divides the sum of A’s times by the sum of B’s. Above one favors B.

| Prompt | End point | A seconds | B seconds | Paired | B wins | A first | B first | Combined |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | First token | 3.503 | 4.059 | 0.854× | 1/4 | 1.112× | 0.733× | 0.873× |
| code | Completion | 4.551 | 5.093 | 0.871× | 1/4 | 1.113× | 0.790× | 0.920× |
| short | First token | 3.009 | 3.233 | 0.812× | 1/4 | 1.160× | 0.759× | 0.878× |
| short | Completion | 3.934 | 4.062 | 0.909× | 2/4 | 1.183× | 0.856× | 0.943× |
| tiny | First token | 1.078 | 1.413 | 0.845× | 1/4 | 1.574× | 0.836× | 1.224× |
| tiny | Completion | 2.842 | 3.213 | 0.948× | 2/4 | 1.245× | 0.948× | 1.085× |

## Requests on a running server

Request intervals exclude server setup and tokenization. Each server receives the same input twice with prompt reuse disabled. The repeat leaves the model pages under OS control. All ratios are paired medians.

| Prompt | Setup | First token | Completion | Repeat first token | Repeat completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 0.608× | 1.070× | 1.079× | 1.137× | 1.066× |
| short | 0.674× | 0.978× | 1.075× | 0.930× | 0.946× |
| tiny | 0.821× | 0.905× | 0.991× | 0.952× | 0.883× |

## Read volume and page faults

Read columns give the median GiB charged to each server through the first completion. The other columns report medians of paired differences, B minus A. Advice measures logical bytes of requested expert windows. Linux can merge or ignore hints.

| Prompt | A GiB | B GiB | Read Δ MiB | Major faults Δ | First advice Δ MiB | Repeat reads Δ MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 8.360 | 8.360 | +0.00 | +0.5 | +0.00 | +0.00 |
| short | 7.097 | 7.097 | +0.00 | -10.5 | +0.00 | +0.00 |
| tiny | 4.990 | 4.990 | +0.00 | -28.5 | +0.00 | +0.00 |
