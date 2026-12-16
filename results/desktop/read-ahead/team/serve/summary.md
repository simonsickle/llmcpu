# Sharing GPT-OSS 20B expert reads across three CPU workers

[Method](README.md) · [Source and program hashes](launch.sha256) · [Full statistics](captures.json)

Both arms issue reads for the experts chosen by the current layer. A uses worker zero. B lets the other two workers handle some of the same page checks and read requests. The table counts B’s qualifying layer routes and their windows across all launches and requests. Helper windows count those handled by the other two workers, including checks of pages already resident.

| Case | Transcript | Pairs | FP32 scores per arm | Cooperative routes | Windows | Helper windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [smoke](raw/team106-smoke.json.gz) | [Log](raw/team106-smoke.log.gz) | 1 | — | 46 | 7,284 | 4,898 |
| [full](raw/team106-full.json.gz) | [Log](raw/team106-full.log.gz) | 1 | 91,696,128 | 59 | 8,823 | 5,742 |
| [decode](raw/team106-decode.json.gz) | [Log](raw/team106-decode.log.gz) | 1 | 3,217,408 | 0 | 0 | 0 |

The score checks compare full vocabulary digests with the [earlier runs](../../down/live/summary.md). Server checks compare generated token IDs. The smoke and score checks are excluded from timing.
