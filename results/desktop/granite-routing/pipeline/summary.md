# Mapped Granite expert pipeline

[Method and rebuild](README.md) · [Source patch](v3/candidate.patch) · [Graph log](raw/guards/normal.log) · [Build log](raw/build.log)

The native guard compared **3,104,768 FP32 values** and **672,768 activation bytes**. It ran 112 synthetic graphs, including 48 complete fusions with 384 observed experts. It also checked 42 rejected inputs and ten disabled settings.

## Full vocabulary checks

Every continuation score matched the mapped upstream replay byte for byte in both arms. The [two-output control](measure/PREFIX.md) independently checks the prefix events and compares another 98,310 scores per arm. The table separates the primary continuation score counts from prefix and decode fusion events.

| Proof | CPU IDs | Prefix | Steps | Singleton FP32 per arm | Prefix calls | Decode calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [fused65v3-2-proof](raw/fused65v3-2-proof.json) | 0, 2 | 15 | 32 | 1,572,960 | 1 | 768 |
| [pilot](raw/pilot.json) | 0, 2 | 8 | 4 | 196,620 | 1 | 96 |

## Warm singleton graph clocks

Times are independent median milliseconds per singleton. Ratios divide prior time by candidate time within each process pair. A win requires a shorter candidate time.

| Timing | Prior ms | Fused ms | Median ratio | Wins | Prior first | Fused first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [fused65v3-2-time](raw/fused65v3-2-time.json) | 14.673 | 14.384 | 1.0870× | 8/12 | 1.0832× | 1.2124× |
