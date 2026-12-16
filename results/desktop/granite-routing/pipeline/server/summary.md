# Mapped Granite CPU server measurements

[Method](README.md) · [Capture digests](captures.json) · [Verifier](pack.py)

Each worker count passed three one-slot launches of five text requests each. The default, rows-only and fused arms matched the historical mapped reference on every output ID, answer digest and complete vocabulary row digest. Each arm also matched the independent upstream checker on the fixed inputs. A separate upstream replay covered every distinct continuation after the first output.

| Workers | Fixed scores per arm | HTTP scores per arm | Upstream continuation scores | Fused Q4_K layers | Fused Q6_K layers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [2](raw/2-proof.json.gz) | 22,414,680 | 9,437,760 | 6,144,375 | 2,244 | 2,057 |
| [4](raw/4-proof.json.gz) | 22,414,680 | 9,437,760 | 6,144,375 | 2,244 | 2,057 |
