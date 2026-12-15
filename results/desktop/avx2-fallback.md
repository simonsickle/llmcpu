# Does the desktop runtime need AVX-VNNI?

All 12 fixed-length tasks completed under both fallback modes. The two modes reproduced every output ID from a direct run with AVX-VNNI enabled. The tests cover **one physical i9-13900K**. They do not measure an older Intel chip or an AMD processor.

| Model and raw checks | Direct AVX2 matches | Low-latency AVX2 matches | Accepted / proposed |
|---|---:|---:|---:|
| [Qwen4 35B A3B](avx2-fallback/qwen4.json) | 320/320 | 320/320 | 255/286 |
| [Inkling 2 Mini](avx2-fallback/inkling2.json) | 320/320 | 320/320 | 265/319 |
| [Qwen3.8 27B](avx2-fallback/qwen38.json) | 320/320 | 320/320 | 265/329 |

Each row combines a log prompt (64 tokens), code completion (96), copy (48) and rename (112). The [test](../../scripts/check_desktop_avx2.py) compares input and output counts and SHA-256 hashes at temperature zero with EOS ignored. All three configurations used the generic eight-worker schedule without affinity masks or a second, larger worker pool. The low-latency run requested the available optional tables and hybrid proposals. A requested optimization may fall back to the ordinary operator on this path.

The [isolated build](../../src/desktop/CMakeLists.txt) reports AVX-VNNI as unavailable to the dispatcher. Each handwritten VNNI dot product in the test object is replaced with an illegal-instruction trap. The build script checks the disassembly, and the inference test checks for upstream quantized kernel dispatch. This caught a call to a VNNI-only product in the native self-test. The test now runs that product only when supported. The regular build still checks all 65,280 signed byte pairs.

The experiment checks dispatch and greedy IDs. It cannot simulate another processor's memory bandwidth, cache layout, OS scheduling or instruction timing. For a new Windows desktop, start with the [CPU feature check](../../DESKTOP.md#windows-setup). To repeat the experiment with all three models already installed, run

```powershell
.\scripts\build_desktop.ps1 -Offline
.\scripts\build_desktop.ps1 -Offline -TestAvx2
.\.venv-win\Scripts\python.exe scripts\check_desktop_avx2.py qwen4 inkling2 qwen38
```
