# Running the 5,242-token question on three Linux builds

[Source revision](https://github.com/simonsickle/llmcpu/commit/4f3555ff9988346ee11cfda370c329fd2a7d3be08331f01be521f7b8f86da980) · [Source file hashes](source.sha256) · [Binary hashes](binaries.sha256) · [Command](article.py) · [Offline checks](verify.py)

Qwen3 0.6B Q8_0 read the [article](../../../../experts.md) and answered **50%** in four separate launches. Each command processed all 5,242 input tokens without a cache hit and stopped naturally after four generated tokens. The test used the mapped GGUF, three workers on Linux CPUs 0, 2 and 4, and an 8,192-token context on an AMD EPYC 9V74 guest.

| Launch | Prompt attention | Paired decoding | Profiled graphs |
| --- | --- | --- | ---: |
| [Normal preset](raw/preset.json) | AVX-512 products, key transpose and mask shortcut | Prefetch and extended range | 0 |
| [Both options enabled](raw/reductions.json) | Same, plus maximum and softmax | Prefetch and extended range | 0 |
| [Profiling executable](raw/profile.json) | Same, plus maximum and softmax | Prefetch and extended range | 24 |
| [AVX2-only executable](raw/restricted.json) | Original reductions | Off | 0 |

All four commands used `--tuned-ops`. The last three also requested `LLMCPU_FA512_MAX=1` and `LLMCPU_FA512_SOFTMAX=1`. The restricted build reported no AVX-512 or VNNI operations even with both variables set. The driver checked each executable before and after the test. For the last two launches it used a private copy of the same scripts with only the selected server at the ordinary launcher path.

These are functional checks. See the [separate score and timing study](../both/serve/summary.md) for the numerical comparison and elapsed times.

The [normal](raw/normal.log.gz) and [AVX2-only](raw/restricted.log.gz) Linux builds also passed the stock dispatch and kernel tests. The [Python suite](raw/python.log.gz) ran 411 tests and skipped one Windows registry case. Other logs cover [Windows assembly calls from Linux](raw/abi.log.gz), [slots](raw/slots.log.gz), [windows](raw/windows.log.gz), [prefix cut points](raw/limits.log.gz) and [dense model selection](raw/dense.log.gz).

## Verify the archive

Run from the repository root with Python 3.11 or newer. Use `--history` to compare all 352 source files with the measured commit in a checkout that has that revision.

~~~sh
d=results/desktop/avx512/prompt-attention/reductions/command
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
~~~

## Repeat on Linux

Start with the [desktop build](../../../../../../DESKTOP.md#linux-x86-64) at the recorded revision. Copy this directory outside the checkout before selecting that revision. Use a clean build with a 3-worker mask of `0x15` available, AVX-512 VNNI and no preferred `build/desktop` server. Point `d` at the retained directory. The script records the results under a fresh temporary directory and checks answer bytes, attention dispatch, profiling state and fallback. Executable hashes can depend on the compiler and source path.

~~~bash
set -euo pipefail
scripts/build_desktop.sh --offline --with-profile
scripts/build_desktop.sh --offline --test-avx2
python3 scripts/fetch_desktop.py qwen3-0.6b
run=$(mktemp -d)
git rev-parse HEAD >"$run/commit"
awk '{print $2}' "$d/binaries.sha256" | xargs sha256sum >"$run/binaries.sha256"
taskset -c 0,2,4 python3 -BS "$d/article.py" "$run"
~~~
