# Qwen4 on two long, predictable answers

On the 80-row port map, all three CPU variants finished sooner than ordinary RTX 4090 decoding in each of three trials. The 511-token version took **5.248 s** overall against **6.073 s** on CUDA, a **1.16×** ratio of medians. Every proposed token matched the target. On the survey edit, the GPU won all three trials against every CPU variant. The survey has a much longer input, where CUDA starts delivering the answer sooner.

These are application timings. Both servers used the same Q4_K_M model with greedy decoding and no prompt reuse. The CPU proposed text by copying and substituting, or by continuing first or second differences in numbered fields. It checked the predictions in groups on the target model. CUDA ran the release server with ordinary greedy decoding. No equivalent predictor was enabled on the GPU. Each engine ran as a separate group, so the comparison can include run-order effects.

All 24 answers matched the direct [CPU control](wide-pilot/qwen4-cpu.json) in visible text and stop reason. All 18 CPU proposal runs also matched that control's complete delivered token IDs. The CUDA chat logs contain text and counts only. The checker compares the answer with a reference generated independently of the drafter.

Times below are medians over three warm requests. Gap is the median of each request’s longest pause between chunks after first output. The last column counts accepted proposals per request. The [measurements](wide-tuned/) retain the individual pauses and verification batch sizes.

| Task | Engine | In → out | First s | Visible s | Longest gap ms | Decode tokens/s | End s | End range s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| port-map | cpu-extrapolate-255 | 152 → 880 | 0.779 | 0.779 | 1371.2 | 186.21 | 5.565 | 5.409–5.585 | 873/873 |
| port-map | cpu-extrapolate-511 | 152 → 880 | 0.780 | 0.780 | 2415.7 | 200.62 | 5.248 | 5.036–5.586 | 875/875 |
| port-map | cpu-extrapolate-quad-511 | 152 → 880 | 0.821 | 0.821 | 2396.6 | 192.40 | 5.401 | 5.266–5.476 | 875/875 |
| port-map | cuda | 152 → 880 | 0.062 | 0.062 | 21.4 | 146.22 | 6.073 | 5.978–6.083 | — |
| return-visit | cpu-extrapolate-255 | 745 → 689 | 3.072 | 3.072 | 1302.3 | 182.04 | 6.861 | 6.502–8.038 | 683/683 |
| return-visit | cpu-extrapolate-511 | 745 → 689 | 3.006 | 3.006 | 2421.1 | 195.53 | 6.534 | 6.348–8.152 | 684/684 |
| return-visit | cpu-extrapolate-quad-511 | 745 → 689 | 3.060 | 3.060 | 2531.1 | 186.45 | 6.692 | 6.687–8.035 | 684/684 |
| return-visit | cuda | 745 → 689 | 0.102 | 0.102 | 21.2 | 145.94 | 4.816 | 4.816–4.854 | — |

The shorter CPU window reduced the longest pause from about 2.42 s to 1.37 s on the port map. CUDA's longest pause was 21 ms. Quad uses the four-input fitted vocabulary test with exact rescoring. It added work in this trial.

## Reproduce

After preparing Qwen4 and its fitted three-bit vocabulary, run this from the repository root in PowerShell. The child process uses the [recorded operator settings](wide-tuned/settings.json). The provisional combination was selected in advance from earlier timings.

```powershell
Get-Content -Raw results/desktop/wide-tuned/settings.json | ConvertFrom-Json -AsHashtable | ForEach-Object {
    foreach ($setting in $_.GetEnumerator()) { Set-Item -Path ('Env:' + $setting.Key) -Value $setting.Value }
}
.venv-win/Scripts/python.exe scripts/bench_rewrite.py qwen4 --wide --steps 1536 --engines cpu-extrapolate-511 cpu-extrapolate-255 cpu-extrapolate-quad-511 cuda --trials 3 --out local-runs/wide-reproduction
```

The [benchmark](../../scripts/bench_rewrite.py) defines both inputs and checks correctness. Add the engine `cpu` to collect a direct control for each trial.
