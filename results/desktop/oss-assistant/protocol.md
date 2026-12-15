# Cross-tokenizer CPU drafting

This experiment pairs the mapped GPT-OSS 20B MXFP4 target with the 87.6 MiB SmolLM2 135M Instruct Q4_0 assistant. Their vocabularies contain 201,088 and 49,152 entries respectively. The assistant sees the prompt and only committed output. Its predicted text crosses between vocabularies through the two model tokenizers. GPT-OSS retains all decisions.

Different tokenizers are a known avenue for [universal assisted generation](https://huggingface.co/blog/universal_assisted_generation). This small Linux experiment tests a conservative ASCII bridge and keeps a full target verification record. It requires no trained adapter, next-token lookup table, application-specific grammar or network service. It does not change the desktop launcher or enable support for mismatched vocabularies in its ordinary draft path.

## Workloads and controls

The first two raw prompts come from the [desktop benchmark](../../../scripts/bench_desktop.py). Compare the prompt and completion digests with [the original mapped AVX-512 run](../avx512/fallback/gpt-oss-20b.json). These are the development cases. The remaining four prompts were specified before collecting target output. They include two prose continuations and two Python function bodies. All prompt strings, input IDs, generated IDs and fixed budgets are recorded in the target file.

The control is one fresh server with a single slot, three workers, no GPU layers, mapped weights, no draft, no prompt cache, greedy sampling and EOS ignored for the fixed lengths. Each request starts from its own prompt. All returned IDs must match the server delivery trace. Its elapsed times include HTTP and tokenization and are used only for cost estimates. Its full answers have no quality grading. In particular a raw prompt to a chat model can produce repetitive continuations.

## Isolating the assistant

For screening, the child opens the assistant and the GPT-OSS vocabulary. Its command line contains only the binary and model paths. A reset message carries the prompt IDs. A prediction message carries exactly one newly committed target ID. The parent waits for the reply before sending the next ID. The prompt, a completion of length G, and G−1 replies are recorded. Empty proposals and wrong guesses remain in the record.

The child retokenizes all committed bytes in the small vocabulary with special parsing disabled. It finds the longest token prefix shared with its previous draft cache, rolls back any changed ending and evaluates the missing suffix. Each greedily chosen draft token has a margin equal to the largest logit minus the runner-up. Every depth produces a complete candidate string up to that depth. After exploration, the child discards every tentative cache entry. The next request clears the entire draft cache.

To translate one candidate, append its bytes to the last committed GPT-OSS piece and tokenize that string using GPT-OSS. Try up to eight pieces of preceding context. The retokenized tail must retain the original committed ID sequence exactly. The new IDs must decode to exactly the proposed bytes. A bridge producing more than four additional target IDs is declined. An unsupported committed piece disables proposals for the rest of that request. This conservative rule covers ASCII text, tabs and line endings. Non-ASCII text, byte fragments, control IDs and chatbot formatting need separate evaluation.

Four policies are set in [screen.py](screen.py). The primary policy is one-gap3. It asks for one assistant token and requires a margin of at least 3 before offering at most one GPT-OSS token. The other three policies remove the margin requirement, allow up to three steps, or do both. Longer policies stop at the first insufficient margin and retain the deepest compatible candidate so far. The full experiment keeps these controls visible regardless of their results.

At each anchor, retain enough output budget for one target continuation after the proposed prefix. Match proposed IDs sequentially against target IDs. A miss ends the accepted prefix immediately. An anchor with H matches advances H+1 positions, including the final target correction or continuation. There is no proposal on the last possible singleton. The screening log still records the assistant's prediction there.

### Cost interpretation

Let N be the number of baseline singleton calls, H the number of accepted tokens, O the total number offered, A the measured teacher-forced assistant cost and T the observed server prediction time divided by N. An illustrative model of a grouped call with J proposals costs T plus J times a marginal cost. The maximum marginal cost per offer as a fraction of T is

~~~text
(H − A / T) / O
~~~

For one-token proposals the ratio of two-column to one-column cost must fall below one plus this fraction to break even under the model. The teacher-forced proxy charges every anchor, including skipped positions and declined proposals. A one-token schedule uses elapsed time through the first assistant prediction. A three-token schedule charges the whole exploration. The standalone screen includes instrumentation and handles cache catch-up differently from a live driver. This is a sensitivity calculation. A measured speed claim requires the separate integrated comparison.

## Integrated proof

The live driver reads a prompt, an output count and a mode. It receives no expected outputs and no proposal transcript. It loads one mapped GPT-OSS and the small assistant and shares one strict three-worker pool between them. Both contexts have room for 1,024 positions. These short checks stay within 128 prompt-plus-output IDs. The driver greedily scans every finite score, masking end-of-generation IDs and model-suppressed tokens as in the control.

* D generates directly, one target step at a time.
* S generates each proposal from the actual delivered prefix and evaluates its anchor and all proposed IDs as individual target calls. It evaluates wrong-history columns too.
* G constructs the same proposals online and verifies the anchor plus proposals together with ordered verification enabled.

All three use the last prompt output to select the first token. The candidate modes append only target winners up to and including the first correction or final continuation. They remove rejected KV entries and verify the resulting position. Their next assistant update uses the committed prefix. A hit can therefore require multiple new draft inputs on the next call.

The proof compares each delivered ID with the server and each full 201,088-element FP32 vector at a committed output with D, including the prompt's final output. S and G must agree byte-for-byte by SHA-256 on every row, including those following an incorrect proposal. All three use the same local CPU backend. The independent control from [the mapped layout study](../mxfp4-mapped/README.md) checks other workloads against upstream. This study makes no claim of upstream score equivalence for new prompts.

The verifier also reconstructs each selected proposal from the earlier teacher-forced log, checks all accepted-prefix lengths, validates the ordered verification batch trace and enforces CPU dispatch markers. The child never receives this reference. The raw file is retained before validation. An inconsistent complete run is a rejected diagnostic and cannot authorize a timing run. A child crash may leave only its process log.

## Timing

Timing requires the exact proof file, executable, prompts, assistant log, policy and model identities. A fresh process uses both models in both arms. It performs a full warm-up for D and G, then D followed by G on each prompt, then G followed by D. Caches reset per request. Each response repeats all ID, acceptance and proposal checks. Score hashing and per-batch tracing are disabled for timings. Every winning ID and per-call duration remains in the log.

The integrated clock covers cache reset, prompt evaluation, all target and assistant work, greedy selection, checks and bookkeeping until generation ends. Input IDs arrive pretokenized. The timed interval excludes process setup, JSON formatting, IPC, HTTP and text streaming. Model setup includes initializing the mapped contexts but excludes future demand paging. Linux resident high-water marks describe the shared process. Both arms retain the assistant model. These measurements cannot establish separate standalone memory costs or cold-launch speedups.

## Reproduce

Use Linux x86-64, AVX-512 VNNI, a C++17 compiler, OpenSSL development headers, Python 3.11 or later, Bash and the [pinned CPU build](../../../scripts/build_desktop.sh). The default worker set is logical CPUs 0, 2 and 4. This is a single-machine study. Changing worker IDs requires a corresponding update to the recorded affinity checks.

From a fresh checkout at the repository root, first obtain both [pinned GGUFs](../../../scripts/fetch_desktop.py) and the b13171 build. Ensure that the build directory is build/linux. Run only one model command at a time. Each stage validates both model files it uses by SHA-256, which may affect file residency. Start with an empty output directory.

~~~bash
set -eu
scripts/build_desktop.sh
python3 scripts/fetch_desktop.py gpt-oss-20b
python3 scripts/fetch_desktop.py smollm2-135m-q4-0
d=results/desktop/oss-assistant
b=build/oss50-proposal
o=local-runs/oss-assistant
mkdir -p "$b" "$o"
bash "$d/build.sh" "$b/draft"
bash "$d/integrated.sh" "$b/verify"
run=(taskset -c 0,2,4 python3 -BuS)
"${run[@]}" "$d/capture.py" --out "$o/control.json"
"${run[@]}" "$d/screen.py" --control "$o/control.json" --out "$o/screen.json"
inputs=(--control "$o/control.json" --draft "$o/screen.json")
"${run[@]}" "$d/integrated.py" "${inputs[@]}" --out "$o/proof.json"
"${run[@]}" "$d/integrated.py" "${inputs[@]}" --time-after "$o/proof.json" --out "$o/time.json"
~~~

Use a fresh output filename for a repeat or a retry. To reduce the cost of a diagnostic, pass the same scope to both proof and timing. The dev scope uses only the two public benchmark cases. The held scope uses the four new prompts. A separate small pilot is available by omitting the control argument for the assistant screen and integrated driver. It reads the [published 32-output run](../mxfp4-mapped/raw/oss49-time-32-v3.json), which is outside the six-prompt set. The pilot cannot authorize testing another set of prompts.
