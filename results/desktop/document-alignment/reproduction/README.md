# Replaying the roster checks

Use a separate llmcpu source copy. The [launcher patch](launcher.patch) only enables the controlled experiment. It permits the two named dense Qwen aliases to pair a local document checkpoint with CPU schema drafts and separates cached state across kernel and launch settings. The [runner](../slot_scores.py) is restricted to the public synthetic input. Its reports include numeric IDs and hashes. Reusing this logging on private prompts could expose their contents.

## Inputs

The runner reads the [staff fixture](../staff.csv) as UTF-8. It joins the header and either 12 or 24 data rows with LF and no final newline. The document is embedded by the regular single-turn `local.user_turn` template. Each question substitutes Name, City, Team or Desk for `FIELD` in this exact text.

~~~text
Extract the FIELD column from the semicolon-separated staff directory. Return a JSON array of strings, one string per line. Skip the header. Keep the spelling and order of all rows. Return only the JSON.
~~~

The response schema is `{"type":"array","items":{"type":"string"}}`. Neither the desired values nor the required length appear in it. Sampling is greedy with natural stops and a 256-token limit. The CPU model uses mapped weights, context 2,048, one slot, three workers for both prompt and generation, mask `0x15` and up to 15 proposals per target check.

For the original boundary the helper tokenizes two marker questions and saves their common prefix. The aligned test truncates that prefix to the largest complete multiple of 128 IDs. The answer request still sends the entire document and real question. No stored token can come from the question or a generated response. Each mode starts a new server on each question. Only its checkpoint files can persist between launches. They are unencrypted and temporary.

## Builds

| File | Recorded SHA-256 |
|---|---|
| Qwen3 0.6B Q8_0 GGUF | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Original server, token trace only | `85df369757636bb1d66ec938396324f6f347bb1eed3a9604d8a5eefa2c817ecd` |
| Native server batch probe | `4b9ed4290036b9f5eb575ae6b0516a16c1a626872f1cd03f2d43da86cd166275` |
| Native plus context probe | `66773c18ee2e078b578e8d738472ea07b2d67d420460491b41c6b8fff32ca735` |

The older [wide40 source fingerprints](wide40.sha256) identify the initial token controls and the frozen Python benchmark modules. The [batch44 fingerprints](batch44.sha256) identify the native probe in the independent-prompts release, revision `df995fb`. Its single-slot launcher uses the same command settings. The [context patch](score-hook.patch) adds a second observation point in the private b13171 context implementation. The patched CMake file has SHA-256 `a984ce973bc730724c2cd3f6a10e9eea41d0df90526b00ff3a5734dd503366f5`. The binaries were Linux x86-64 builds. Compilers and build paths can change executable digests.

## Linux setup

Use Python 3.11 or later, CMake, Ninja, the pinned llama.cpp b13171 checkout at `88405c1afe4557e6e90e078650d94d61a3a568aa` in `.deps/llama.cpp`, and an existing verified Qwen3 GGUF under `models/`. These commands do not fetch weights. Start in this reproduction directory and set `SRC` to a clean copy of the native-probe source. The fingerprint check runs before the launcher is changed.

~~~bash
set -eu
R=$PWD/..
cd "$SRC"
sha256sum -c "$R/reproduction/batch44.sha256"
patch --batch --forward --fuzz=0 -p1 < "$R/reproduction/launcher.patch"
B=build/roster-native
test ! -e "$B"
cmake -S src/desktop -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" --target llama-server --parallel 3
out=local-runs/roster-replay
mkdir -p "$out"
probe=(taskset -c 0,2,4 python3 -Bu "$R/slot_scores.py" qwen3-0.6b)
"${probe[@]}" --binary "$B/bin/llama-server" --name --out "$out/name.json"
python3 -BS "$R/audit.py" "$out/name.json"
~~~

The native probe uses `LLMCPU_TEST_IDS=1` and `LLMCPU_TEST_SLOT_LOGITS=1`. It reads the full pre-sampling vocabulary vector for every requested output row. The server’s single-slot policy stays native. Every committed ID must map to the corresponding preceding output position. Unused proposal columns remain inspectable and cannot count as delivered output.

## Dual-probe and negative controls

Keep the working directory and shell variables above. The optional hook also records microbatch positions and widths, top two raw scores, input digests and complete output-row digests. It synchronizes the backend. Do not time these diagnostic binaries. The two observation points must agree on all answer rows, including skipped branches.

~~~bash
patch --batch --forward --fuzz=0 -p1 < "$R/reproduction/score-hook.patch"
C=build/roster-dual
test ! -e "$C"
cmake -S src/desktop -B "$C" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$C" --target llama-server --parallel 3
dual=("${probe[@]}" --binary "$C/bin/llama-server" --both)
"${dual[@]}" --name --out "$out/both-name.json"
python3 -BS "$R/audit.py" "$out/both-name.json"
~~~

Run the following cases separately. A completed negative control exits 1 after saving all the requested fields. A technical failure exits 2. The known negative controls must remain visible, including failures caused by incorrect answers despite perfect score parity.

| Case | Additional command |
|---|---|
| Original Name boundary and raw first decision | `"${dual[@]}" --study original --name --out "$out/baseline.json"` |
| All four 24-row questions with aligned prefixes | `"${dual[@]}" --out "$out/full.json"` |
| All four 12-row questions, dual instrumentation | `"${dual[@]}" --rows 12 --out "$out/both-short.json"` |
| All four 12-row questions, native replay | `"${probe[@]}" --binary "$B/bin/llama-server" --rows 12 --out "$out/short.json"` |
| All four original-boundary questions | `"${probe[@]}" --binary "$B/bin/llama-server" --study original --out "$out/original.json"` |
| Different cuts and explicit 256-token microbatch | `"${probe[@]}" --binary "$B/bin/llama-server" --study cuts --out "$out/cuts.json"` |
| Empty slot, RAM, just saved, restored and reset | `"${probe[@]}" --binary "$B/bin/llama-server" --study slots --out "$out/slots.json"` |

The [dual 12-row report](../runs/roster45-both-short.json) and [native replay](../runs/short-replay.json) agree on all 16 launches including the same Team error. The [comparison](../check_short.py) checks metadata, delivered IDs and every logical score row.

Use `python3 -BS "$R/audit.py" "$out/full.json"` to check any new result, replacing the last path as needed. The portable runner records logical views and optional context rows. The historical collector additionally retained per-decision indexes and pairwise summaries. The offline auditor reconstructs decisions independently and checks those extra records when present. The historical cut trial reused one observation when 128 and 256 gave exactly the same 256-token cut. The portable runner executes both labels.

The archive keeps the original measurements unchanged. A rebuilt run on another CPU can reproduce the methodology without reproducing every floating-point choice. Do not compare the later decisions after the first differing decision as if they had identical history.
