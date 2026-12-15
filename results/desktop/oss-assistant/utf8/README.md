# UTF-8 coverage for the SmolLM2 assistant

The assistant attempted a prediction at all 410 recorded positions in this six-prompt replay, recovering **98 positions** skipped by the [ASCII screen](../README.md). The original target, prompts and greedy outputs stayed fixed. The wider character set was tried after inspecting the first screen, so the examples are reused.

| Prompt | ASCII steps | UTF-8 steps | ASCII hits / offers | UTF-8 hits / offers |
| --- | ---: | ---: | ---: | ---: |
| database | 24 | 63 | 3/3 | 7/7 |
| merge | 95 | 95 | 6/15 | 6/15 |
| bread | 63 | 63 | 11/11 | 11/11 |
| weather | 63 | 63 | 13/13 | 13/13 |
| parity | 4 | 63 | 0/0 | 3/6 |
| words | 63 | 63 | 14/21 | 14/21 |

At all 312 shared positions, both runs matched on the target ID, assistant cache lengths, all recorded greedy draft IDs, top-two margins to six decimal places and translated proposal IDs. This comparison omits the timers. Steps count teacher-forced histories. Hits and offers follow the one-gap3 policy, which skips positions covered by earlier matches.

| Policy | ASCII hits / offers | UTF-8 hits / offers | ASCII calls | UTF-8 calls |
| --- | ---: | ---: | ---: | ---: |
| one-gap3 | 47/63 | 54/73 | 363 | 356 |
| one-all | 95/206 | 121/273 | 315 | 289 |
| three-gap3 | 71/83 | 81/96 | 339 | 329 |
| three-all | 151/406 | 190/549 | 259 | 220 |

The primary UTF-8 policy matched **54 of 73 offered IDs**. It would need 356 target calls after the prompt. The two screens ran at different times. Only the ASCII policy has the live grouped verification and warm timing evidence in the parent report. This follow-up measures proposal coverage and agreement with saved target decisions. It establishes no end-to-end speedup.

## Method

The assistant keeps committed bytes through a split Unicode character and waits for a complete prefix before retokenizing. A complete candidate must retain the original committed target IDs and round-trip to identical new bytes. Incomplete standalone assistant pieces end that rollout. Control or empty target pieces stop proposals on the request. No replacement characters, normalization or special token parsing are used. The small validator rejects overlong encodings, surrogates, values beyond U+10FFFF and most control characters. It accepts tabs, carriage returns and newlines. These raw prompts do not establish coverage across languages.

## Reproduce

From the repository root, run the following offline check with Python 3.11 or later.

~~~bash
python3 -BS results/desktop/oss-assistant/utf8/report_utf8.py --check
~~~

For a new model run, follow the [parent setup](../protocol.md) first. Use an empty build directory. The source generator copies the existing worker into a fresh location and substitutes only the byte handling.

~~~bash
set -eu
d=results/desktop/oss-assistant
b=build/oss-assistant-utf8
mkdir "$b"
python3 -BS "$d/utf8/stage.py" "$b/source"
c++ -std=c++17 "$d/utf8/check.cpp" -o "$b/check"
"$b/check"
bash "$b/source/build.sh" "$b/draft"
taskset -c 0,2,4 python3 -BuS "$d/screen.py" --control "$d/raw/control.json" --exe "$b/draft" --out "$b/screen.json"
python3 -BS "$d/utf8/report_utf8.py" --record "$b/screen.json"
~~~

| File | SHA-256 |
| --- | ---: |
| [Target](../raw/control.json) | 0229828c82a2dcee1cc1b0423f98a2542a726f9c0b8d93180121f569a4fb473f |
| [ASCII](../raw/screen.json) | 8b1a6a03afed3b4dd2ac4f145d675718811c4caa4b75a27f84cad43c0b510a45 |
| [UTF-8](screen.json) | 5344a50e85506a9d2ee2f448020e4bb22403eebe9670bce416ceba2ee25832b2 |
