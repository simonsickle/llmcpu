# When an example became part of the data

A first attempt to give Qwen2.5 1.5B a worked example failed a launch check. The JSON splice setting produced no `llmcpu JSON rows` event for either input. The [driver](examples.py) rejected the capture. This run contributes no timing or speedup. A workspace interruption during an earlier attempt left no capture.

In the [tested build](../json/build.json), `Splice::sections(request, true)` checks for a colon immediately followed by a newline before the first blank line. That rule helps with lists. Here it split the request just before the sample `print` statement. The source started with Python, so the JSON array parser declined it.

The subsequent prompt uses a period in place of the colon immediately before that newline. The server, model, launch settings and marker requirement stayed the same. The [original JSON study](../json/summary.md) did not include worked examples.

## Replay the rejection

The [rejected capture](rejected.json.gz) records the three server runs and has no summary. [Verification](verify.py) checks the original driver, launch inputs and prompts, confirms the missing events and reproduces the exact rejection with the [original validator](../json/records.py).

~~~sh
d=results/desktop/row-forecast/boundary
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$d/examples.py" question --case original
~~~
