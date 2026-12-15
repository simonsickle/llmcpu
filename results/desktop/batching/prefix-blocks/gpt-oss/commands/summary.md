# GPT-OSS 20B MXFP4 command observations

Both commands returned identical JSON Lines on every launch in each row.

| Input | Pairs | Prompt lengths | Output lengths | Stops | Exact observed replies matching score control |
|---|---:|---|---|---|---:|
| smoke | 1 untimed | 339, 339, 339 | 4, 4, 4 | limit, limit, limit | – |

A match to the score control checks UTF-8 reply bytes, generated length and stop. The raw score control ignores EOS. The CLI allows EOS on both inputs. See [measurement details](README.md) for the timing boundaries and scope.
