# Three separate CPU experiments on one Linux build

The [control](control.json) combines the [shared-document server](../../../batching/prefix-blocks/dense/combined/integrated/README.md) with the [optional arithmetic](../reductions/both/README.md) from [the same revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113). All three links first reproduced that server byte for byte. Each experiment then changed one or two static libraries. They can be assessed independently.

| Experiment | Changed archive members | Other program |
| --- | --- | --- |
| [Cooperative GPT-OSS read requests](team106.json) | Two CPU dispatch and scheduling objects, the context object and the weight reader | Full-vocabulary score checker |
| [Scale fully visible attention scores in registers](score107.json) | CPU attention operator | |
| [Verify longer source proposals in JSON lists](schema108.json) | Speculative decoding and suffix prediction | |

The [builder](variants.py) checks Ninja's link inputs, compares the generated source files to the control and checks the entire ordered stream of objects in each replaced archive. It verifies the changes against the exact Git diff and records compiler arguments, source hashes and output hashes. The [base manifest](source.sha256) covers the code and tests. It excludes the two top-level guides, which were updated after the private export was built.

The three records identify the executables used for separate tests. They establish neither a performance change nor model parity by themselves. A clean build in another directory can differ in paths and executable hashes.

## Verify the records

From the project root, use Python 3.11 or later. The [offline verifier](verify_variants.py) checks the identities of the parent libraries, changed sources, compiled units, selected archives, link order and control executable without loading a model. Add `--history` in a checkout with the SHA-256 Git history to verify the entire base manifest against the original commit.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/variants
python3 -BS "$d/verify_variants.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

The optional `--compare` check uses the original Linux guest's files. It verifies the compiler records, source exports, static library contents, Git patches and all binaries on disk. The builder's `--create` option uses the original private build directories.
