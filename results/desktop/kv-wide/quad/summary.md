# Four-head AVX-512 attention on Qwen3 4B

[Method and reproduction](README.md) · [Artifact identities](manifest.json)

The native guard matched 149,760 partial values per arm over 36 worker chunks, including all-masked ranges and masked KV rows filled with NaNs. Ten negative settings declined the experiment.
