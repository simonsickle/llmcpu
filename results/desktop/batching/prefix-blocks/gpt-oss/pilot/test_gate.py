"""Small synthetic HTTP and runtime traces. Never open a socket, binary or model."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import audit
import run


class MockClient:
    binary = Path("server")
    pid = 1
    weights = "mapped"
    checkpoints_disabled = True
    ubatch_size = 256
    batch = audit.CONFIG["batch"]

    def __init__(self, full):
        self.lines = [f"print_info: {k} = {v}" for k, v in
                      dict(arch="gpt-oss", n_ctx=2048, n_ctx_seq=2048, n_seq_max=1, n_swa=128,
                           n_ubatch=256, n_batch=2048, kv_unified="false").items()]
        self.lines += ["load_tensors: CPU_Mapped model buffer size = 11540.00 MiB", *sorted(audit.OPS)]
        if full:
            self.lines.append("llama_kv_cache_iswa: using full-size SWA cache (ref: example)")
        for kind, cells in [("non-SWA", 2048), ("SWA", 2048 if full else 512)]:
            mib = cells * 12 / 1024
            self.lines.append(f"llama_kv_cache_iswa: creating   {kind} KV cache, size = {cells} cells")
            self.lines.append(f"llama_kv_cache: size = {2*mib:.2f} MiB ({cells:6d} cells,  12 layers,  1/1 seqs), "
                              f"K (f16): {mib:.2f} MiB, V (f16): {mib:.2f} MiB")

    def json(self, route, payload=None):
        if route == "/slots":
            return [audit.SLOT]
        assert route == "/tokenize" and not payload["add_special"]
        return dict(tokens=[dict(id=ord(c), piece=c) for c in payload["content"]])


def sample(mode="quick"):
    boundary = {"quick": 256, "long": 768}[mode]
    doc = dict(meta=dict(mode=mode, boundary=boundary, steps=4, workers=[0, 2, 4], model="gpt-oss-20b-MXFP4.gguf",
                         model_sha256=audit.MODEL, model_bytes=audit.BYTES, server_sha256=audit.SERVER,
                         server_bytes=audit.SERVER_BYTES, source_pin=audit.SOURCE_PIN, staff_sha256=audit.STAFF,
                         tools=audit.tools()), launches=[])

    def events(client, route, payload):
        n = len(payload["prompt"])
        k = boundary if payload["cache_prompt"] else 0
        for i, t in enumerate([21, 22, 23, 24]):
            pos = n - 1 + i
            pp, count, start = (0, 1, pos) if i else (1, n-k, k)
            h = sha256(str((payload["prompt"][-20:], i)).encode()).hexdigest()
            client.lines += [f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {pp*count}",
                             f"llmcpu slots scores 0 {pos} {pp} 201088 {h}", f"llmcpu delivered {t}"]
            yield 0, dict(index=0, id_slot=0, stop=False, tokens=[t], content=str(t))
        yield 0, dict(index=0, id_slot=0, stop=True, tokens=[], content="", truncated=False,
                      stop_type="limit", stopping_word="", tokens_predicted=4, tokens_evaluated=n, tokens_cached=n+3,
                      timings=dict(prompt_n=n-k, cache_n=k, predicted_n=4),
                      generation_settings=dict(n_predict=4, temperature=0., ignore_eos=True, seed=1,
                                               backend_sampling=False, stream=True, n_probs=0))

    @contextmanager
    def running(model, *args, **kw):
        full = "--swa-full" in kw["extra"]
        argv = ["server", "-m", str(model), *audit.FLAGS] + (["--swa-full"] if full else [])
        run.subprocess.Popen(argv, env=audit.CONTROLS)
        c = MockClient(full)
        yield c
        fake.trace_evidence("\n".join(c.lines).encode())

    def evidence(data):
        return [line for line in data.decode().splitlines() if line.startswith(("llmcpu ", "load_tensors:"))]

    fake = SimpleNamespace(runtime=None, trace_evidence=evidence, running=running, events=events)
    with (patch.object(run, "local", fake, create=True),
          patch.object(run, "affinity", return_value=[[0, 2, 4]]), patch.object(run.os.path, "samefile", return_value=True),
          patch.object(run.subprocess, "Popen", return_value=None)):
        for arm in audit.ARMS:
            run.launch(doc, arm, Path("server"), Path("model"), audit.FIXTURE)
    return doc


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("sys.stdout", io.StringIO()):
            cls.doc = sample()

    def test_exact(self):
        for mode, boundary in (("quick", 256), ("long", 768)):
            with patch("sys.stdout", io.StringIO()):
                result = audit.evaluate(sample(mode), audit.FIXTURE)
            self.assertTrue(result["passed"])
            self.assertEqual(result["cache_n"], [0, boundary, boundary])
            self.assertEqual(result["scores_per_arm"], 2413056)

    def test_full_vs_reuse(self):
        doc = {**self.doc, "launches": deepcopy(self.doc["launches"])}
        for arm in doc["launches"][1:]:
            lines = arm["events"]
            j = next(i for i, s in enumerate(lines) if s.startswith("llmcpu slots scores "))
            lines[j] = lines[j].rsplit(" ", 1)[0] + " " + "b"*64
        result = audit.evaluate(doc, audit.FIXTURE)
        self.assertFalse(result["passed"])
        self.assertEqual(result["differences"]["full_vs_reuse"], [])
        self.assertEqual(result["differences"]["original_vs_full"][0]["same_history"], [0])

    def test_reuse_only_and_history(self):
        doc = {**self.doc, "launches": deepcopy(self.doc["launches"])}
        arm = doc["launches"][2]
        lines = arm["events"]
        j = [i for i, s in enumerate(lines) if s.startswith("llmcpu slots scores ")][4]
        lines[j] = lines[j].rsplit(" ", 1)[0] + " " + "f"*64
        lines[j+1] = "llmcpu delivered 1"
        lines[j+3] = lines[j+3].rsplit(" ", 1)[0] + " " + "f"*64
        arm["rows"][1]["stream"][0]["tokens"] = [1]
        result = audit.evaluate(doc, audit.FIXTURE)
        self.assertFalse(result["passed"])
        self.assertEqual(result["differences"]["original_vs_full"], [])
        self.assertEqual(result["differences"]["full_vs_reuse"],
                         [dict(question="Bruno", changed_scores=[0, 1], same_history=[0],
                               changed_ids=[0], changed_text=False)])

    def test_invalid(self):
        def cases(arm, r):
            return [
                lambda: arm["events"].remove("llmcpu delivered 23"),
                lambda: arm["events"].remove("llmcpu MXFP4 rows AVX-512 VNNI"),
                lambda: arm["events"].append("llmcpu slots view 0 1 0 1 0 1 0"),
                lambda: arm["setup"].pop(),
                lambda: arm["flags"].pop(),
                lambda: arm["controls"].update(LLMCPU_STOCK="1"),
                lambda: arm.update(affinity=[[0, 1, 2, 4]]),
                lambda: r["final"].update(stop_type="eos"),
                lambda: r["payload"]["prompt"].pop(),
                lambda: r["stream"][1].update(content="wrong"),
                lambda: r["counts"].update(cache_n=True),
                lambda: r["settings"].update(temperature=1.),
            ]
        for i in range(len(cases({}, {}))):
            doc = {**self.doc, "launches": deepcopy(self.doc["launches"])}
            arm = doc["launches"][2]
            cases(arm, arm["rows"][1])[i]()
            with self.subTest(i=i), self.assertRaises(ValueError):
                audit.evaluate(doc, audit.FIXTURE)

    def test_keys(self):
        for raw in (b'{"double":1,"double":2}', b"[Infinity]"):
            with self.assertRaises(ValueError):
                audit.parse(raw)


if __name__ == "__main__":
    unittest.main()
