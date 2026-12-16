"""Offline client, bench accounting and cache tests. No weights or CUDA required."""
import contextlib
import hashlib
import importlib.util
import io
import json
import struct
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_desktop as bench
import bench_answers
import bench_grammar
import bench_layouts
import bench_tiles
import bench_verification
import bench_projection
import bench_spark
import bench_startup
import bench_rewrite
import bench_ranges
import bench_replay
import bench_switch
import bench_shared
import check_desktop
import check_desktop_avx2
import check_draft_state as fresh_state
import profile_codes
import check_lossless
import prepare_dense as dense
import prepare_palette as palette
import check_prompt
import check_screen
import prepare_screen as screen
import prepare_weights
import check_verification
import report_cache
import report_checks
import report_desktop
import report_profile
import report_scenarios
import cpu_cache
import local
import prefix_cache
import prepare_projection as projection
import profile_desktop
import report_quality
from bench_answers import examples
import weight_cache as cache


class Streaming(unittest.TestCase):
    def test_one_token_has_no_decode_intervals(self):
        final = dict(stop=True, content="A", timings=dict(prompt_n=2, prompt_ms=15, predicted_n=1,
                                                          predicted_per_second=100000), tokens=[8])
        with patch.object(local, "events", return_value=[(4.2, final)]), \
             patch.object(local.time, "perf_counter", side_effect=[4., 4.25]):
            result = local.measure(None, [1, 2], 1)
        stats = bench.summary([result])
        self.assertAlmostEqual(stats["ttft_s"], 0.2)
        self.assertAlmostEqual(stats["wall_s"], 0.25)
        for key in ["itl_median_ms", "itl_p95_ms", "itl_max_ms", "predicted_per_second"]:
            self.assertIsNone(stats[key])

    def complete(self, **updates):
        times = dict(cache_n=0, predicted_n=4, prompt_n=2)
        times.update(updates)
        chunks = [(5.125, dict(content=" ", tokens=[3])),
                  (5.250, dict(content="it", tokens=[4, 5])),
                  (5.750, dict(content="!", tokens=[6])),
                  (5.875, dict(stop=True, timings=times, truncated=False))]
        with patch.object(local, "events", return_value=chunks), \
                patch.object(local.time, "perf_counter", side_effect=[5., 6.]):
            return local.measure(None, "arbitrary", 4, expected=2)

    def test_client_latency_includes_final_event(self):
        result = self.complete()
        self.assertEqual(result["ttft_s"], .125)
        self.assertEqual(result["visible_s"], .25)
        self.assertEqual(result["wall_s"], 1.)
        self.assertEqual(result["itl_median_ms"], 125.)
        self.assertEqual(result["itl_p95_ms"], 500.)
        self.assertEqual(result["itl_max_ms"], 500.)
        self.assertEqual(result["tokens"], [3, 4, 5, 6])

    def test_longest_pause_survives_burst_delivery(self):
        chunk=dict(content="many",tokens=list(range(31)))
        final=dict(stop=True,content="!",tokens=[31],timings=dict(prompt_n=1,prompt_ms=17,
                   predicted_n=32,predicted_per_second=56.))
        with patch.object(local,"events",return_value=[(2.125,chunk),(2.625,final)]), \
                patch.object(local.time,"perf_counter",side_effect=[2.,2.75]):
            result=local.measure(None,[1],32)
        stats=bench.summary([result])
        self.assertEqual(stats["itl_p95_ms"],0.)
        self.assertEqual(stats["itl_max_ms"],500.)
        legacy=dict(result)
        del legacy["itl_max_ms"]
        self.assertNotIn("itl_max_ms",bench.summary([legacy]))
        with self.assertRaisesRegex(ValueError,"Incomplete longest-gap"):
            bench.summary([result,legacy])

    def test_fixed_length_requires_all_uncached_tokens(self):
        for change in [dict(cache_n=1), dict(predicted_n=3), dict(prompt_n=4)]:
            with self.assertRaisesRegex(RuntimeError, "Invalid fixed-length"):
                self.complete(**change)
        with patch.object(local, "events", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "final event"):
                local.measure(None, [1, 2], 4)
        last = dict(stop=True, truncated=True, timings=dict(predicted_n=2, prompt_n=2), tokens=[1, 2])
        with patch.object(local, "events", return_value=[(1., last)]):
            with self.assertRaisesRegex(RuntimeError, "Invalid fixed-length"):
                local.measure(None, [1, 2], 2)

    def test_chat_separates_visible_text(self):
        def event(delta, finish=None):
            return dict(choices=[dict(delta=delta, finish_reason=finish)])
        chunks = [(0., event(dict(role="assistant"))),
                  (.1, event(dict(reasoning_content="internal"))),
                  (.2, event(dict(content=" "))),
                  (.3, event(dict(content="Paris"))),
                  (.4, event({}, "stop"))]
        with patch.object(local, "events", return_value=chunks), \
                patch.object(local.time, "perf_counter", side_effect=[0., .5]):
            reply = local.chat(None, [], 10, display=False)
        self.assertEqual(reply["text"], " Paris")
        self.assertEqual(reply["ttft_s"], .1)
        self.assertEqual(reply["visible_s"], .3)
        self.assertEqual(reply["wall_s"], .5)
        self.assertEqual(reply["output_chunks"],3)
        self.assertAlmostEqual(reply["chunk_gap_max_ms"],100.)
        with patch.object(local, "events", return_value=chunks[:3]):
            with self.assertRaisesRegex(RuntimeError, "No visible answer"):
                local.chat(None, [], 10, display=False)

    def test_local_drafts_can_use_existing_install_without_copying(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lm = root / ".lmstudio"
            remote = lm / "models" / "organization"
            remote.mkdir(parents=True)
            (root / "models").mkdir()
            with patch.object(local, "ROOT", root), patch.object(local, "LM", lm):
                for name, kind, filename in [
                        ("qwen4", "mtp", "mtp-Qwen4-35B-A3B-Q4_0.gguf"),
                        ("inkling2", "dspark", "Inkling-2-Mini-DSpark-333M.gguf")]:
                    model = Path(local.MODELS[name])
                    with self.assertRaisesRegex(ValueError, "Found 0 local"):
                        local.draft_options(model, kind, 2)
                    installed = remote / filename
                    installed.touch()
                    self.assertEqual(local.draft_options(model, kind, 2)[-1], str(installed.resolve()))
                    (root / "models" / filename).touch()
                    with self.assertRaisesRegex(ValueError, "Found 2 local"):
                        local.draft_options(model, kind, 2)

    def test_roundtrip(self):
        class Tokenizer:
            @staticmethod
            def json(route, data):
                if route == "/tokenize":
                    return {"tokens": list(map(ord, data["content"]))}
                return {"content": "".join(map(chr, data["tokens"]))}

        for length in (32, 1024):
            text, ids = bench.workload(Tokenizer(), length)
            self.assertEqual(len(ids), length)
            self.assertEqual(text, "".join(map(chr, ids)))
            self.assertTrue(text.endswith("A practical guide"))

    def test_suffix_with_automatic_leading_piece(self):
        class Tokenizer:
            @staticmethod
            def json(route, data):
                if route == "/tokenize":
                    return {"tokens": [0] + list(map(ord, data["content"]))}
                return {"content": "".join(map(chr, data["tokens"]))}

        for length in (32, 64, 256, 509):
            text, ids = bench.workload(Tokenizer(), length)
            self.assertEqual(len(ids), length)
            self.assertEqual(ids, [0] + list(map(ord, text)))
            self.assertTrue(text.endswith("A practical guide"))

    def test_impossible_prompt_length_fails(self):
        class Pairs:
            @staticmethod
            def json(route, data):
                if route == "/tokenize":
                    return {"tokens": [1, 2] * len(data["content"])}
                return {"content": "x" * len(data["tokens"])}

        with self.assertRaisesRegex(ValueError, "exact 33-token"):
            bench.workload(Pairs(), 33)


class ConstrainedAnswers(unittest.TestCase):
    def test_record_hidden_only_at_output_limit(self):
        def run(reason, tokens, record_limit):
            chunks = [(10.10, dict(choices=[dict(delta=dict(reasoning_content="..."))])),
                      (10.25, dict(choices=[dict(delta={},finish_reason=reason)],timings=dict(predicted_n=tokens)))]
            with patch.object(local,"events",return_value=chunks), \
                    patch.object(local.time,"perf_counter",side_effect=[10.,10.5]):
                return local.chat(None, [], 4, display=False, record_limit=record_limit)
        r = run("length",4,True)
        self.assertIsNone(r["visible_s"])
        self.assertEqual(r["text"],"")
        self.assertEqual(r["wall_s"],0.5)
        self.assertFalse(bench_grammar.grade(r,None,"Paris"))
        for args in (("stop",4,True),("length",3,True),("length",4,False),(None,4,True)):
            with self.assertRaises(RuntimeError):
                run(*args)

    def test_structured_inkling_continuation_contains_no_json_prefix(self):
        base = [dict(role="user",content="Extract the cities.")]
        schema = dict(type="array",items=dict(type="string"))
        data = local.chat_template(SimpleNamespace(),base,True,schema)
        self.assertEqual(data["messages"][-1],dict(role="assistant",content=[dict(type="text",text="")]))
        self.assertEqual(data["response_format"],dict(type="json_schema",schema=schema))
        self.assertEqual(data["continue_final_message"],"content")
        self.assertFalse(data["add_generation_prompt"])
        self.assertEqual(len(base),1)
        self.assertEqual(local.chat_template(SimpleNamespace(),base,True)["messages"][-1]["content"]," ")

    def test_qwen_grammar_opt_ins_require_a_checked_head(self):
        with patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(cache, "options", side_effect=RuntimeError("preflight")) as load, \
                patch.dict(os.environ, {"LLMCPU_QWEN_GRAMMAR":"invalid", "LLMCPU_STABLE":"15"}):
            for name in ("q15", "qwen2.5-1.5b", "qwen3-0.6b", "qwen3-4b"):
                model = Path(local.GRAMMAR_MODELS[name])
                self.assertNotIn(model.name, local.MODELS.values())
                for options in ({}, dict(grammar_rows=True), dict(grammar_scan=True),
                                dict(draft="schema"), dict(draft="schema",grammar_rows="check")):
                    with self.assertRaisesRegex(RuntimeError,"preflight"):
                        with local.running(model,"cpu",3,2048,**options):
                            self.fail("Unexpected server launch")
                    env = load.call_args.args[3]
                    self.assertEqual(env.get("LLMCPU_QWEN_GRAMMAR"), name if options else None)
                    if options.get("draft"):
                        self.assertEqual(env["LLMCPU_SCHEMA_SOURCE"], "1")
                        control = {"LLMCPU_SCHEMA_SOURCE":"0"}
                        local.grammar_request(control,model,False,False,"schema")
                        self.assertEqual(control["LLMCPU_SCHEMA_SOURCE"], "0")
                        env.update(LLMCPU_SUFFIX="schema",LLMCPU_STOCK="0")
                        del env["LLMCPU_STABLE"]
                        local.verification_options(model,3,3,env)
                        self.assertEqual(env["LLMCPU_STABLE"],"15")
            for filename in ("other.gguf",local.MODEL_FILES["granite-moe"],local.MODEL_FILES["gpt-oss-20b"]):
                with self.assertRaisesRegex(ValueError,"Grammar row selection"):
                    with local.running(Path(filename),"cpu",3,2048,grammar_rows=True):
                        self.fail("Unsupported head")

    def test_grammar_shortcuts_report_inactive_paths(self):
        lines = ["llmcpu legal scan timed 2 0"]
        self.assertEqual(len(list(local.grammar_fallbacks(lines,True,True,"schema"))),3)
        lines += ["llmcpu legal scan timed 3 1", "llmcpu grammar rows 151936 1", "llmcpu schema draft 2"]
        self.assertEqual(list(local.grammar_fallbacks(lines,True,True,"schema")),[])

    def test_invalid_grammar_requests_fail_before_start(self):
        with patch.object(local,"runtime",return_value=Path("server")):
            for kw in (dict(draft="edit"),dict(screen_vocab=True),dict(server="other"),dict(create=True),
                       dict(extra=["--parallel","2"])):
                with self.assertRaisesRegex(ValueError,"Grammar row selection"):
                    with local.running(Path(local.MODELS["qwen4"]),"cpu",8,4096,grammar_rows=True,**kw):
                        self.fail("Unvalidated grammar settings")

    def test_legal_scores_require_matching_masks(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        mask = "llmcpu grammar mask 248320 17"
        checked = "llmcpu grammar verified 248320 17"
        rows = "llmcpu grammar rows 248320 17"
        bench_grammar.trace(base+[rows],"rows")
        bench_grammar.trace(base+[mask,checked,mask],"check")
        for engine,lines in (("cpu",[rows]),("check",[mask]),("check",[mask,checked,checked]),
                             ("check",[mask,checked[:-1]+"6"]),("rows",[mask,checked]),("rows",[]),
                             ("rows",[rows+"0000"]),("rows",[rows.replace("248320","32")])):
            with self.assertRaises(ValueError):
                bench_grammar.trace(base+lines,engine)

    def test_legal_score_scans_require_eligible_results_and_controls(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        checked = "llmcpu legal scan check 287 1"
        timed = "llmcpu legal scan timed 15 1"
        row = "llmcpu grammar rows 248320 17"
        bench_grammar.trace(base+[timed],"scan")
        bench_grammar.trace(base+[checked],"scan-check")
        bench_grammar.trace(base+[row,timed],"rows-scan")
        for extra,kind in (([timed],"cpu"),([timed],"scan-check"),([checked],"scan"),
                           ([timed],"rows-scan"),([timed.replace("15","0")],"scan"),
                           ([checked.replace("287","288")],"scan-check"),([],"scan")):
            with self.assertRaises(ValueError):
                bench_grammar.trace(base+extra,kind)
        with patch.object(local,"runtime",return_value=Path("server")):
            for kw in (dict(draft="mtp"),dict(screen_vocab=True),dict(server="other")):
                with self.assertRaisesRegex(ValueError,"Grammar row selection"):
                    with local.running(Path(local.MODELS["qwen4"]),"cpu",8,4096,grammar_scan=True,**kw):
                        self.fail("Invalid grammar scan")

    def test_legality_must_be_checked_for_each_draft_position(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        mask = "llmcpu grammar mask 248320 17"
        checked = "llmcpu grammar verified 248320 17"
        row = "llmcpu grammar rows 248320 17"
        verified = "llmcpu schema rows verified 3 1"
        timed = "llmcpu schema rows timed 3 1"
        bench_grammar.trace(base+[mask,mask,checked,checked,verified],"schema-check")
        bench_grammar.trace(base+[row,row,timed],"schema-rows")
        for extra,kind in (([mask,checked,verified],"schema-check"),
                           ([row,row],"schema-rows"),([row,row,verified],"schema-rows"),
                           ([row,row,timed],"rows"),([row,row,timed[:-1]+"0"],"schema-rows"),
                           ([row,row,timed.replace("3 1","1 1")],"schema-rows"),
                           ([row,row,timed.replace("3 1","17 1")],"schema-rows")):
            with self.assertRaises(ValueError):
                bench_grammar.trace(base+extra,kind)

    def test_schema_forecast_cli(self):
        def reply(*args, **kwargs):
            self.assertEqual(kwargs["schema"], {"type": "array", "items": {"type": "string"}})
            print("[]")
            return {"visible_s": 0.1}

        with patch.object(local, "resolve_model") as resolve, patch.object(local, "running") as launch, \
                patch.object(local, "cpu_options", return_value=(3, None)), patch.object(local, "chat", side_effect=reply), \
                patch.dict(os.environ, {}, clear=True):
            client = launch.return_value.__enter__.return_value
            client.setup, client.started, client.weights = 0.1, 0., "mapped"
            path = str(Path(__file__).parent / "qwen/string-list.json")
            for alias in ("qwen3-0.6b", "qwen2.5-1.5b"):
                resolve.return_value = Path(local.MODEL_FILES[alias])
                cases = [(["--draft", "schema"], 15, None),
                         (["--draft", "schema", "--draft-tokens", "47"], 47, None),
                         (["--schema-forecast"], 63, 512)]
                for n in (15, 31, 63):
                    cases.append((["--schema-forecast", "--draft", "schema", "--draft-tokens", str(n),
                                   "--weights", "mapped"], n, 512))
                    cases.append((["--schema-forecast", "--draft-tokens", str(n), "--ubatch-size", str(n+1),
                                   "--ctx", str(n+1), "--steps", "1"], n, n+1))
                for args, width, microbatch in cases:
                    active = "--schema-forecast" in args
                    client.evidence = ["llmcpu schema seed 12"] if active else ["llmcpu schema draft 5"]
                    if active and width > 15:
                        client.evidence.append(f"llmcpu schema wide {width}")
                    argv = ["local.py", alias, "List", "--schema", path, *args]
                    with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                            patch.object(sys, "stdout", io.StringIO()) as out, \
                            patch.object(sys, "stderr", io.StringIO()) as err:
                        local.main()
                    options = launch.call_args.kwargs
                    self.assertIs(options["schema_forecast"], active)
                    self.assertEqual((options["draft"], options["draft_tokens"]), ("schema", width))
                    self.assertEqual(options["weights"], "mapped" if active else "auto")
                    self.assertEqual(options["ubatch_size"], microbatch)
                    self.assertEqual("wider batches" in err.getvalue(), active and width > 15)
                    self.assertEqual(out.getvalue(), "[]\n")
                    self.assertEqual("Schema forecast proposed" in err.getvalue(), active)

    def test_schema_forecast_cli_conflicts(self):
        invalid = ("--backend stock", "--backend cuda", "--server alt", "--draft-model other.gguf",
                   "--low-latency", "--draft suffix", "--weights repack", "--think",
                   "--grammar-rows", "--grammar-scan", "--screen-vocab", "--screen-vocab-3", "--exact-pack",
                   "--screen-quad", "--screen-balance", "--keep-models granite-moe", "--bench 1",
                   "--ubatch-size 63", "--ctx 63", "--ubatch-size 2049",
                   *(f"--draft-tokens {n}" for n in (-1, 0, 1, 14, 16, 30, 32, 62, 64, 127)),
                   *(f"--draft-tokens {n} --{key} {n}" for n in (15, 31, 63) for key in ("ctx", "ubatch-size")))
        with patch.object(local, "resolve_model") as resolve, patch.object(local, "running") as launch, \
                patch.object(local, "read_schema") as read:
            for name, args in [("qwen3-0.6b", []), ("qwen3-4b", ["--schema", "list.json"]),
                               *(("qwen3-0.6b", ["--schema", "list.json", *bad.split()]) for bad in invalid)]:
                resolve.return_value = Path(local.MODEL_FILES[name])
                argv = ["local.py", name, "List", "--schema-forecast", *args]
                with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stderr", io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                    local.main()
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("--schema-forecast", err.getvalue().splitlines()[-1])
            launch.assert_not_called()
            read.assert_not_called()

    def test_schema_forecast_launch(self):
        class Stop(Exception):
            pass

        with patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(local, "tuned_host", return_value=False), patch.object(local.socket, "socket") as sock, \
                patch.object(cache, "options", return_value=("mapped", [])), \
                patch.object(local.subprocess, "Popen", side_effect=Stop) as launch, \
                patch.dict(os.environ, {"LLMCPU_AVX512": "0", "LLMCPU_VNNI": "0"}, clear=True):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            for alias in ("qwen3-0.6b", "qwen2.5-1.5b"):
                model = Path(local.MODEL_FILES[alias])
                for count in (None, 15, 31, 63):
                    width = count if count is not None else 63
                    wide = "0" if width == 15 else "1"

                    def options(**kw):
                        return local.running(model, "cpu", 3, 2048, draft="schema", weights="mapped",
                                             draft_tokens=count, ubatch_size=width+1, **kw)

                    with self.subTest(alias=alias, count=count), self.assertRaises(Stop), options(schema_forecast=True):
                        self.fail("Server started")
                    cmd = launch.call_args.args[0]
                    env = launch.call_args.kwargs["env"]
                    self.assertEqual(cmd[cmd.index("--spec-ngram-simple-size-m")+1], str(width))
                    self.assertEqual(cmd[cmd.index("--ubatch-size")+1], str(width+1))
                    self.assertEqual(env["LLMCPU_STABLE"], "15")
                    self.assertEqual(env["LLMCPU_SUFFIX"], "schema")
                    self.assertEqual(env["LLMCPU_QWEN_GRAMMAR"], alias)
                    self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                    for key in ("LLMCPU_SCHEMA_SEED", "LLMCPU_SCHEMA_WIDE", "LLMCPU_SCHEMA_SOURCE",
                                "LLMCPU_SOURCE", "LLMCPU_ROW_PROBE", "LLMCPU_GREEDY"):
                        expected = wide if key == "LLMCPU_SCHEMA_WIDE" else "1"
                        self.assertEqual(env[key], expected)
                        self.assertNotIn(key, os.environ)
                        wrong = "0" if expected == "1" else "1"
                        with patch.dict(os.environ, {key: wrong}), self.assertRaisesRegex(ValueError, key), \
                                options(schema_forecast=True):
                            self.fail("Conflicting control")
                    with patch.dict(os.environ, {"LLMCPU_SCHEMA_WIDE": wide}), self.assertRaises(Stop), \
                            options(schema_forecast=True):
                        self.fail("Matching control")
                    with patch.dict(os.environ, {"LLMCPU_STABLE": "0"}), self.assertRaisesRegex(ValueError, "ordered"), \
                            options(schema_forecast=True):
                        self.fail("Unordered checks")
                    with self.assertRaises(Stop), options():
                        self.fail("Server started")
                    ordinary = launch.call_args.kwargs["env"]
                    self.assertNotIn("LLMCPU_SCHEMA_SEED", ordinary)
                    self.assertNotIn("LLMCPU_SCHEMA_WIDE", ordinary)
                    cmd = launch.call_args.args[0]
                    # The CLI resolves ordinary schema to 15 before entering
                    # running(). A direct call without a count defaults to 2.
                    self.assertEqual(cmd[cmd.index("--spec-ngram-simple-size-m")+1],
                                     str(2 if count is None else count))

    def test_schema_forecast_limit_guards(self):
        base = dict(model=Path(local.MODEL_FILES["qwen3-0.6b"]), backend="cpu", threads=3, ctx=2048,
                    draft="schema", weights="mapped", schema_forecast=True)
        invalid = [dict(draft_tokens=n) for n in (True, False, 15., "31", 31., 63., 0, 16, 32, 64)]
        invalid.extend([dict(schema_forecast=1), dict(schema_forecast="0"), dict(ubatch_size=2049),
                        dict(ubatch_size=64.), dict(ctx=2048.), dict(ctx=63), dict(ubatch_size=63)])
        for n in (15, 31, 63):
            invalid.extend([dict(draft_tokens=n, ctx=n), dict(draft_tokens=n, ubatch_size=n)])
        with patch.object(local, "runtime") as runtime:
            for bad in invalid:
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "--schema-forecast"), \
                        local.running(**(base | bad)):
                    self.fail("Invalid width reached the server")
            runtime.assert_not_called()

    def test_schema_forecast_status(self):
        status = local.schema_forecast_status
        seed, wide = "llmcpu schema seed 15", "llmcpu schema wide 16"
        self.assertEqual(status([seed]), "Schema forecast proposed an early list prefix.")
        self.assertEqual(status([wide]), "Schema forecast proposed wider batches.")
        self.assertEqual(status([wide, seed, wide]), "Schema forecast proposed an early list prefix and wider batches.")
        for events in ([], [seed+"x", "llmcpu schema draft 10"], ["llmcpu schema seed 16", "llmcpu schema wide 64"]):
            self.assertEqual(status(events), "Schema forecast proposed no early or wide batches.")

    def test_target_verified_schema_and_delivery_trace(self):
        model=Path(local.MODELS["qwen4"])
        self.assertEqual(local.default_proposals(model,"schema"),15)
        self.assertEqual(local.draft_options(model,"schema",15)[1],"ngram-simple")
        with patch.object(local,"runtime",return_value=Path("server")):
            for kw in (dict(screen_vocab="fit"),dict(server="other"),dict(create=True),
                       dict(extra=["--spec-synth-len","3"]),dict(extra=["4","-lv"])):
                with self.assertRaisesRegex(ValueError,"Schema drafts"):
                    with local.running(model,"cpu",8,4096,draft="schema",**kw):
                        self.fail("Invalid grammar drafter")
            with self.assertRaisesRegex(ValueError,"Token delivery"):
                with local.running(model,"cpu",8,4096,record_ids=True):
                    self.fail("Non-test ID recording")
        trial=dict(case="order",timings=dict(predicted_n=2))
        records=dict(trials=[trial])
        lines=["llmcpu delivered 6","llmcpu schema draft 3","llmcpu delivered 9","llmcpu delivered 2"]
        self.assertEqual(bench_grammar.delivered(records,lines,1),lines[1:2])
        self.assertEqual(trial["output_sha256"],hashlib.sha256(b"[9,2]").hexdigest())
        for edit in (lines[:-1],lines+[lines[0]],lines[:-1]+["llmcpu delivered -1"]):
            with self.assertRaises(ValueError):
                bench_grammar.delivered(records,edit,1)

    def test_qwen_source_requires_one_matching_target_batch_per_draft(self):
        source = "llmcpu schema source 5"
        draft = "llmcpu schema draft 5"
        grouped = "llmcpu schema rows timed 6 0"
        verified = "llmcpu verified batch 6"
        literal = ["llmcpu schema draft 1", "llmcpu verified batch 2"]
        full = [source, draft, grouped, verified]

        def trial(case, offered, accepted, **extra):
            return dict(case=case, timings=dict(predicted_n=10, draft_n=offered, draft_n_accepted=accepted), **extra)

        def check(events, trials, mode="schema-rows", steps=32):
            bench_grammar.check_qwen_batches(dict(evidence=events, trials=trials), mode, True, steps)

        row = trial("list", 5, 3, verified_batches=[6])
        obj = trial("object", 1, 0)
        plain = trial("plain", 0, 0, verified_batches=[])
        check(literal+full, [obj, row, plain])
        check(literal, [trial("list", 1, 0)], "schema-literal")
        # The last target pass can have fewer slots than the guess.
        clipped = [source, draft, "llmcpu verified batch 3"]
        check(clipped, [trial("list", 2, 2)], "schema", steps=10)
        for events in ([draft, verified], [source, draft], [source, draft, verified, verified],
                       [source, "llmcpu schema draft 4", verified], [source, draft, verified+"0"],
                       [source, draft, grouped.replace("6", "5"), verified], [source, draft, verified+" extra"],
                       [source, draft, "llmcpu verified batch 1"], [verified, draft, source]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                check(events, [row])
        for bad in (trial("list", 4, 1), trial("list", 5, 6), trial("list", 5, -1),
                    trial("list", 5, 2, verified_batches=[3, 4]), trial("object", 5, 2), trial("plain", 5, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(full, [bad])
        for mode in ("schema-literal", "cpu", "rows", "check", "scan"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                check([source, draft, verified], [row], mode)
        with self.assertRaisesRegex(ValueError, "list trial"):
            check(full+literal, [row, trial("list", 1, 0)])
        with self.assertRaisesRegex(ValueError, "width"):
            check(clipped, [trial("list", 2, 2)])
        # Swapping requests preserves totals but breaks delivery boundaries.
        trials = [obj, row, plain]
        raw = ["llmcpu delivered 1"] * 10
        for events in (literal, full, []):
            raw += ["llmcpu delivered 2", *events] + ["llmcpu delivered 3"] * 9
        bench_rewrite.capture_widths(trials, raw, 10)
        check(literal+full, trials)
        obj["verified_batches"], row["verified_batches"] = row["verified_batches"], obj["verified_batches"]
        with self.assertRaisesRegex(ValueError, "request"):
            check(literal+full, trials)

    def test_grammar_output_and_prompt_validation(self):
        key,prompt,schema,answer = next(bench_grammar.tasks())
        reply = dict(text=json.dumps(answer),finish="stop",ttft_s=.2,visible_s=.3,wall_s=.9,
                     case=key,round=1,passed=True,input_sha256=bench_grammar.digest(prompt,schema),
                     timings=dict(prompt_n=37,predicted_n=8,predicted_per_second=12))
        self.assertTrue(bench_grammar.grade(reply,schema,answer))
        for text in ("[true,16,49]", "", "[1,16,49,0]", "[1,16,49] trailing"):
            self.assertFalse(bench_grammar.grade(dict(reply,text=text),schema,answer))
        records = {}
        for mode,lines in (("cpu",[]),("check",["mask","verified"]),("rows",["rows"])):
            records[mode] = dict(batch=24,weights="adaptive",trials=[dict(reply)],
                evidence=["llmcpu Q4_K AVX-VNNI"]+[f"llmcpu grammar {k} 248320 17" for k in lines])
        data = dict(model="qwen4",gguf=local.MODELS["qwen4"],steps=128,rounds=1,
                    cases=[key],records=records,answer_only=False)
        bench_grammar.validate(data)
        small = dict(data, model="q15", gguf=local.GRAMMAR_MODELS["q15"], records={})
        for mode, value in records.items():
            lines = [line.replace("248320","151936") for line in value["evidence"]]
            if mode != "cpu":
                lines.append("llmcpu checked grammar head q15")
            small["records"][mode] = dict(value,evidence=lines,trials=[dict(reply,output_sha256="a"*64)])
        bench_grammar.validate(small)
        small["records"]["rows"]["trials"][0]["output_sha256"] = "b"*64
        with self.assertRaisesRegex(ValueError,"token IDs changed"):
            bench_grammar.validate(small)
        small["records"]["rows"]["evidence"].pop()
        with self.assertRaisesRegex(ValueError,"grammar head"):
            bench_grammar.validate(small)
        for edit in (dict(text="[1,16,49]"),dict(passed=False),dict(case="plain"),dict(input_sha256="bad"),
                     dict(visible_s=None),dict(visible_s=.01),dict(finish="length")):
            records["rows"]["trials"] = [dict(reply,**edit)]
            with self.assertRaises(ValueError):
                bench_grammar.validate(data)


class WeightFiles(unittest.TestCase):
    def setUp(self):
        stage = tempfile.TemporaryDirectory()
        self.addCleanup(stage.cleanup)
        self.folder = Path(stage.name)
        self.model = self.folder / "example-00001-of-00002.gguf"
        self.files = cache.shards(self.model)
        for i, p in enumerate(self.files):
            p.write_bytes(bytes([i])*1024)
        store = patch.object(cache, "STORE", self.folder / ".cache")
        store.start()
        self.addCleanup(store.stop)

    @staticmethod
    def load(folder):
        (folder / "123.pack").write_bytes(b"abcd")
        return ["llmcpu packed 4 bytes"]

    def test_prepare_verify_and_detect_changes(self):
        path = cache.prepare(self.model, self.load)
        self.assertEqual(path, cache.check(self.model, full=True))
        env = dict(LLMCPU_PACK_CREATE="1")
        mode, args = cache.options(self.model, "cpu", "auto", env)
        self.assertEqual(mode, "adaptive")
        self.assertEqual(env["LLMCPU_PREFETCH"], "adaptive")
        self.assertIn("--no-warmup", args)
        self.assertNotIn("LLMCPU_PACK_CREATE", env)
        self.assertEqual(Path(env["LLMCPU_PACK_DIR"]), path)
        self.assertEqual(Path(env["LLMCPU_PACK_SOURCE"]), self.model.resolve())
        self.assertEqual(cache.options(self.model, "stock", "auto", env)[0], "repack")
        self.assertEqual(env, {})
        self.assertEqual(cache.options(self.model, "cpu", "auto", {}, external=True)[0], "repack")
        self.files[1].write_bytes(b"changed")
        self.assertNotEqual(path, cache.directory(self.model))
        self.assertEqual(cache.options(self.model, "cpu", "auto", {})[0], "repack")

    def test_incomplete_mapping_never_published(self):
        def abort(folder):
            self.load(folder)
            return []
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            cache.prepare(self.model, abort)
        self.assertFalse(cache.directory(self.model).exists())
        self.assertEqual(list(cache.STORE.iterdir()), [])

    def test_packed_bytes_and_timestamp(self):
        path = cache.prepare(self.model, self.load)
        packed = path / "123.pack"
        s = packed.stat()
        packed.write_bytes(b"efgh")
        os.utime(packed, ns=(s.st_atime_ns, s.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            cache.check(self.model, full=True)
        packed.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "Changed"):
            cache.check(self.model)

    def test_weights_require_single_cpu_model(self):
        for mode in ("packed", "mapped", "stream-gguf", "pipeline"):
            for backend in ("stock", "cuda"):
                with self.assertRaises(ValueError):
                    cache.options(self.model, backend, mode, {})
        env = {}
        _, args = cache.options(self.model, "cpu", "mapped", env)
        self.assertIn("--no-repack", args)
        self.assertEqual(env["LLMCPU_DEMAND"], "1")
        _, args = cache.options(self.model, "cpu", "stream-gguf", env)
        self.assertIn("--no-repack", args)
        self.assertEqual(env["LLMCPU_PREFETCH"], "gguf")
        self.assertNotIn("LLMCPU_PACK_DIR", env)

    def test_io_strategies(self):
        cache.prepare(self.model, self.load)
        env = {}
        for mode, hint in (("stream", "experts"), ("pipeline", "pipeline"), ("preload", "all"), ("adaptive", "adaptive"),
                           ("packed", None), ("repack", None)):
            selected, _ = cache.options(self.model, "cpu", mode, env)
            self.assertEqual(selected, mode)
            self.assertEqual(env.get("LLMCPU_PREFETCH"), hint)
            self.assertEqual("LLMCPU_DEMAND" in env, mode != "repack")

    def test_auto_streams_the_prepared_granite_pack_on_linux(self):
        model = self.folder / local.MODEL_FILES["granite-moe"]
        model.write_bytes(b"model")
        with patch.object(sys, "platform", "linux"):
            self.assertEqual(cache.options(model, "cpu", "auto", {})[0], "repack")
            cache.prepare(model, self.load)
            self.assertEqual(cache.options(model, "cpu", "auto", {})[0], "adaptive")
            with patch.dict(cache.fetch_desktop.SINGLE_FILE_BYTES, {"granite-moe": 5}):
                self.assertEqual(cache.options(model, "cpu", "auto", {})[0], "stream")
                self.assertEqual(cache.options(model, "cpu", "adaptive", {})[0], "adaptive")
                self.assertEqual(cache.options(model, "stock", "auto", {})[0], "repack")
                with patch.object(sys, "platform", "win32"):
                    self.assertEqual(cache.options(model, "cpu", "auto", {})[0], "adaptive")

    def test_fresh_files_are_private_and_complete(self):
        original = cache.prepare(self.model, self.load)
        with patch.object(bench_startup, "ROOT", self.folder), \
                patch.object(bench_startup, "copy_unbuffered", shutil.copyfile):
            with bench_startup.trial_files(self.model, "cpu-adaptive", True, False) as (copy, folder):
                self.assertNotEqual(self.model, copy)
                self.assertNotEqual(original, folder)
                self.assertEqual(cache.check(copy, full=True, folder=folder), folder)
                self.assertEqual(cache.options(copy, "cpu", "adaptive", {}, pack_dir=folder)[0], "adaptive")
            self.assertFalse(folder.exists())
            with bench_startup.trial_files(self.model, "cuda", True, False) as (copy, folder):
                self.assertTrue(copy.exists())
                self.assertIsNone(folder)
            self.assertFalse(copy.exists())
            self.assertTrue(self.model.exists())
            self.assertEqual(cache.check(self.model, full=True), original)


class Evidence(unittest.TestCase):
    def test_verification_requires_logit_differences_for_changed_ids(self):
        data = dict(group=1, order=0, evidence=[], prefix=248, prefix_sha256="1"*64,
                    input_sha256="2"*64, width=17, positions=64, logits=64*17, threads=8,
                    logits_sha256="3"*64, top_sha256="4"*64, different_top_positions=[],
                    different_logit_rows=[])
        target = dict(data, group=8, order=15, evidence=["llmcpu verification order 15"])
        raw = dict(name="qwen4", model=local.MODELS["qwen4"], prefix=248, runs=[data, target])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qwen4.json"
            path.write_text(json.dumps(raw))
            self.assertIn("| ordered |", check_verification.report(path.parent))
            for mismatch in (dict(evidence=[]), dict(top_sha256="5"*64, different_top_positions=[248]),
                             dict(logits_sha256="6"*64), dict(prefix_sha256="9"*64)):
                raw["runs"][1] = dict(target, **mismatch)
                path.write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    check_verification.report(path.parent)

    def test_expert_pipe_requires_the_requested_width(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        tag = "llmcpu Q4_K expert pipeline AVX-VNNI "
        check_lossless.layout_dispatch("cpu-op-pipe", base+[tag+"1"])
        check_verification.pipe_dispatch("qwen4", [tag+"1",tag+"7"], 7, True)
        check_verification.pipe_dispatch("qwen4", base, 1, False)
        for lines in ([],[tag+"2"],[tag+"1"]*2):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch("cpu-op-pipe", base+lines)
        for name,lines,n,active in (("inkling2",[tag+"3"],3,True),("qwen4",[tag+"1"],3,True),
                                    ("qwen4",[tag+"3"]*2,3,True),("qwen4",[tag+"2"],2,False)):
            with self.assertRaises(ValueError):
                check_verification.pipe_dispatch(name,lines,n,active)
        with self.assertRaises(ValueError):
            check_lossless.modes("inkling2", operators=["pipe"])

    def test_paired_verification_requires_group_kernel(self):
        lines = ["llmcpu mapped dense Q8D 5 matrices, 624376 bytes", "llmcpu paired Q8_0 prompt AVX-VNNI"]
        check_verification.paired_dispatch("qwen4",lines,True)
        check_verification.paired_dispatch("qwen4",[],False)
        for model, evidence, expected in (("inkling2",lines,True),("qwen4",lines,False),
                                           ("qwen4",lines[1:],True),("qwen4",lines[:1],True)):
            with self.assertRaises(ValueError):
                check_verification.paired_dispatch(model,evidence,expected)

    def test_expert_transport_uses_same_bytes_for_both_paths(self):
        bank = 576 * 1024 * 3 * 256
        def sample(n, wall):
            return dict(bytes=n, seconds=[wall]*7, median_GB_s=n/wall/1e9)
        data = dict(mask="0x5555", gpu="test", experts=256, active=8, rounds=64, projections=3,
                    slab_bytes=576*1024, upload=sample(bank, .02), download=sample(bank, .02),
                    routed_upload=sample(2*bank, .04), routed_cpu=sample(2*bank, .01))
        self.assertIn("4.00×", " ".join(report_cache.transport(data)))
        for bad in (dict(routed_upload=sample(bank, .02)), dict(active=16),
                    dict(routed_cpu=dict(data["routed_cpu"], median_GB_s=0))):
            with self.assertRaises(ValueError):
                report_cache.transport(dict(data, **bad))

    def test_mixed_residency_and_expert_budget(self):
        self.assertEqual([bench_switch.engine("dense", n) for n in bench_switch.LAYERS], ["cpu", "cpu", "cuda"])
        self.assertEqual([bench_switch.engine("experts", n) for n in bench_switch.LAYERS],
                         ["cuda-host", "cuda-host", "cuda"])
        record = dict(engine="cuda-mixed", host_experts=dict(cache_mib=2048, cpu_share=.5),
                      evidence=["CUDA0 model buffer size = 850.14 MiB",
                                "CUDA0 MoE cache size = 2042.75 MiB for 14000 MiB of host experts, 50% of the misses on the CPU"])
        self.assertIn("850.14 | 2048 | 2042.75 | 50%", " ".join(report_desktop.allocations([(record, {})])))
        self.assertEqual(bench_switch.gpu_weights([record]), 850.14)
        record["host_experts"]["cache_mib"] = 1024
        with self.assertRaises(ValueError):
            report_desktop.allocations([(record, {})])

    def test_host_expert_misses_match_the_requested_policy(self):
        lines = ["offloaded 41/41 layers to GPU", "CPU_Mapped model buffer size = 15200.00 MiB"]
        bench.evidence("cuda-host", lines)
        with self.assertRaises(ValueError):
            bench.evidence("cuda-upload", lines)
        lines.append("llama_moe_cache: CUDA0 MoE cache size = 2048.00 MiB for 15200.00 MiB of host experts, 50% of the misses on the CPU")
        bench.evidence("cuda-mixed", lines)
        for name in ("cuda-host", "cuda-upload", "cuda-compute"):
            with self.assertRaises(ValueError):
                bench.evidence(name, lines)

    def test_dspark_graph_switch_rejects_mismatched_choices_and_missing_evidence(self):
        timings=dict(prompt_n=32,predicted_n=8,prompt_ms=320,predicted_per_second=20,
                     draft_n=5,draft_n_accepted=4)
        trial=dict(wall_s=.72,ttft_s=.32,visible_s=.32,itl_median_ms=0,itl_p95_ms=120,itl_max_ms=155,
                   timings=timings,output_sha256="a"*64)
        cell=dict(case="32",inputs=32,outputs=8,trials=[trial],median=bench.summary([trial]),
                  input_sha256="b"*64)
        flags=dict(off=[],direct=["llmcpu DSpark greedy AVX2"],
                   check=["llmcpu DSpark transition checked 200058"]*3)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for mode,extra in flags.items():
                data=dict(model=local.MODELS["inkling2"],name="inkling2",draft_tokens=4,
                          cases=[cell],projection=None,rank=0,chain=mode,shadow=False,
                          weights="auto",batch={},threads=8,mask=None,
                          evidence=["llmcpu Q4_K AVX-VNNI"]+extra)
                (root/f"{mode}.json").write_text(json.dumps(data))
            self.assertIn("matched 3 intermediate choices",bench_spark.render(root))
            with self.assertRaises(ValueError):
                bench_spark.validate(dict(data,evidence=data["evidence"][:1]))
            timings["draft_n_accepted"]=3
            (root/"check.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                bench_spark.render(root)

    def test_dspark_requires_anchor_and_checks_both_candidate_matrices(self):
        prefix="llmcpu DSpark check "
        base=prefix+"2304 4200 0 1"
        bias=prefix+"256 4200 0 0"
        lines=[base]*5+[bias]*4
        stats=bench_projection.spark_coverage(lines)
        self.assertEqual(stats,dict(tests=1,base=5,bias=4,base_kept=21000,
                                    bias_kept=16800,kept=37800,different=0))
        report=dict(name="inkling2",cases=[],draft_tokens=4,coverage=stats,evidence=lines,
                    first_chat=dict(timings=dict(predicted_n=6,draft_n=4)))
        self.assertEqual(bench_projection.validate_shadow(report),stats)
        for incomplete in ([],[base],[bias],lines[1:],[base]*9+[bias]*8,
                           [base]*2+[prefix+"512 4200 0 0"], [base]*2+[prefix+"256 200059 0 1"]):
            with self.assertRaises(ValueError):
                bench_projection.spark_coverage(incomplete)
        with self.assertRaises(ValueError):
            bench_projection.validate_shadow(dict(report,first_chat=dict(timings=dict(predicted_n=6,draft_n=5))))
        changed=lines[1:]+[prefix+"2304 4200 1 1"]
        with self.assertRaises(ValueError):
            bench_projection.validate_shadow(dict(report,evidence=changed,
                                                    coverage=bench_projection.spark_coverage(changed)))

    def test_spark_panels_require_matching_order_and_width(self):
        prefix = ["llmcpu Q4_K AVX-VNNI", "llmcpu recent target logits AVX2",
                  "llmcpu DSpark recent AVX2 4096 2304 201024", "llmcpu DSpark recent AVX2 4096 256 200058"]
        for kind,n,line in (("five",4,"llmcpu DSpark panel AVX-VNNI 5"),
                            ("tiled",7,"llmcpu DSpark tiled AVX-VNNI 8")):
            r=dict(name="inkling2",panel=kind,draft_tokens=n,projection=dict(keep=4096,recent=True),
                   evidence=prefix+[line])
            bench_projection.check_recent(r)
            for bad in (dict(evidence=prefix), dict(draft_tokens=n-1), dict(panel="separate"),
                        dict(evidence=prefix+[line,line])):
                with self.assertRaisesRegex(ValueError,"DSpark panel"):
                    bench_projection.check_recent(dict(r,**bad))

    def test_projection_coverage_counts_only_unique_winners(self):
        lines = ["llmcpu projection check 1 700 0 0 0", "llmcpu projection check 0 800 3 0 1",
                 "llmcpu projection check -1 600 0 0 0", "llmcpu MTP KV catch-up"]
        result = dict(tests=3, hits=1, ambiguous=1, kept=2100, different=3, reserved=0, fixed=1, additional=1)
        self.assertEqual(bench_projection.coverage(lines), result)
        record = dict(evidence=lines, first_chat=dict(timings=dict(predicted_n=1)),
                      cases=[], draft_tokens=3, coverage=result)
        self.assertEqual(bench_projection.validate_shadow(record), result)
        with self.assertRaises(ValueError):
            bench_projection.validate_shadow(dict(record, draft_tokens=2))
        for entries in ([], ["llmcpu projection check 0 234 235 0 1"],
                        ["llmcpu projection check 0 234 0 1 1"], ["llmcpu projection check 2 600 0 0 0"]):
            with self.assertRaises(ValueError):
                bench_projection.coverage(entries)

    def test_command_times_include_only_completed_answers(self):
        record = dict(model="qwen4", engine="cpu-adaptive", trial=1, setup_s=0.3, visible_s=1.2,
                      answer_s=1.3, exit_s=1.5, evidence=["llmcpu mapped x.pack", "llmcpu Q4_K AVX-VNNI"],
                      chat=dict(text="Paris", finish="stop", timings=dict(cache_n=0)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "command.jsonl"
            path.write_text(json.dumps(record))
            self.assertIn("1.200 | 1.300 | 1.500", report_scenarios.commands(path)[-1])
            for bad in [dict(record, exit_s=1.29), dict(record, visible_s=1.31),
                        dict(record, chat=dict(record["chat"], finish="length")), dict(record, trial=2)]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    report_scenarios.commands(path)

    def test_single_session_clock_includes_startup_and_every_answer(self):
        trials = [dict(wall_s=0.2, elapsed_s=1.2, case="city", expected="Paris", text="Paris", finish="stop"),
                  dict(wall_s=0.4, elapsed_s=1.6, case="multiply", expected="98", text="99", finish="stop")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cpu.json"
            path.write_text(json.dumps(dict(setup_s=1., trials=trials)))
            rows = report_scenarios.cumulative([path], ["city", "multiply"])
            self.assertIn("1.20 | 1.60 ×", rows[-2])
            trials[1]["elapsed_s"] = 1.5
            path.write_text(json.dumps(dict(setup_s=1., trials=trials)))
            with self.assertRaises(ValueError):
                report_scenarios.cumulative([path], ["city", "multiply"])

    def test_weight_trace_accounts_for_reuse(self):
        dense = "llmcpu operand b f32 4 8 1 1 4 128 1 40"
        moe = "llmcpu operand a q4_K 256 8 4 2 {n} 4608 {mask} 35"
        lines = [dense, moe.format(n=4, mask="7"), "llmcpu profile 4 weights=2432 MAT=75",
                 moe.format(n=1, mask="3"), "llmcpu profile 1 weights=2304 MAT=35",
                 moe.format(n=1, mask="6"), "llmcpu profile 1 weights=2304 MAT=35"]
        stats = profile_desktop.summarize(lines)
        prompt = stats["prompt"]["matrices"]
        self.assertEqual(prompt["logical_bytes"], 4*128 + 8*1152)
        self.assertEqual(prompt["routed_bytes_once_per_selected_projection_per_call"], 3*1152)
        gen = stats["decode"]["matrices"]
        self.assertEqual(gen["distinct_bytes"], 3*1152)
        self.assertEqual(gen["simulated_weight_hit_bytes_by_mib"][36], 4*1152)
        self.assertEqual(gen["repeated_adjacent_routed_bytes"], 1152)
        self.assertEqual(gen["adjacent_routed_bytes"], 2304)
        self.assertEqual(gen["verification_windows"][2], dict(windows=1, direct=4*1152,
                         grouped=3*1152, routed_direct=4*1152, routed_grouped=3*1152))
        table = report_profile.verification_table({"example": (None, dict(phases=stats))})
        self.assertIn("| 75.0% | 0.000 | 1.50 | 50.0% |", table[-1])
        for mask in ("0", "7", "12"):
            with self.assertRaises(ValueError):
                profile_desktop.summarize([*lines[:2], lines[2], moe.format(n=1, mask=mask), lines[-1]])

    def test_grouped_weight_bytes_count_repeated_visits_and_sliding_windows(self):
        # A shared layer is visited twice per graph. Its first and second
        # calls use different routes. Pooling both together would undercount.
        dense = "llmcpu operand b f32 4 8 1 1 1 128 1 40"
        moe = "llmcpu operand a q4_K 256 8 4 1 1 4608 {} 35"
        lines = [dense, "llmcpu profile 4 weights=128 MAT=40"]
        for first, second in ((1,2), (1,1), (2,1), (2,1)):
            lines.extend((dense, moe.format(first), moe.format(second), "llmcpu profile 1 weights=2432 MAT=110"))
        result = profile_desktop.summarize(lines)
        estimates = result["decode"]["matrices"]["verification_windows"]
        blocks = result["decode"]["matrices"]["verification_blocks"]
        self.assertEqual(blocks[2], dict(windows=2, direct=4*2432, grouped=5*1152+2*128,
                                         routed_direct=8*1152, routed_grouped=5*1152))
        self.assertEqual(blocks[4], estimates[4])
        self.assertNotIn(2, profile_desktop.verification_windows([{}, {}, {}], aligned=True))
        self.assertEqual(estimates[2], dict(windows=3, direct=6*2432, grouped=8*1152+3*128,
                                            routed_direct=12*1152, routed_grouped=8*1152))
        self.assertEqual(estimates[4], dict(windows=1, direct=4*2432, grouped=4*1152+128,
                                            routed_direct=8*1152, routed_grouped=4*1152))
        self.assertEqual(report_profile.acceptance_floor(8, 80, 10), 0.)
        self.assertEqual(report_profile.acceptance_floor(8, 80, 80), 1.)
        self.assertAlmostEqual(report_profile.acceptance_floor(4, 32, 15), .5)
        pairs = {"example": (None, dict(phases=json.loads(json.dumps(result))))}
        self.assertIn("| example | 4 | 1 | 50.0%", report_profile.verification_table(pairs)[-1])
        estimates[4]["routed_grouped"] = 1
        with self.assertRaises(ValueError):
            report_profile.verification_table({"example": (None, dict(phases=result))})
        for args in ((1,1,1), (2,0,0), (4,12,1), (2,1,10)):
            with self.assertRaises(ValueError):
                report_profile.acceptance_floor(*args)
        for widths in ((1,2), (2,2)):
            with self.assertRaises(ValueError):
                profile_desktop.verification_windows([{},{}], widths)

    def test_checker_accepts_exact_little_endian_replay_tokens(self):
        self.assertEqual(check_desktop.replay_bytes([0, 23, 1000, 41236], 2, 2),
                         b"\0\0\0\0\x17\0\0\0\xe8\x03\0\0\x14\xa1\0\0")
        for ids in ([0,1], [0,1,2,3,4], [-1,1,2,3], [True,1,2,3], [1,2,3,2**20]):
            with self.assertRaises(ValueError):
                check_desktop.replay_bytes(ids, 2, 2)
        with self.assertRaises(ValueError):
            check_desktop.replay_bytes([0], None, 1)

    def test_replay_group_cost_and_reference_checks(self):
        self.assertEqual(list(bench_replay.schedule([2,8],2)),
                         [(1,1),(1,2),(1,8),(2,8),(2,2),(2,1)])
        self.assertEqual(list(bench_replay.schedule([64,128,256,512],1,512)),
                         [(1,1),(1,64),(1,128),(1,256),(1,512)])
        for widths in ([],[1],[4,4],[5],[1024]):
            with self.assertRaises(ValueError):
                list(bench_replay.schedule(widths,1))
        with self.assertRaises(ValueError):
            list(bench_replay.schedule([128],1,64))
        self.assertEqual(bench_replay.pools("inkling2",248,64,8),("wide",True))
        self.assertEqual(bench_replay.pools("qwen4",248,64,8),("decode",False))
        self.assertEqual(bench_replay.pools("qwen4",32,128,128),("wide",False))
        self.assertEqual(bench_replay.threshold(4,1.875),"50.0%")
        self.assertEqual(bench_replay.threshold(4,4.1),"no saving")
        with self.assertRaises(ValueError):
            bench_replay.threshold(4,float("nan"))
        args = dict(threads=8,mask="0x5555",weights="adaptive",prefix=128,
                    input_sha256="a"*64,prefix_sha256="b"*64)
        batch = dict(threads=24,mask="0xffff5555",strict=True,min_tokens=192,
                     matrix_rows=64,expert_rows=64,expert_strip=32)
        record = dict(**args, batch_threads=24, batch_mask=batch["mask"], strict=True, batch_min=192,
                      matrix_rows=64,expert_rows=64,expert_strip=32, logits=64000, positions=64,width=1000,
                      top_sha256="c"*64,logits_sha256="d"*64,pool="decode",private=False,round=1)
        block = dict(windows=32,direct=192,grouped=128,routed_direct=128,routed_grouped=96)
        data = dict(**args, name="qwen4", model=local.MODELS["qwen4"], output_sha256="f"*64,
                    steps=64, widths=[2], rounds=1, blocks={"2":block}, batch=batch, runs=[])
        for width in [1,2]:
            trace = ["llmcpu replay 128 64","llmcpu verification order 15"]
            trace += [f"llmcpu verification group {pos} {width} 123" for pos in range(128,192,width)]
            data["runs"].append(dict(record,group=width,evidence=trace))
        bench_replay.validate(data)
        with patch.dict(data, warm=True):
            with self.assertRaisesRegex(ValueError, "warm-up"):
                bench_replay.validate(data)
            for run in data["runs"]:
                run["evidence"].append("llmcpu replay warm 128 64")
            bench_replay.validate(data)
        with self.assertRaisesRegex(ValueError, "warm-up"):
            bench_replay.validate(data)
        for run in data["runs"]:
            run["evidence"].pop()
        for key, value in (("logits_sha256","0"*64), ("input_sha256","0"*64), ("strict",False),
                           ("positions",32), ("batch_mask","0xffff")):
            with patch.dict(data["runs"][-1], {key:value}), self.assertRaises(ValueError):
                bench_replay.validate(data)
        with patch.dict(block,dict(windows=31)), self.assertRaises(ValueError):
            bench_replay.validate(data)

    def test_quantized_activation_stripes(self):
        first = "llmcpu zeros q4_K per-expert 1024 90 64 48 32 128"
        group = "llmcpu profile 1 weights=576 MAT=20"
        graphs, rows = profile_desktop.zero_summary([first, "llmcpu profile 5 weights=576 MAT=20",
                                                     first, first, group, first, group])
        self.assertEqual(graphs, 2)
        self.assertEqual(rows["q4_K per-expert"]["products"], 3072)
        self.assertEqual(rows["q4_K per-expert"]["zero8"], 144)
        for lines in ([first], [group], [first.replace(" 48 ", " 72 "), group],
                      [first.replace(" 48 ", " 47 "), group], [first[:-2], group]):
            with self.assertRaises(ValueError):
                profile_desktop.zero_summary(lines)

    def test_whole_matrix_lru(self):
        cache = profile_desktop.WorkingSet(1)
        size = 512*1024
        self.assertEqual([cache.visit(key, size) for key in "abacb"], [0, 0, size, 0, 0])
        self.assertEqual(cache.visit("a", size*3), 0)
        self.assertEqual(cache.used, 0)
        self.assertEqual(cache.visit("b", size), 0)
        with self.assertRaises(ValueError):
            cache.visit("b", 1)

    def test_complete_logit_rows_and_invalid_streams(self):
        count = sum(check_desktop.CHUNKS)
        header = struct.pack("<3i", 0x4c435055, 3, count)
        vector = struct.pack("<3f", -3.0, 2.0, 1.5)
        meta = struct.pack("<2i", 2, 1)
        data = header + (meta+vector)*count
        summary, rows = check_desktop.read_stream(io.BytesIO(data))
        self.assertEqual(summary["logits"], 3*count)
        self.assertEqual(summary["logits_sha256"], hashlib.sha256(vector*count).hexdigest())
        self.assertEqual(rows, [(1, hashlib.sha256(vector).digest())]*count)
        for invalid in (b"", data[:-1], data+b"extra", b"bad!"+data[4:],
                        header + struct.pack("<2i", -1, 3) + data[20:]):
            with self.assertRaises(ValueError):
                check_desktop.read_stream(io.BytesIO(invalid))

    def test_target_measures_end_time_with_rate_and_latency_ratios(self):
        def cases(ttft, rate, wall, n=4):
            return {("32", n): dict(case="32", input_tokens=32, output_tokens=n, median=dict(
                ttft_s=ttft, predicted_per_second=rate, wall_s=wall))}

        a, b = cases(.2, 10, .5), cases(.04, 50, .10)
        self.assertIn("5.00× | 5.00× | 500.0 | 100.0 | 0.1000 | 5,000.0×",
                      report_desktop.goal_rows(a, b, 1000)[-1])
        one = cases(.2, None, .2, 1)
        self.assertIn("1.00× | — |", report_desktop.goal_rows(one, one, 1000)[-1])
        with self.assertRaises(ValueError):
            report_desktop.goal_rows(one, b, 1000)
        with self.assertRaises(ValueError):
            report_desktop.goal_rows(a, b, 0)

    def test_probe_requires_matching_outputs_and_dispatch(self):
        base = dict(k=5120,m=10240,n=32,type="q6",workers=8,mask="0x5555",plan="base",
                    evidence=[],hash="0"*16,ms=[1.1,1.0,.9])
        sample = dict(base,plan="96x256x2",ms=[.5,.8,.3],
                      evidence=["llmcpu folded Q6_K tiled prompt AVX-VNNI 96x256 separate tail 2"])
        self.assertEqual(bench_tiles.compare([base,sample])[0][-1],2.0)
        for isa in ("AVX2", "AVX-512 VNNI"):
            trace = [sample["evidence"][0].replace("AVX-VNNI", isa)]
            bench_tiles.validate(dict(sample, evidence=trace))
            check_lossless.fold_evidence("cpu-fold6", trace)
            with self.assertRaises(ValueError):
                check_lossless.fold_evidence("cpu", trace)
        for bad in (dict(ms=[float("nan")]), dict(hash="a"*16), dict(plan="96x256x0"),
                    dict(evidence=[]),dict(workers=16),dict(m=5000)):
            with self.assertRaises(ValueError):
                bench_tiles.compare([base,dict(sample,**bad)])
        for invalid in ("1x4x0", "32x2x0", "24x64x17", "24x24x1x3", "32x32x0"):
            with self.assertRaises(ValueError):
                bench_tiles.parse("q6",invalid)
        row = dict(base,type="q4",plan="32x32x0",evidence=["llmcpu 2D Q4_K AVX-VNNI 32x32 tail 0"])
        bench_tiles.validate(row)
        panel = ["llmcpu ordered prompt panel"]
        small = dict(base, type="q8", k=512, m=2048, evidence=panel)
        bench_tiles.validate(small)
        diagonal = panel+["llmcpu diagonal prompt AVX-VNNI"]
        large = dict(small, k=8192, m=260, n=511, evidence=diagonal)
        trial = dict(large, plan="64x64x2", evidence=diagonal+["llmcpu 2D Q8_0 AVX-VNNI 64x64 tail 2"])
        self.assertEqual(bench_tiles.compare([large,trial])[0][-1], 1.0)
        for bad in (dict(large,evidence=panel), dict(small,evidence=diagonal), dict(large,n=6),
                    dict(small,evidence=[]), dict(trial,plan="64x32x2")):
            with self.assertRaises(ValueError):
                bench_tiles.validate(bad)
        for invalid in ("64x128x2", "8x4x0", "4x32x1", "64x63x2"):
            with self.assertRaises(ValueError):
                bench_tiles.parse("q8", invalid)
        plans = ["32x32x0", "64x64x2"]
        self.assertEqual(bench_tiles.sequence(plans, 0), ["base", *plans])
        self.assertEqual(bench_tiles.sequence(plans, 1), [*reversed(plans), "base"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "test.jsonl")
            rows = [dict(r, round=i) for i in (1, 2) for r in (base, sample)]

            def report(items):
                path.write_text("".join(json.dumps(r)+"\n" for r in items))
                return bench_tiles.render([path])

            result = report(rows)
            self.assertIn("6 measurements", result)
            self.assertIn("2.000×", result)
            for bad in (rows[:-1], rows+[rows[0]], [*rows[1:], dict(rows[0], ms=[1.0])]):
                with self.assertRaises(ValueError):
                    report(bad)

    def test_report_verifies_hashes_and_timing_medians(self):
        n = sum(check_desktop.CHUNKS)
        h = "8"*64
        scores = dict(chunks=check_desktop.CHUNKS, model="x", runs=[
            dict(engine=k, positions=n, width=10, logits=10*n,
                 input_sha256=h, top_sha256=h, logits_sha256=h,
                 evidence=["llmcpu Q4_K stock" if k == "stock" else "llmcpu Q4_K AVX-VNNI"],
                 different_logit_rows=[], different_top_positions=[], threads=8, batch_threads=8)
            for k in ("stock", "cpu", "tuned")])
        vocab = dict(model="x", tokens=10, merges=2, median_ms={"stock": 2., "cpu": 1.},
                     runs={"stock": [dict(sha256=h, load_ms=2., evidence=[])],
                           "cpu": [dict(sha256=h, load_ms=1., evidence=["llmcpu parallel BPE vocabulary"])]})
        greedy = dict(model="x", verified=2, steps=2, scan_median_us=1, chain_median_us=3,
                      scan_then_chain_us=[[1, 2], [1, 4]])
        self.assertEqual(report_checks.validate(scores, vocab, greedy)["scores"], 10*n)
        for record, key, wrong in ((scores["runs"][2], "logits_sha256", "a"*64),
                                   (scores["runs"][0], "threads", 12),
                                   (vocab["runs"]["cpu"][0], "load_ms", 3),
                                   (greedy, "verified", 3), (greedy, "scan_median_us", 4)):
            with patch.dict(record, {key: wrong}), self.assertRaises(ValueError):
                report_checks.validate(scores, vocab, greedy)

    def test_parallel_start_requires_compatible_prepared_targets(self):
        models = {name: Path(file) for name, file in local.MODELS.items()}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(cache, "directory", return_value=Path(directory)):
                self.assertTrue(local.can_group(models))
                self.assertTrue(local.can_group(models, "packed"))
                self.assertFalse(local.can_group(models, draft="suffix"))
                self.assertFalse(local.can_group(models, "repack"))
                self.assertFalse(local.can_group({"one": models["qwen4"]}))
                self.assertFalse(local.can_group(dict(models, custom=Path("extra.gguf"))))
            with patch.object(cache, "directory", return_value=Path(directory) / "missing"):
                self.assertFalse(local.can_group(models))

    def test_group_loader_releases_all_models_on_error(self):
        for parallel in (False, True):
            closed = []
            @contextlib.contextmanager
            def server(name):
                if name == "broken":
                    raise RuntimeError("load failure")
                try:
                    yield name
                finally:
                    closed.append(name)

            with contextlib.ExitStack() as stack:
                group = {key: server(key) for key in ("a", "b", "c")}
                self.assertEqual(local.open_group(stack, group, parallel), {k: k for k in group})
                self.assertEqual(closed, [])
            self.assertEqual(sorted(closed), ["a", "b", "c"])
            closed.clear()
            with self.assertRaisesRegex(RuntimeError, "load failure"), contextlib.ExitStack() as stack:
                local.open_group(stack, {k: server(k) for k in ("a", "broken", "c")}, parallel)
            self.assertEqual(sorted(closed), ["a", "c"] if parallel else ["a"])

    def test_rotation_has_different_tasks_on_each_model(self):
        items = list(bench_switch.questions())
        self.assertEqual(len(items), 9)
        self.assertEqual(len({(m, k) for m, k, _, _ in items}), 9)
        self.assertTrue(all(a[0] != b[0] for a, b in zip(items, items[1:])))

    def test_wide_screen_claim_requires_both_dispatches(self):
        engine="cpu-extrapolate-quad-511"
        self.assertIn(engine,bench_rewrite.LONG_ENGINES)
        lines=["llmcpu bounded greedy AVX-VNNI","llmcpu four-column vocabulary screen AVX-VNNI",
               "llmcpu fitted vocabulary estimates","llmcpu 3-bit screen AVX-VNNI",
               "llmcpu vocabulary subspace rank 8","llmcpu vocabulary cache block 16",
               "llmcpu balanced vocabulary AVX2"]
        bench_rewrite.check_engine(engine,lines)
        for missing in lines:
            with self.assertRaises(ValueError):
                bench_rewrite.check_engine(engine,[v for v in lines if v!=missing])
        with self.assertRaises(ValueError):
            bench_rewrite.check_engine("cpu-extrapolate-511",lines)

    def test_rewrites_use_the_named_neural_head_and_target_settings(self):
        for engine in bench.SPANS:
            name="inkling2" if engine.startswith("cpu-block") else "qwen4"
            model=Path(local.MODELS[name])
            args=SimpleNamespace(ctx=4096,wide=True,tuned_ops=True)
            with self.subTest(engine=engine), patch.object(bench_rewrite,"resolve_model",return_value=model), \
                    patch.object(bench_rewrite,"cpu_options",return_value=(8,None)), \
                    patch.object(bench_rewrite,"running",side_effect=InterruptedError) as launch, \
                    patch.object(bench_answers,"resolve_model",return_value=model), \
                    patch.object(bench_answers,"cpu_options",return_value=(8,None)), \
                    patch.object(bench_answers,"running",side_effect=InterruptedError) as control:
                with self.assertRaises(InterruptedError):
                    bench_rewrite.run(name,engine,args)
                with self.assertRaises(InterruptedError):
                    bench_answers.test(name,engine,4096,1536,False,False,tuned_ops=True)
                options=launch.call_args.kwargs
                self.assertTrue(options["record_ids"])
                for key in ("draft","draft_tokens","draft_span","draft_block","draft_recent","draft_scan",
                            "draft_trim","draft_budget","draft_adaptive","draft_lookup_min","tuned_ops",
                            "lossless_floats","palette_experts","dense_layout","screen_vocab"):
                    self.assertEqual(options[key],control.call_args.kwargs[key],key)

    def test_wide_verification_is_attributed_to_the_actual_request(self):
        trials = [dict(timings=dict(predicted_n=n)) for n in (2,3)]
        token = "llmcpu delivered 1"
        trace = [token,token,"llmcpu verified batch 512",token,token,
                 "llmcpu verified batch 256","llmcpu verified batch 3",token,token]
        bench_rewrite.capture_widths(trials,trace,1)
        self.assertEqual([t["verified_batches"] for t in trials],[[512],[256,3]])
        for bad in (trace[:-1],trace+["llmcpu verified batch 22"],
                    trace[:2]+["llmcpu verified batch 513"]+trace[3:]):
            with self.assertRaises(ValueError):
                bench_rewrite.capture_widths(trials,bad,1)

    def test_wide_answers_must_match_the_complete_cpu_output(self):
        tasks = list(bench_rewrite.tasks(wide=True))
        self.assertEqual(len(tasks),2)
        self.assertIn("revision B",tasks[0][2])
        self.assertEqual(len(tasks[1][2].splitlines()),80)
        self.assertTrue(tasks[1][2].endswith("Port_088,4448"))
        with self.assertRaises(ValueError):
            list(bench_rewrite.tasks(sequences=True,wide=True))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            engines=["cpu","cpu-splice-511"]
            for variant in engines:
                rows=[]
                for case,prompt,expected in tasks:
                    self.assertNotIn(expected,prompt)
                    self.assertFalse(bench_rewrite.check(case,dict(text=expected[:-1],finish="stop"),expected))
                    rows.append(dict(case=case,trial=1,passed=True,text=expected,finish="stop",
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),output_sha256="2"*64,
                        timings=dict(prompt_n=721,predicted_n=830,predicted_per_second=30),
                        verified_batches=[512] if variant!="cpu" else [],
                        ttft_s=0.4,visible_s=0.42,wall_s=31))
                record=dict(model=local.MODELS["qwen4"],variant=variant,steps=1536,ctx=4096,
                            draft_tokens=511 if variant!="cpu" else None,wide=True,
                            trials=rows,evidence=["llmcpu Q4_K AVX-VNNI"])
                path=folder/("qwen4-"+variant+".json")
                path.write_text(json.dumps(record))
            def read():
                return bench_rewrite.report(folder,["qwen4"],engines,wide=True)
            self.assertIn("| 512 |",read())
            for t in rows:
                t.update(output_chunks=612,chunk_gap_max_ms=1700.)
            path.write_text(json.dumps(record))
            self.assertIn("| 612 | 1700.0 |",read())
            for change in (dict(output_chunks=0),dict(output_chunks=1),dict(chunk_gap_max_ms=-1),
                           dict(chunk_gap_max_ms=40000),dict(chunk_gap_max_ms=None)):
                with patch.dict(rows[-1],change), self.assertRaisesRegex(ValueError,"streaming pause"):
                    path.write_text(json.dumps(record))
                    read()
            rows[-1]["verified_batches"]=[513]
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,"target verification batches"):
                read()

    def test_sequence_output_and_delivered_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            engines=["cpu","cpu-extrapolate"]
            tasks=list(bench_rewrite.tasks(sequences=True))
            self.assertEqual([t[0] for t in tasks],["labels","squares","exception"])
            self.assertIn("Port_009,4132",tasks[0][2])
            self.assertIn("30,900",tasks[1][2])
            self.assertNotIn("Station 17 ",tasks[2][2])
            for variant in engines:
                rows=[]
                for case,prompt,expected in tasks:
                    self.assertNotIn(expected,prompt)
                    self.assertFalse(bench_rewrite.check(case,dict(text=expected+"x",finish="stop"),expected))
                    rows.append(dict(case=case,trial=1,passed=True,text=expected,finish="stop",
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),output_sha256="3"*64,
                        timings=dict(prompt_n=144,predicted_n=256,predicted_per_second=30),
                        ttft_s=0.3,visible_s=0.31,wall_s=9))
                evidence=["llmcpu Q4_K AVX-VNNI"]
                if variant!="cpu":
                    evidence+=["llmcpu sequence drafter","llmcpu finite differences AVX2 2 4"]
                record=dict(model=local.MODELS["qwen4"],variant=variant,steps=640,ctx=4096,
                            trials=rows,sequences=True,evidence=evidence)
                path=folder/("qwen4-"+variant+".json")
                path.write_text(json.dumps(record))
            def read():
                return bench_rewrite.report(folder,["qwen4"],engines,sequences=True)
            self.assertIn("| exception | cpu-extrapolate | 1/1 | 1/1 |",read())
            rows[1]["output_sha256"]="4"*64
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,"changed a CPU answer"):
                read()
            rows[1]["output_sha256"]="3"*64
            evidence.pop()
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,"Missing numerical"):
                read()

    def test_long_edits_check_both_changes_and_preserve_line_breaks(self):
        [(header, _, revision), (late, _, corrected)] = list(bench_rewrite.tasks(True))
        self.assertEqual(header, "revision")
        self.assertEqual(late, "late")
        self.assertGreater(len(revision.split()), 250)
        self.assertEqual(revision.replace("coarse gravel","smooth pebbles"),corrected)
        self.assertNotEqual(revision,corrected)
        for name,text in ((header,revision),(late,corrected)):
            result = dict(text=text, finish="stop")
            self.assertTrue(bench_rewrite.check(name,result,text))
            self.assertFalse(bench_rewrite.check(name,dict(result,finish="length"),text))
            self.assertFalse(bench_rewrite.check(name,dict(result,text=text.replace("\n"," ")),text))
        self.assertFalse(bench_rewrite.check(late,dict(text=revision,finish="stop"),corrected))

    def test_rewrite_report_separates_text_identity_and_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for variant in ("cpu", "cpu-splice"):
                trials = []
                for case, prompt, expected in bench_rewrite.tasks(True):
                    text = expected
                    if case == "late":
                        text = text[:42]
                    elif variant == "cpu-splice":
                        text = "\x60\x60\x60text\n" + text + "\n\x60\x60\x60"
                    trials.append(dict(case=case, trial=1, passed=case!="late", text=text,
                                       finish="stop" if case!="late" else "length",
                                       prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                       timings=dict(prompt_n=410,predicted_n=334,predicted_per_second=24),
                                       ttft_s=0.9, visible_s=1.2, wall_s=15))
                record = dict(model=local.MODELS["inkling2"],variant=variant,ctx=4096,steps=1024,
                              answer_only=True,long_spans=True,trials=trials,evidence=["llmcpu Q4_K AVX-VNNI"])
                (folder/("inkling2-"+variant+".json")).write_text(json.dumps(record),encoding="utf-8")
            report = bench_rewrite.report(folder,["inkling2"],["cpu","cpu-splice"],True,True)
            self.assertIn("| revision | cpu-splice | 1/1 | 0/1 |", report)
            self.assertIn("| late | cpu-splice | 0/1 | 1/1 |", report)
            with self.assertRaises(ValueError):
                bench_rewrite.report(folder,["inkling2"],["cpu"],True)
            with self.assertRaises(ValueError):
                bench_rewrite.report(folder,["qwen4"],["cpu"],True,True)

    def test_rewrite_grades_the_entire_result(self):
        for case, prompt, expected in bench_rewrite.tasks():
            self.assertNotEqual(prompt, expected)
            def grade(value, finish="stop"):
                return bench_rewrite.check(case, dict(text=value, finish=finish), expected)
            self.assertTrue(grade(expected))
            self.assertFalse(grade(expected, "length"))
            self.assertFalse(grade(expected+"\nextra()"))
            if case not in ("replace", "schedule"):
                fence = chr(96)*3
                self.assertTrue(grade(fence+"python\n"+expected.strip()+"\n"+fence))
                self.assertFalse(grade("not valid python ["))
                self.assertFalse(grade(expected.replace("return", "yield", 1)))
            else:
                needle = "Station 11" if case == "schedule" else "field team"
                self.assertFalse(grade(expected.replace(needle, "bad value", 1)))
                self.assertFalse(grade(expected.replace("\n", " ", 1)))

    def test_strict_and_final_value_scoring(self):
        expected = "[1,16,49]"
        for answer, stop, score in (("[1, 16, 49]", "stop", True),
                                    ("Answer is [1, 16, 49]", "stop", True),
                                    ("[1, 16, 49] then [1, 2]", "stop", False),
                                    ("[1,16,49]", "length", False)):
            result = dict(text=answer, finish=stop)
            self.assertEqual(report_scenarios.correct_value("code", result, expected), score)

    def test_native_operator_timings_need_consistent_results_and_complete_checks(self):
        raw = Path(__file__).resolve().parents[1] / "results" / "desktop" / "cache" / "operators"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "operators"
            shutil.copytree(raw, root)
            table = "\n".join(report_cache.operator_times(root))
            for mask in ("0x5555", "0xff0000"):
                self.assertIn(f"{mask} | Top 10 of 248,320", table)
                self.assertIn(f"{mask} | Filter 248,320", table)
            for op, old, new in (("lists", "115.848", "1.0"), ("kv", "case 1:", "case 6:"),
                                 ("gate", "255861824", "255861820"), ("top-k", "8 of 128", "8 of 64")):
                path = root / f"0x5555-{op}.txt"
                original = path.read_text(encoding="utf-8")
                self.assertIn(old, original)
                path.write_text(original.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(ValueError):
                    report_cache.operator_times(root)
                path.write_text(original, encoding="utf-8")

    def test_latency_evidence_needs_a_full_cycle_and_true_median(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.json"
            sample = dict(kib_per_worker=16, loads=256, ns=[1, 2, 3, 4, 5], median_ns=3)
            data = dict(mask="0x5", threads=2, line_bytes=64, sizes=[sample])
            path.write_text(json.dumps(data))
            self.assertEqual(report_cache.latency(path), {16: 3})
            for change in (dict(loads=255), dict(median_ns=2), dict(ns=[1, 2])):
                data["sizes"] = [dict(sample, **change)]
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    report_cache.latency(path)


class AutomaticQwenChat(unittest.TestCase):
    def run_chat(self, *options, name="qwen3-0.6b", workers=4, prompt="How?", platform="linux",
                 filename=None, size=None, prepared=False, env=None):
        alias = "qwen3-0.6b"

        class Package(type(Path())):
            def stat(self):
                expected = local.fetch_desktop.SINGLE_FILE_BYTES[alias]
                return SimpleNamespace(st_size=expected if size is None else size)

        model = Package(filename or local.MODEL_FILES[alias])
        argv = ["local.py", name, *([prompt] if prompt else []), *options]
        # Stop at the real launch boundary, before a server or model is needed.
        class Launch(Exception):
            pass

        def choose(path, requested, mask):
            return (workers if requested is None else requested), mask

        with patch.object(sys, "argv", argv), patch.dict(os.environ, env or {}, clear=True), \
                patch.object(sys, "platform", platform), patch.object(local, "resolve_model", return_value=model), \
                patch.object(local, "cpu_options", side_effect=choose), patch.object(cache, "directory") as directory, \
                patch.object(local, "running", side_effect=Launch) as start, self.assertRaises(Launch):
            directory.return_value.is_dir.return_value = prepared
            local.main()
        start.assert_called_once()
        return start.call_args

    def test_default_chat_keeps_pools_layout_and_context(self):
        with patch.dict(os.environ, {"LLMCPU_KV512": "0"}):
            for prompt in (None, "What is a cache?"):
                for workers in (3, 4):
                    with self.subTest(prompt=prompt, workers=workers):
                        auto = self.run_chat(prompt=prompt, workers=workers)
                        plain = self.run_chat("--plain-ops", prompt=prompt, workers=workers)
                        explicit = self.run_chat("--tuned-ops", prompt=prompt, workers=workers)
                        self.assertEqual(auto, explicit)
                        self.assertIs(auto.kwargs["tuned_ops"], True)
                        self.assertIs(plain.kwargs["tuned_ops"], False)
                        self.assertEqual(auto.args, plain.args)
                        self.assertIs(plain.kwargs["kv_pages"], False)
                        self.assertEqual(dict(auto.kwargs, kv_pages=False), dict(plain.kwargs, tuned_ops=True))
                        self.assertEqual(auto.args[1:4], ("cpu", workers, 4096))
                        self.assertEqual(auto.kwargs["weights"], "auto")
                        self.assertIsNone(auto.kwargs["ubatch_size"])
                        self.assertIs(auto.kwargs["one_shot"], bool(prompt))
            self.assertEqual(os.environ["LLMCPU_KV512"], "0")
        for layout, ctx in (("repack", "2048"), ("mapped", "8192")):
            args = ["--threads", "3", "--batch-threads", "3", "--mask", "0x15", "--steps", "8",
                    "--weights", layout, "--ctx", ctx, "--context-file", __file__]
            auto = self.run_chat(*args, prepared=True)
            self.assertIs(auto.kwargs["tuned_ops"], True)
            self.assertEqual(auto, self.run_chat(*args, "--tuned-ops", prepared=True))
            self.assertEqual(auto.kwargs["weights"], layout)

    def test_short_chat_pages(self):
        with patch.object(os, "uname", create=True, return_value=SimpleNamespace(machine="x86_64")):
            for n in (3, 4):
                for ctx in ("4096", "8192"):
                    opts = ("--threads", str(n), "--batch-threads", str(n), "--ctx", ctx)
                    for mode in ("auto", "repack"):
                        for flags in ((), ("--tuned-ops",)):
                            result = self.run_chat(*opts, "--weights", mode, *flags, prompt="é"*64)
                            self.assertIs(result.kwargs["kv_pages"], True)
                    self.assertIs(self.run_chat(*opts, "--plain-ops").kwargs["kv_pages"], False)
            for options in (("--ctx", "2048"), ("--steps", "513"), ("--weights", "mapped"),
                            ("--batch-threads", "3"), ("--threads", "5"), ("--threads", "2"),
                            ("--mask", "0"), ("--batch-mask", "0x15"), ("--bench", "1"),
                            ("--context-file", __file__), ("--backend", "stock"),
                            ("--ubatch-size", "128"), ("--draft", "suffix")):
                with self.subTest(options=options):
                    self.assertIs(self.run_chat(*options, "--tuned-ops").kwargs["kv_pages"], False)
            for setting in (dict(prepared=True), dict(size=1), dict(platform="win32"), dict(prompt=None),
                            dict(prompt="é"*64+"a"), dict(prompt="a"*129), dict(prompt="\udc80"),
                            dict(env={"LLMCPU_KV_PAGES":"0"}), dict(env={"GGML_TEST":"1"}),
                            dict(env={"LLAMA_TEST":"1"})):
                with self.subTest(setting=setting):
                    self.assertIs(self.run_chat("--tuned-ops", **setting).kwargs["kv_pages"], False)
        with patch.object(os, "uname", create=True, return_value=SimpleNamespace(machine="aarch64")):
            self.assertIs(self.run_chat().kwargs["kv_pages"], False)

    def test_chat_controls_keep_original_operators(self):
        for options in ("--plain-ops", "--bench 1", "--server custom", "--backend stock", "--backend cuda",
                        "--threads 2", "--threads 5", "--batch-threads 3", "--batch-mask 0x15", "--ctx 1024",
                        "--ctx 16384", "--ubatch-size 256", "--batch-min 8", "--weights resident", "--think",
                        "--draft suffix", "--schema " + str(Path(__file__).parent / "qwen/string-list.json")):
            with self.subTest(options=options):
                self.assertIs(self.run_chat(*options.split(maxsplit=1)).kwargs["tuned_ops"], False)
        for setting in (dict(workers=1), dict(workers=8), dict(prepared=True), dict(platform="win32"),
                        dict(size=1), dict(filename="other.gguf"), dict(name="qwen3-4b"), dict(name="granite-moe"),
                        dict(name=local.MODEL_FILES["qwen3-0.6b"])):
            with self.subTest(setting=setting):
                self.assertIs(self.run_chat(**setting).kwargs["tuned_ops"], False)

    def test_chat_environment_preserves_controls_and_explicit_requests(self):
        for key in ("LLMCPU_REPORT_COMMAND", "LLMCPU_AVX512", "LLMCPU_FA512_MASK", "LLMCPU_KV512",
                    "LLMCPU_TEST", "GGML_TEST", "LLAMA_TEST"):
            with self.subTest(key=key):
                self.assertIs(self.run_chat(env={key: "1"}).kwargs["tuned_ops"], False)
                self.assertIs(self.run_chat("--tuned-ops", env={key: "1"}).kwargs["tuned_ops"], True)
        self.assertIs(self.run_chat(env={"LLMCPU_FA512": "0"}).kwargs["tuned_ops"], False)
        for option in ("--tuned-ops", "--low-latency"):
            with self.subTest(option=option), patch.object(sys, "argv", ["local.py", "qwen3-0.6b", "--plain-ops", option]), \
                    patch.object(sys, "stderr", io.StringIO()) as err, patch.object(local, "resolve_model") as resolve, \
                    self.assertRaises(SystemExit) as stop:
                local.main()
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--plain-ops", err.getvalue().splitlines()[-1])
            resolve.assert_not_called()


class ChatSession(unittest.TestCase):
    def test_switches_keep_independent_histories(self):
        clients = {"a": (None, 1), "b": (None, 2)}
        prompts = []

        def generate(client, messages, steps, **kwargs):
            prompts.append((client, [m["content"] for m in messages]))
            return {"text": str(client)}

        args = SimpleNamespace(cache_document=False, answer_only=False, steps=10)
        commands = ["one", "/model b", "two", "/model a", "three", "/clear", "four",
                    "/model b", "five", "/quit"]
        with patch.object(local, "chat", side_effect=generate), patch("builtins.input", side_effect=commands):
            local.interactive(clients, "a", args, "", None)
        self.assertEqual(prompts, [(1, ["one"]), (2, ["two"]), (1, ["one", "1", "three"]),
                                   (1, ["four"]), (2, ["two", "2", "five"])])

    def test_lookup_options(self):
        self.assertEqual(local.SUFFIX_LIMIT, 511)
        for mode in local.LOOKUP_DRAFTS:
            self.assertEqual(local.draft_options(Path("model.gguf"), mode, local.SUFFIX_LIMIT)[-1], "511")
            for count, minimum in [(0, 1), (512, 1), (1, 0), (1, 33)]:
                with self.assertRaises(ValueError):
                    local.draft_options(Path("model.gguf"), mode, count, minimum)
            options = local.draft_options(Path("model.gguf"), mode, 31)
            self.assertEqual(options, ["--spec-type", "ngram-simple",
                                       "--spec-ngram-simple-size-n", "6", "--spec-ngram-simple-size-m", "31"])

    def test_edit_replay_is_limited_by_state_kind(self):
        for name, file in local.MODELS.items():
            model = Path(file)
            self.assertEqual(local.default_proposals(model, "splice"), 127)
            self.assertEqual(local.default_proposals(model, "extrapolate"), 127)
            self.assertEqual(local.default_proposals(model, "edit"), 31)
            self.assertEqual(local.draft_replay(model, 511, {}), 31)
            self.assertEqual(local.draft_replay(model, 511, {"LLMCPU_EDIT_REPLAY":"255"}),
                             31 if name == "inkling2" else 255)
            self.assertEqual(local.draft_replay(model, 255, {"LLMCPU_EDIT_REPLAY": "255"}),
                             31 if name == "inkling2" else 255)
            self.assertEqual(local.draft_replay(model, 16, {"LLMCPU_EDIT_REPLAY": "63"}), 16)
            with self.assertRaises(ValueError):
                local.draft_replay(model, 255, {"LLMCPU_EDIT_REPLAY": "256"})

    def test_consensus_and_neural_extensions(self):
        model = Path(local.MODELS["qwen4"])
        self.assertEqual(local.draft_options(model, "consensus", 127, 8),
                         local.draft_options(model, "edit", 127, 8))
        env = {"LLMCPU_DRAFT_EXTEND": "1"}
        local.extension_options(env, "stock", None, None, False)
        self.assertFalse(env)
        local.extension_options(env, "cpu", None, "hybrid", True)
        self.assertEqual(env, {"LLMCPU_DRAFT_EXTEND": "1"})
        for backend,server,draft in (("cuda",None,"hybrid"),("cpu","external","hybrid"),
                                     ("cpu",None,"mtp"),("cpu",None,"consensus")):
            with self.assertRaises(ValueError):
                local.extension_options(env, backend, server, draft, True)
            self.assertFalse(env)

    def test_low_latency_preset_uses_only_present_local_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(local, "ROOT", root), patch.object(local, "LM", root/"lm"):
                for name,filename in local.MODELS.items():
                    model=Path(filename)
                    if name!="qwen38":
                        self.assertEqual(local.low_latency_draft(model,128),{})
                        file,_=local.HEAD_FILES[filename]
                        (root/"models").mkdir(exist_ok=True)
                        (root/"models"/file).touch()
                    plan=local.low_latency_draft(model,128)
                    self.assertEqual(plan["draft"],"hybrid")
                    self.assertEqual(plan["draft_span"],511)
                    self.assertEqual(plan["draft_tokens"],7 if name=="inkling2" else 15)
                    self.assertEqual(plan["draft_block"],name=="inkling2")
                    self.assertEqual(plan["draft_trim"],name!="inkling2")
                    self.assertEqual(local.low_latency_draft(model,8),{})
                second=root/"lm"/"models"
                second.mkdir(parents=True)
                (second/local.HEAD_FILES[local.MODELS["qwen4"]][0]).touch()
                with self.assertRaises(ValueError):
                    local.low_latency_draft(Path(local.MODELS["qwen4"]),64)

    def test_low_latency_preset_preserves_manual_and_direct_requests(self):
        model=Path(local.MODELS["qwen38"])
        base=dict(steps=64,backend="cpu",server=None,think=False,keep_models=[],cache_document=False,
                  schema=None,draft=None,draft_rank=None,draft_joint=None,draft_candidates=None,
                  draft_span=None,draft_tokens=None)
        for option in ("think","cache_document","schema","keep_models","draft"):
            args=SimpleNamespace(**dict(base,**{option:"explicit"}))
            local.apply_latency_preset(args,model)
            self.assertTrue(args.tuned_ops)
            self.assertEqual(args.draft,"explicit" if option=="draft" else None)
        for change in (dict(server="external"),dict(backend="cuda"),dict(draft_rank=64)):
            with self.assertRaises(ValueError):
                local.apply_latency_preset(SimpleNamespace(**dict(base,**change)),model)
        args=SimpleNamespace(**dict(base,draft_span=127,draft_tokens=3))
        local.apply_latency_preset(args,model)
        self.assertEqual((args.draft,args.draft_span,args.draft_tokens),("hybrid",127,3))

    def test_low_latency_assets_follow_model_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(local.prepare_dense,"location",return_value=root), \
                 patch.object(local.prepare_screen,"location",return_value=root), \
                 patch.object(local.prepare_palette,"location",return_value=root):
                for model in ("qwen4","inkling2"):
                    path=Path(local.MODELS[model])
                    self.assertEqual(local.latency_assets(path),((True,False,None),False))
                (root/"manifest.json").touch()
                for name,filename in local.MODELS.items():
                    path=Path(filename)
                    layout,screened=local.latency_assets(path)
                    self.assertEqual(layout,local.exact_layout(path))
                    self.assertEqual(screened,"fit" if name!="qwen38" else False)

    def test_hybrid_proposes_a_long_match_before_using_the_short_head(self):
        for name in local.MODELS:
            with patch.object(local, "unique_model", return_value=Path("draft.gguf")) as resolve:
                opts = local.draft_options(Path(local.MODELS[name]), "hybrid", 3, 5)
            head = "dspark" if name == "inkling2" else "mtp"
            self.assertEqual(opts[:4], ["--spec-type", f"ngram-simple,draft-{head}", "--spec-draft-n-max", "3"])
            self.assertEqual(opts[-4:], ["--spec-ngram-simple-size-n", "5", "--spec-ngram-simple-size-m", "31"])
            self.assertEqual("--spec-draft-model" in opts, name != "qwen38")
            self.assertEqual(resolve.call_count, int(name != "qwen38"))
        with self.assertRaises(ValueError):
            local.draft_options(Path("unknown.gguf"), "hybrid", 2)

    def test_wide_hybrid_keeps_the_neural_limit_independent(self):
        with patch.object(local, "unique_model", return_value=Path("draft.gguf")):
            for name, filename in local.MODELS.items():
                model = Path(filename)
                cap = 7 if name == "inkling2" else 15
                for count in (3, cap):
                    opts = local.draft_options(model, "hybrid", count, 5, 511)
                    self.assertEqual(opts[opts.index("--spec-draft-n-max") + 1], str(count))
                    self.assertEqual(opts[-4:], ["--spec-ngram-simple-size-n", "5",
                                                "--spec-ngram-simple-size-m", "511"])
                    for span in (0, count - 1, 512):
                        with self.assertRaisesRegex(ValueError, "draft-span"):
                            local.draft_options(model, "hybrid", count, span=span)
                with self.assertRaises(ValueError):
                    local.draft_options(model, "hybrid", cap + 1, span=511)
                for kind in (None, "mtp", "dspark", "edit", "extrapolate"):
                    with self.assertRaisesRegex(ValueError, "draft-span"):
                        local.draft_options(model, kind, 3, span=511)

    def test_answer_comparison_dispatches_named_draft_modes(self):
        cases = [("inkling2", "cpu-block-recent-adaptive", "dspark", 7, True, True, True, None),
                 ("inkling2", "cpu-block-recent-margin", "dspark", 7, True, True, "margin", None),
                 ("inkling2", "cpu-block", "dspark", 7, False, True, False, None),
                 ("inkling2", "cpu-hybrid-span-recent", "hybrid", 4, True, False, False, 511),
                 ("qwen4", "cpu-hybrid-span", "hybrid", 3, False, False, False, 511),
                 ("qwen38", "cpu-budget-long", "mtp", 15, False, False, False, None),
                 ("qwen4", "cpu-trim-pack-long-fit", "mtp", 15, True, False, False, None),
                 ("inkling2", "cpu-block-pack-fit", "dspark", 7, True, True, False, None),
                 ("qwen4", "cpu-pack-hybrid-fit", "hybrid", 3, True, False, False, 511),
                 ("qwen4", "cpu-trim-pack-span-fit", "hybrid", 7, True, False, False, 511),
                 ("qwen4", "cpu-trim-pack-span-long-fit", "hybrid", 15, True, False, False, 511),
                 ("qwen38", "cpu-trim-span-long-recent", "hybrid", 15, True, False, False, 511),
                 ("inkling2", "cpu-block-pack-span-fit", "hybrid", 7, True, True, False, 511),
                 ("inkling2", "cpu-block-pack-span-fit-adaptive", "hybrid", 7, True, True, True, 511),
                 ("inkling2", "cpu-block-pack-span-fit-margin", "hybrid", 7, True, True, "margin", 511),
                 ("inkling2", "cpu-block-pack-span-fit-strict", "hybrid", 7, True, True, False, 511),
                 ("inkling2", "cpu-block-pack-span-fit-strict-odds", "hybrid", 7, True, True, "odds", 511),
                 ("inkling2", "cpu-block-pack-span-fit-odds", "hybrid", 7, True, True, "odds", 511),
                 ("qwen4", "cpu-trim-pack-span-long-fit-margin", "hybrid", 15, True, False, "margin", 511),
                 ("inkling2", "cpu-pack-recent-fit", "dspark", 4, True, False, False, None)]
        for name, engine, draft, count, recent, block, adaptive, span in cases:
            model = Path(local.MODELS[name])
            with self.subTest(engine=engine), patch.object(bench_answers, "resolve_model", return_value=model), \
                    patch.object(bench_answers, "cpu_options", return_value=(8, None)), \
                    patch.object(bench_answers, "running", side_effect=InterruptedError) as launch:
                with self.assertRaises(InterruptedError):
                    bench_answers.test(name, engine, 4096, 64, False, False)
                opts = launch.call_args.kwargs
                self.assertEqual((opts["draft"], opts["draft_tokens"], opts["draft_recent"],
                                  opts["draft_block"], opts["draft_adaptive"], opts["draft_span"]),
                                 (draft, count, recent, block, adaptive, span))
                self.assertEqual(opts["draft_budget"], block or count==15 or engine.startswith("cpu-trim"))
                self.assertEqual(opts["draft_trim"],engine.startswith("cpu-trim"))
                self.assertEqual(opts["draft_lookup_min"],16 if "-strict" in engine else None)
                if engine in bench.PACKED_DRAFTS:
                    self.assertEqual(opts["screen_vocab"],"fit")
                    self.assertTrue(opts["draft_scan"])
                    self.assertEqual((opts["lossless_floats"],opts["palette_experts"],opts["dense_layout"]),
                                     local.exact_layout(model))


class TunedDenseChat(unittest.TestCase):
    q2 = "qwen2.5-1.5b"
    q3 = "qwen3-4b"
    key = "LLMCPU_Q4_GEMV4"

    def capture(self, alias, *options, prompt="hello", size=None, filename=None, env=None, workers=3):
        class Package(type(Path())):
            def stat(self):
                return SimpleNamespace(st_size=local.fetch_desktop.SINGLE_FILE_BYTES[alias] if size is None else size)

        class Stop(Exception):
            pass

        model = Package(filename or local.MODEL_FILES[alias])
        argv = ["local.py", alias, *([prompt] if prompt else []), *options]
        with patch.object(sys, "argv", argv), patch.object(local, "resolve_model", return_value=model), \
                patch.dict(os.environ, env or {}, clear=True), patch.object(local, "tuned_host", return_value=False), \
                patch.object(local, "cpu_options", return_value=(workers, None)), \
                patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(local.socket, "socket") as sock, \
                patch.object(local.subprocess, "Popen", side_effect=Stop) as start, \
                self.assertRaises(Stop):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            local.main()
        start.assert_called_once()
        return start.call_args.args[0], start.call_args.kwargs["env"]

    def test_page_policy_in_child_environment(self):
        key = "LLMCPU_KV_PAGES"
        with patch.object(sys, "platform", "linux"), \
                patch.object(os, "uname", create=True, return_value=SimpleNamespace(machine="x86_64")):
            for alias in (self.q2, self.q3):
                for mode in ("mapped", "auto"):
                    for ctx in ("4096", "8192"):
                        _, env = self.capture(alias, "--tuned-ops", "--weights", mode, "--ctx", ctx)
                        self.assertEqual(env[key], "1")
                for settings in (dict(workers=4), dict(prompt=None), dict(prompt="a"*129),
                                 dict(env={"GGML_TEST":"1"}), dict(env={"LLAMA_TEST":"1"}),
                                 dict(env={"LLMCPU_Q4_GEMV4":"0"})):
                    _, env = self.capture(alias, "--tuned-ops", **settings)
                    self.assertNotIn(key, env)
                self.assertNotIn(key, self.capture(alias, "--weights", "mapped")[1])
            for alias, mode in (("qwen3-0.6b", "repack"), (self.q2, "mapped"), (self.q3, "mapped")):
                for setting in ("0", "1"):
                    _, env = self.capture(alias, "--tuned-ops", "--weights", mode, env={key:setting})
                    self.assertEqual(env[key], setting)
            _, env = self.capture("qwen3-0.6b", "--weights", "repack")
            self.assertEqual(env[key], "1")
            _, env = self.capture("qwen3-0.6b", "--plain-ops", "--weights", "repack")
            self.assertNotIn(key, env)

    def test_q4_chat_launch(self):
        for alias in (self.q2, self.q3):
            for prompt in (None, "hello"):
                for mode in ("mapped", "auto"):
                    with self.subTest(alias=alias, prompt=prompt, mode=mode):
                        cmd, env = self.capture(alias, "--tuned-ops", "--weights", mode, prompt=prompt)
                        self.assertEqual(cmd[cmd.index("--load-mode")+1], "mmap")
                        self.assertIn("--no-repack", cmd)
                        self.assertEqual(env[self.key], "1")
                        self.assertNotIn("LLMCPU_Q4_QUEUE", env)
                        self.assertNotIn("LLMCPU_Q6_GEMV", env)
                        if alias == self.q3:
                            for key, value in local.operator_profile(local.MODEL_FILES[alias]).items():
                                self.assertEqual(env[key], value)
                        else:
                            self.assertNotIn("LLMCPU_KV512", env)
            _, env = self.capture(alias, "--weights", "mapped")
            self.assertNotIn(self.key, env)

    def test_q4_chat_controls(self):
        for alias in (self.q2, self.q3):
            for overrides in ({self.key: "0"}, {"LLMCPU_AVX512": "0", "LLMCPU_VNNI": "0"},
                              {"LLMCPU_NO_PAIRS": "1"}, {"LLMCPU_NO_SGEMM": "1"}):
                _, env = self.capture(alias, "--tuned-ops", env=overrides)
                for key, value in overrides.items():
                    self.assertEqual(env[key], value)
        for options in (("--bench", "1"), ("--think",), ("--draft", "suffix"), ("--matrix-rows", "64")):
            _, env = self.capture(self.q3, "--tuned-ops", *options)
            self.assertNotIn(self.key, env)
            self.assertEqual(env["LLMCPU_FA512"], "1")
        _, env = self.capture(self.q3, "--tuned-ops", size=1)
        self.assertNotIn(self.key, env)
        invalid = [(opts, {}) for opts in (("--weights", "repack"), ("--backend", "stock"), ("--backend", "cuda"),
                                          ("--server", "other"), ("--bench", "1"), ("--draft", "suffix"))]
        invalid.extend([((), dict(size=1)), ((), dict(filename="unrelated.gguf"))])
        for options, changes in invalid:
            with self.subTest(options=options, changes=changes), patch.object(sys, "stderr", io.StringIO()) as log, \
                    self.assertRaises(SystemExit) as stop:
                self.capture(self.q2, "--tuned-ops", *options, **changes)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("plain bundled CPU chat", log.getvalue())

    def test_q4_chat_is_separate_from_shared_profiles(self):
        q3 = Path(local.MODEL_FILES[self.q3])
        with patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket"), patch.dict(os.environ, {}, clear=True), \
                patch.object(local.subprocess, "Popen", side_effect=InterruptedError) as launch:
            with self.assertRaises(InterruptedError), local.running(q3, "cpu", 3, 2048, tuned_ops=True):
                self.fail("Unexpected server launch")
            self.assertNotIn(self.key, launch.call_args.kwargs["env"])
            launch.reset_mock()
            for changes in (dict(tuned_ops=False), dict(bench=True), dict(backend="stock"), dict(backend="cuda"),
                            dict(server="external"), dict(weights="repack"), dict(draft="suffix")):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    opts = dict(backend="cpu", threads=3, ctx=2048, tuned_ops=True, tuned_decode=True)
                    with local.running(q3, **(opts | changes)):
                        self.fail("Unexpected server launch")
            launch.assert_not_called()

    def test_q4_chat_status(self):
        marker = "llmcpu Q4_K dense x4 AVX-512 VNNI"
        self.assertEqual(local.q4_decode_status({self.key: "1"}, [marker]),
                         "Four-row Q4_K decoding ran on AVX-512 VNNI.")
        for evidence in ([], [marker+" unavailable"], ["llmcpu Q4_K raw GEMV AVX-512 VNNI"]):
            self.assertEqual(local.q4_decode_status({self.key: "1"}, evidence),
                             "Four-row Q4_K decoding was not observed.")
        self.assertEqual(local.q4_decode_status({self.key: "0"}, []),
                         "Four-row Q4_K decoding was disabled by the environment.")


class Pools(unittest.TestCase):
    def test_independent_rollback_probe_is_limited_to_bundled_direct_requests(self):
        model = Path("small.gguf")
        for backend, server, draft, uncached in [("stock", None, None, True),
                                                  ("cuda", None, None, True),
                                                  ("cpu", "external", None, True),
                                                  ("cpu", None, "splice", True),
                                                  ("cpu", None, None, False)]:
            env = {"LLMCPU_INDEPENDENT": "1"}
            local.rollback_probe(model, backend, server, draft, False, uncached, "mapped", env)
            self.assertNotIn("LLMCPU_INDEPENDENT", env)
        env = {}
        local.rollback_probe(model, "cpu", None, None, False, True, "repack", env)
        self.assertNotIn("LLMCPU_INDEPENDENT", env)
        local.rollback_probe(Path(local.MODEL_FILES["qwen3-0.6b"]), "cpu", None, None, False, True, "repack", env)
        self.assertEqual(env["LLMCPU_INDEPENDENT"], "kv")
        local.rollback_probe(model, "cpu", None, None, False, True, "mapped", env)
        self.assertEqual(env["LLMCPU_INDEPENDENT"], "kv")
        env["LLMCPU_STARTUP_PROBE"] = "1"
        local.rollback_probe(model, "cpu", None, None, False, True, "mapped", env)
        self.assertNotIn("LLMCPU_INDEPENDENT", env)
        for name in ("inkling2", "qwen4", "qwen38"):
            env = {}
            target = Path(local.MODELS[name])
            local.rollback_probe(target, "cpu", None, None, False, True, "mapped", env)
            self.assertEqual(env.get("LLMCPU_INDEPENDENT"), None if name == "qwen4" else "1")
            local.rollback_probe(target, "cpu", None, None, True, False, "mapped", env)
            self.assertEqual(env["LLMCPU_INDEPENDENT"], "1")

    def test_shared_cores_rejects_unavailable_sessions(self):
        # Reject early without checking a model or starting any subprocess.
        for group,backend,server in ((0,"cpu",None),(10,"cpu",None),(True,"cpu",None),
                                     (1,"stock",None),(1,"cuda",None),(1,"cpu","external")):
            with self.assertRaisesRegex(ValueError,"share-cores"):
                with local.running(None,backend,8,2048,server,share_cores=group):
                    self.fail("unexpected launch")
        with patch.object(local.os,"name","posix"), self.assertRaisesRegex(ValueError,"share-cores"):
            with local.running(None,"cpu",8,2048,share_cores=1):
                self.fail("unexpected launch")

    def test_shared_cores_needs_overlapping_identical_requests_and_active_groups(self):
        import copy
        sessions = [dict(threads=8,mask="0x5555",batch={},weights="packed",group=g,
                         trace=[f"llmcpu shared cores group {g}","llmcpu shared cores acquired"])
                    for g in bench_shared.GROUPS]

        def pair(mode):
            offset = 1.1 if mode == "serial" else .01
            return dict(mode=mode,pair_s=offset+1.,runs=[
                dict(ttft_s=.4,wall_s=1.,offset_s=start,input_sha256=str(i)*64,
                     output_sha256=str(i+2)*64,timings=dict(prompt_n=8+i,predicted_n=3,predicted_per_second=4.))
                for i,start in enumerate([0.,offset])])

        result = dict(name="qwen4",model=local.MODELS["qwen4"],sessions=sessions,inputs=[8,9],steps=3,
                      rounds=2,trials=[[pair(m) for m in bench_shared.order(i)] for i in range(2)])
        self.assertIn("| serial | 400.0 / 400.0 | 4.00 / 4.00 | 1.000 / 1.000 | 2.100 |",
                      bench_shared.render(result))
        for key,value in (("ttft_s",1.01),("output_sha256","b"*64),("offset_s",1.1),("input_sha256","a"*64)):
            altered = copy.deepcopy(result)
            pair_data = altered["trials"][0][1]
            pair_data["runs"][1][key] = value
            if key == "offset_s":
                pair_data["pair_s"] = 2.1
            with self.assertRaises(ValueError):
                bench_shared.validate(altered)
        for trace in (["llmcpu shared cores acquired"],["llmcpu shared cores group 2"],
                      [*sessions[2]["trace"],"llmcpu shared cores wait failed"]):
            with self.assertRaises(ValueError):
                bench_shared.validate(dict(result,sessions=[*sessions[:2],dict(sessions[2],trace=trace)]))
        for i in range(0,6,2):
            self.assertEqual(bench_shared.order(i),bench_shared.order(i+1)[::-1])

    def test_streamed_budget_uses_bytes_per_second_and_inverse_rate(self):
        seconds, allowed, gap = report_profile.streamed_budget(3_000_000_000, 100, 125, 1000)
        self.assertAlmostEqual(seconds, 8e-6)
        self.assertAlmostEqual(allowed, 800_000)
        self.assertAlmostEqual(gap, 3750)
        for rate in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                report_profile.streamed_budget(3_000_000_000, 100, rate, 1000)

    def test_wider_verification_preserves_reference_and_group_accounting(self):
        name = "qwen4"
        case = dict(name=name, model=local.MODELS[name], prefix=509, widths=[4], rounds=1, runs=[])
        for i,width,pool in bench_verification.sequence(case["widths"], case["rounds"]):
            logs = ["llmcpu verification order 15"]
            if pool == "wide":
                logs.append("llmcpu verification pool 24 workers, 8 KV splits from 2 tokens")
            logs += [f"llmcpu verification group {509+j} {width} 3200.0" for j in range(0,64,width)]
            case["runs"].append(dict(prefix=509, width=12, group=width, pool=pool, round=i, evidence=logs,
                                     threads=8, batch_threads=24, positions=64, logits=768, weights="packed",
                                     matrix_rows=64, expert_rows=64, expert_strip=32, input_sha256="a"*64,
                                     prefix_sha256="b"*64, top_sha256="c"*64, logits_sha256="d"*64))
        bench_verification.validate(case)
        last = case["runs"][-1]
        self.assertEqual(bench_verification.timings(last), [3.2]*16)
        for changes in (dict(evidence=logs[1:]), dict(evidence=logs[:-1]), dict(batch_threads=12),
                        dict(logits_sha256="e"*64), dict(evidence=logs[:2]+logs[3:]+logs[2:3])):
            with self.assertRaises(ValueError):
                bench_verification.validate(dict(case,runs=case["runs"][:-1]+[dict(last,**changes)]))

    def test_private_attention_matches_each_pool_and_checks_dispatch(self):
        plan = list(bench_verification.schedule([4,16],2,64,True))
        self.assertEqual(plan[0], (0,1,"decode",False))
        self.assertEqual(len(plan),17)
        for width in (4,16):
            for pool in ("decode","wide"):
                methods = [local_kv for _,n,p,local_kv in plan if n == width and p == pool]
                self.assertEqual(sorted(methods[:2]),[False,True])
                self.assertEqual(methods[:2],methods[2:][::-1])
        traces = ["llmcpu verification order 15", "llmcpu private KV reduction from 2 tokens",
                  "llmcpu verification group 509 64 4000"]
        run = dict(group=64, prefix=509, positions=64, pool="decode", private=True,
                   threads=8, batch_threads=24, evidence=traces)
        self.assertEqual(bench_verification.timings(run),[4.0])
        for bad in (dict(private=False),dict(evidence=traces[::2]),
                    dict(prefix=32,evidence=traces[:2]+["llmcpu verification group 32 64 4000"])):
            with self.assertRaisesRegex(ValueError,"private KV"):
                bench_verification.timings({**run, **bad})

    def test_wide_verification_limits_and_page_crossing(self):
        plan = list(bench_verification.sequence([64,128,256],2,256))
        self.assertEqual(len(plan),13)
        self.assertEqual(len(list(bench_verification.sequence([128,256,512],1,512))),7)
        for widths,steps in (([1024],1024),([512],256),([64,128],64),([0],256),([128],129),([2,2],128),([24],256)):
            with self.assertRaises(ValueError):
                list(bench_verification.sequence(widths,1,steps))
        run = dict(group=128, positions=256, threads=12, batch_threads=24, prefix=509, pool="wide",
                   evidence=["llmcpu verification order 15", "llmcpu verification pool 24 workers, 12 KV splits from 2 tokens",
                             "llmcpu verification group 509 128 12345", "llmcpu verification group 637 128 23456"])
        self.assertEqual(bench_verification.timings(run),[12.345,23.456])
        large = dict(run,group=512,positions=512,evidence=run["evidence"][:2]+[
            "llmcpu verification group 509 512 45678"])
        self.assertEqual(bench_verification.timings(large),[45.678])
        with self.assertRaises(ValueError):
            bench_verification.timings(dict(large,prefix=513))
        for changes in (dict(prefix=769),dict(group=256),dict(positions=128)):
            with self.assertRaises(ValueError):
                bench_verification.timings(dict(run,**changes))

    def test_exact_layout_preset_is_shared_by_preparation_and_benchmark(self):
        ink, q4, q38 = [Path(local.MODELS[name]) for name in ("inkling2", "qwen4", "qwen38")]
        self.assertEqual(bench.layout("cpu-exact", ink), bench.LAYOUTS["cpu-joint8"])
        self.assertEqual(bench.layout("cpu-exact", q4), bench.LAYOUTS["cpu-upper-bf12"])
        self.assertEqual(bench.layout("cpu-exact", q38), bench.ORIGINAL_LAYOUT)
        for path in (None, Path("unsupported.gguf")):
            with self.assertRaises(ValueError):
                bench.layout("cpu-exact", path)
        with patch.object(palette, "verify", return_value=(Path("folder"), 3)) as p, \
             patch.object(dense, "verify") as d, contextlib.redirect_stdout(io.StringIO()):
            for model in (ink, q4, q38):
                prepare_weights.extra_files(model, True)
            p.assert_called_once_with(ink, full=True, joint=True)
            d.assert_called_once_with(q4, "bf16", full=True)
        with self.assertRaises(ValueError):
            bench.evidence("cpu-exact", ["llmcpu Q4_K AVX-VNNI"], ink)

    def test_verification_pool_retains_the_decode_partition(self):
        for name, threads, minimum, private in (("inkling2",8,"8","4"),("qwen4",8,"96",None),
                                                ("qwen38",12,"4","4")):
            model = Path(local.MODELS[name])
            for local_host, decode, batch in ((False,threads,24),(True,threads,8),(True,7,24),(True,threads,24)):
                with patch.object(local,"tuned_host",return_value=local_host):
                    env = {}
                    local.verification_options(model,decode,batch,env)
                    active = local_host and decode == threads and batch == 24
                    self.assertEqual(env["LLMCPU_STABLE"],"15")
                    self.assertEqual(env.get("LLMCPU_VERIFY_BATCH"),minimum if active else None)
                    self.assertEqual(env.get("LLMCPU_PRIVATE_KV"),private if active else None)
            with patch.object(local,"tuned_host",return_value=True):
                for options in ({"LLMCPU_STABLE":"0"},
                                {"LLMCPU_STABLE":"15","LLMCPU_VERIFY_BATCH":"0","LLMCPU_PRIVATE_KV":"0"}):
                    env = options.copy()
                    local.verification_options(model,threads,24,env)
                    self.assertEqual(env,options)
        env = {}
        local.verification_options(Path("arbitrary.gguf"),8,24,env)
        self.assertEqual(env,{})
        for draft in ("splice","edit","extrapolate","suffix"):
            env = {"LLMCPU_SUFFIX":draft, "LLMCPU_STOCK":"0"}
            local.verification_options(Path("arbitrary.gguf"),3,5,env)
            self.assertEqual(env["LLMCPU_STABLE"],"15")
            self.assertNotIn("LLMCPU_VERIFY_BATCH",env)
            env["LLMCPU_STABLE"]="0"
            local.verification_options(Path("arbitrary.gguf"),3,5,env)
            self.assertEqual(env["LLMCPU_STABLE"],"0")

    def test_generic_cpu_preset_uses_unpinned_workers(self):
        with patch.object(local, "tuned_host", return_value=False), \
             patch.object(cpu_cache, "windows_affinity", return_value=None), \
             patch.object(cpu_cache, "linux_worker_limit", side_effect=lambda count, mask: count):
            for name in local.MODELS.values():
                for count, expected in ((1, 1), (6, 6), (32, 8), (96, 8), (None, 1)):
                    model = Path(name)
                    with patch.object(os, "cpu_count", return_value=count):
                        threads, mask = local.cpu_options(model, None, None)
                    self.assertEqual((threads, mask), (expected, None))
                    batch = local.batch_options(model, "cpu", threads, mask)
                    self.assertEqual((batch["threads"], batch["mask"], batch["strict"]), (expected, None, False))
                    env = {}
                    local.verification_options(model, threads, batch["threads"], env)
                    self.assertNotIn("LLMCPU_VERIFY_BATCH", env)

    @unittest.skipUnless(os.name == "nt", "Windows processor registry")
    def test_missing_cpu_metadata_uses_generic_schedule(self):
        import winreg
        with patch.object(os, "cpu_count", return_value=32), patch.object(winreg, "OpenKey", side_effect=OSError):
            self.assertFalse(local.tuned_host.__wrapped__())

    def test_avx2_check_requires_fallback_dispatch(self):
        fallback = ["llmcpu Q4_K stock", "llmcpu Q8_0 stock"]
        self.assertEqual(check_desktop_avx2.dispatch(fallback * 2), fallback)
        for marker in ("llmcpu Q4_0 raw GEMV AVX2", "llmcpu Q5_0 raw GEMV AVX2",
                       "llmcpu Q4_0 raw prompt AVX2-FMA", "llmcpu Q5_0 raw prompt AVX2-FMA"):
            self.assertEqual(check_desktop_avx2.dispatch([marker]), [marker])
        for marker in ("llmcpu Q4_K AVX2-FMA", "llmcpu Q4_K routed AVX2-FMA", "llmcpu Q4_K raw stock",
                       "llmcpu Q5_K raw GEMV AVX2", "llmcpu Q5_K raw dot AVX2", "llmcpu Q5_K raw stock",
                       "llmcpu Q5_K tiled AVX2 128x256 fma tail 2", "llmcpu Q5_K routed tiled AVX2",
                       "llmcpu Q8_0 GEMV AVX2-FMA", "llmcpu Q8_0 prompt AVX2-FMA",
                       "llmcpu Q4_K raw rows AVX2",
                       "llmcpu Q4_K raw GEMV AVX2", "llmcpu Q4_K raw dot AVX2", "llmcpu Q8_K quantize AVX2",
                       "llmcpu Q4_K tiled AVX2 128x256 fma tail 2", "llmcpu Q4_K routed tiled AVX2",
                       "llmcpu folded Q6_K tiled prompt AVX2 96x256 fma tail 2", "llmcpu Q6_K routed tiled AVX2",
                       "llmcpu MXFP4 stock"):
            self.assertEqual(check_desktop_avx2.dispatch([marker]), [marker])
        for trace in ([], ["llmcpu F32 AVX2-FMA"], ["llmcpu F32 stock"],
                      fallback + ["llmcpu VNNI encoding AVX-512VL"],
                      fallback + ["llmcpu Q8_0 rows AVX-512 VNNI"],
                      fallback + ["llmcpu Q5_K raw GEMV AVX-512 VNNI"],
                      fallback + ["llmcpu Q4_0 3x8 mapped prompt AVX-512VL"],
                      ["llmcpu Q4_K raw rows AVX2 extra"], ["llmcpu Q5_K raw rows AVX2"],
                      ["llmcpu Q4_0 raw prompt AVX2-FMA extra"],
                      ["llmcpu Q5_0 raw prompt AVX2-FMA extra"],
                      ["llmcpu Q5_K_tiled AVX2-FMA"], ["llmcpu Q5_K raw minimum fused"],
                      fallback + ["llmcpu Q6_K AVX-VNNI"]):
            with self.assertRaises(ValueError):
                check_desktop_avx2.dispatch(trace)

    def test_dense_scale_folding_is_a_host_specific_cpu_preset(self):
        for tuned in (True, False):
            with patch.object(local, "tuned_host", return_value=tuned):
                for name in local.MODELS:
                    for backend in ("cpu", "stock", "cuda", "external"):
                        env = {}
                        local.cpu_kernel_options(Path(local.MODELS[name]), backend, env)
                        enabled = tuned and name == "qwen38" and backend == "cpu"
                        self.assertEqual(env.get("LLMCPU_FOLD6"), "1" if enabled else None)
                        self.assertEqual(env.get("LLMCPU_Q4_TILES"), "3" if enabled else None)
                env = {"LLMCPU_FOLD6": "0", "LLMCPU_Q4_TILES": "0"}
                local.cpu_kernel_options(Path(local.MODELS["qwen38"]), "cpu", env)
                self.assertEqual(env["LLMCPU_FOLD6"], "0")
                self.assertEqual(env["LLMCPU_Q4_TILES"], "0")

    def test_inkling_unary_setting_only_applies_to_tuned_cpu(self):
        for backend in ("cpu", "stock", "cuda"):
            for name in local.MODELS:
                env = {}
                local.cpu_kernel_options(Path(local.MODELS[name]), backend, env)
                self.assertEqual("LLMCPU_UNARY" in env, name == "inkling2" and backend == "cpu")
                self.assertEqual(env["LLMCPU_STOCK"], "1" if backend == "stock" else "0")

    def test_check_sharing_before_applying_masks(self):
        records = [(2, 2 << 20, 64, 16, 3 << i) for i in range(0, 16, 2)]
        records += [(2, 4 << 20, 64, 16, 15 << i) for i in range(16, 32, 4)]
        self.assertTrue(cpu_cache.desktop_layout(records))
        self.assertFalse(cpu_cache.desktop_layout(records[1:]))
        self.assertFalse(cpu_cache.desktop_layout([(2, 2 << 20, 64, 16, 0x101)] + records[1:]))

    def test_only_use_hybrid_preset_with_measured_configuration(self):
        model = Path(local.MODELS["inkling2"])
        with (patch.object(local, "tuned_host", return_value=True),
              patch.object(cpu_cache, "windows_affinity", return_value=0xffffffff)):
            threads, mask = local.cpu_options(model, None, None)
            self.assertEqual((threads, mask), (8, "0x5555"))
            preset = local.batch_options(model, "cpu", threads, mask)
            self.assertEqual(preset, dict(threads=24, mask="0xffff5555", strict=True,
                                          min_tokens=160, expert_rows=64, matrix_rows=0, expert_strip=8))
            qwen = Path(local.MODELS["qwen4"])
            self.assertEqual(local.batch_options(qwen, "cpu", threads, mask),
                             dict(preset, matrix_rows=64, expert_strip=32, min_tokens=192))
            self.assertEqual(local.batch_options(qwen, "cpu", threads, mask, batch_min=160,
                                                 matrix_rows=0, expert_strip=8), preset)
            for backend in ("stock", "cuda", "external"):
                self.assertEqual(local.batch_options(model, backend, threads, mask)["threads"], 8)
            self.assertEqual(local.batch_options(model, "cpu", threads, mask, 10)["threads"], 10)
            self.assertFalse(local.batch_options(model, "cpu", 8, "0")["strict"])
            self.assertEqual(local.cpu_options(Path(local.MODELS["qwen38"]), None, None), (12, None))
            dense = Path(local.MODELS["qwen38"])
            self.assertEqual(local.batch_options(dense, "cpu", 12, None),
                             dict(threads=24, mask="0xffff5555", strict=False, min_tokens=2,
                                  expert_rows=0, matrix_rows=64, expert_strip=0))
            self.assertEqual(local.batch_options(dense, "stock", 12, None)["threads"], 12)
            self.assertEqual(local.batch_options(dense, "cpu", 12, "0")["threads"], 12)
        with patch.object(local, "tuned_host", return_value=False):
            self.assertEqual(local.batch_options(model, "cpu", 8, "0x5555")["min_tokens"], 2)


class PromptPanels(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "distribution analysis needs NumPy")
    def test_distance_is_invariant_to_a_shared_score_shift(self):
        a = [1000., 999., 995.]
        s = check_prompt.compare_scores(a, [0., -1., -5.])
        self.assertFalse(s["changed"])
        self.assertEqual(s["tv"], 0.)
        self.assertAlmostEqual(s["kl"], 0.)
        self.assertEqual(s["rms"], 1000.)
        s = check_prompt.compare_scores(a, [0., 1., -5.])
        self.assertTrue(s["changed"])
        self.assertGreater(s["tv"], .4)
        self.assertGreater(s["kl"], .4)
        for b in ([0.], [0., 1., float("nan")], [0., float("inf"), 1.]):
            with self.assertRaises(ValueError):
                check_prompt.compare_scores(a, b)

    def test_contiguous_streams_have_independent_dispatch_checks(self):
        modes = ["stream5","stream8","stream5+stream8"]
        names = check_lossless.modes("inkling2",operators=modes)
        self.assertEqual(names,["cpu"]+["cpu-op-"+v for v in modes])
        a = "llmcpu Q5_0_stream AVX-VNNI"
        b = "llmcpu Q8_0_stream AVX-VNNI"
        for mode,lines in zip(names,([], [a], [b], [a,b])):
            expected = ["llmcpu Q4_K AVX-VNNI"]+lines
            check_lossless.layout_dispatch(mode,expected)
            for wrong in (expected+[a],expected+[b]):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(mode,wrong)
        ahead = "llmcpu row_prefetch AVX-VNNI"
        both = ["llmcpu Q4_K AVX-VNNI",a,b]
        check_lossless.layout_dispatch("cpu-op-stream5+stream8+ahead",both+[ahead])
        with self.assertRaises(ValueError):
            check_lossless.layout_dispatch("cpu-op-stream5+stream8+ahead",both)
        for model,mode in (("qwen4","stream5"),("qwen38","stream8"),("qwen4","ahead")):
            with self.assertRaises(ValueError):
                check_lossless.modes(model,operators=[mode])

    def test_require_fast_backend_evidence(self):
        for engine in ("cpu-fast", "cpu-fast-screen", "cpu-screen", "cpu-hybrid-adaptive"):
            with self.assertRaises(ValueError):
                bench.evidence(engine, ["llmcpu Q4_K AVX-VNNI"])
        bench.evidence("cpu-fast-screen", ["llmcpu bounded greedy AVX-VNNI", "llmcpu Q8_0 prompt block sums"])


class ReversibleWeights(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "layout verification requires NumPy")
    def test_high_byte_roundtrip_and_table_limits(self):
        import numpy as np
        words = np.arange(65536, dtype="<u2").reshape(64, 1024)
        tables, data = dense.encode(words)
        self.assertEqual(dense.decode(tables, data, words.shape), words.tobytes())
        self.assertGreater(len(tables), 32)
        directory = {b"x"*32: 0}
        updated = dense.merge_tables(tables, data, directory)
        self.assertEqual(dense.merge_tables(tables, data, directory), updated)
        self.assertEqual(dense.decode(b"".join(directory), updated, words.shape), words.tobytes())
        for off in (1, 8*(len(tables)//32), 65535):
            bad = data[:-2] + struct.pack("<H", off)
            with self.assertRaises(ValueError):
                dense.decode(tables, bad, words.shape)
            with self.assertRaises(ValueError):
                dense.merge_tables(tables, bad, {})
        with self.assertRaises(ValueError):
            dense.decode(tables, data[:-1], words.shape)
        with self.assertRaises(ValueError):
            dense.encode(words[:3])
        # Neither shuffle lane can encode 32 different high bytes.
        rare = np.tile(np.arange(64, dtype="<u2")*256, (2, 1))
        self.assertIsNone(dense.encode(rare))
        with patch.object(dense, "MAX_TABLES", 1):
            self.assertIsNone(dense.encode(words))
            with self.assertRaises(ValueError):
                dense.merge_tables(tables, data, directory)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "layout verification requires NumPy")
    def test_q8_eight_row_layout_roundtrip(self):
        import numpy as np
        for rows, width in ((8, 64), (24, 256), (128, 2048), (8, 8192)):
            raw = np.arange(rows*width//32*34, dtype="u1").tobytes()
            packed = dense.pack_eight(raw, rows, width)
            self.assertEqual(dense.unpack_eight(packed, rows, width), raw)
            self.assertEqual(len(packed), len(raw))
            self.assertEqual(packed[:4], bytes(x ^ 128 for x in raw[2:6]))
            self.assertEqual(packed[512:514], raw[:2])
            paired = dense.pack_eight(raw, rows, width, True)
            self.assertEqual(len(paired), len(raw))
            self.assertEqual(dense.unpack_eight(paired, rows, width, True), raw)
            self.assertEqual(paired[512:544], packed[512:544])
            for stripe in range(8):
                for lane in range(8):
                    q = 32*stripe+4*lane
                    j = 32*((stripe&6)|(lane&1))+4*((lane&6)|((stripe^lane)&1))
                    self.assertEqual(paired[q:q+4], packed[j:j+4])
            for f in (dense.pack_eight, dense.unpack_eight):
                for args in ((raw[:-1], rows, width), (raw, rows-1, width), (raw, rows, width-1)):
                    with self.assertRaises(ValueError):
                        f(*args)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "layout verification requires NumPy")
    def test_dense_file_headers_and_original_checks(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td, patch.object(cache, "STORE", Path(td)):
            for layout, kind in dense.KINDS.items():
                rows, width = 8, 128
                src = Path(td) / f"{layout}.gguf"
                tables = b""
                if kind == dense.BF:
                    words = np.arange(rows*width, dtype="<u2").reshape(rows, width)
                    raw = words.tobytes()
                    tables, codes = dense.encode(words)
                    region = tables.ljust(32*(dense.MAX_TABLES+1), b"\0")
                else:
                    raw = np.arange(rows*width//32*34, dtype="u1").tobytes()
                    codes = dense.pack_eight(raw, rows, width, layout=="q8d")
                    region = b""
                src.write_bytes(b"abcd"+raw)
                root = dense.location(src, layout)
                root.mkdir(parents=True)
                path = root / "weights.bin"
                mat = dense.MATRIX.pack(b"blk.0.test", width, rows, len(codes))
                header = dense.HEADER.pack(dense.format_tag(layout), kind, 1, len(tables)//32)
                good = header + region + mat + codes
                item = dict(name="blk.0.test", shape=[width, rows], shard=0, offset=4,
                            sha256=hashlib.sha256(raw).hexdigest())
                def write(content):
                    path.write_bytes(content)
                    manifest = dict(sources=cache.sources(src), file=cache.identity(path),
                                    matrices=[item], sha256=cache.sha256(path))
                    (root/"manifest.json").write_text(json.dumps(manifest))
                write(good)
                self.assertEqual(dense.verify(src, layout, full=True), path)
                for offset in (0, 8, 12, 16, len(header)+len(region), -len(codes)-28, -2):
                    bad = bytearray(good)
                    bad[offset] ^= 1
                    write(bad)
                    with self.assertRaises(ValueError):
                        dense.verify(src, layout, full=True)
                for bad in (good[:10], good[:-len(codes)-24], good[:-1], good+b"x"):
                    write(bad)
                    with self.assertRaises(ValueError):
                        dense.verify(src, layout, full=True)
                write(good)
                src.write_bytes(b"abcd"+raw[:-1])
                with self.assertRaises(ValueError):
                    dense.verify(src, layout)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "palette verification requires NumPy")
    def test_q5_reconstructs_both_planes(self):
        with tempfile.TemporaryDirectory() as td:
            src, path = Path(td)/"tiny.gguf", Path(td)/"5.bin"
            shape = [32, 4, 2]
            tables = bytearray((palette.TABLES+1)*32)
            tables[32:64] = bytes(112+i for i in range(32))
            values = bytes(j | ((15-j) << 4) for j in range(16))
            blocks = b"".join(values+struct.pack("<HH", 0x4000+i, 8) for i in range(8))
            packed = palette.HEADER.pack(palette.FIVE, *shape, 5, 2) + tables + blocks
            path.write_bytes(packed)
            raw = b"".join(struct.pack("<HI", 0x4000+i, 0xffff0000)+values for i in range(8))
            src.write_bytes(raw)
            self.assertEqual(palette.compare(src, 0, path, shape, 5, True), hashlib.sha256(raw).hexdigest())
            paired = Path(td)/"joint.bin"
            self.assertTrue(palette.join_tables(path, paired, shape, 5, True))
            self.assertEqual(palette.compare(src, 0, paired, shape, 5, True, True), hashlib.sha256(raw).hexdigest())
            with self.assertRaises(ValueError):
                palette.compare(src, 0, path, shape, 5)
            for offset in (0, 2, 5, 6, 21, -1):
                bad = bytearray(raw)
                bad[offset] ^= 1
                src.write_bytes(bad)
                with self.assertRaises(ValueError):
                    palette.compare(src, 0, path, shape, 5, True)
                with self.assertRaises(ValueError):
                    palette.compare(src, 0, paired, shape, 5, True, True)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "palette verification requires NumPy")
    def test_joint_palettes_use_local_indices_and_exact_scales(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shape = [32, 4, 2]
            raw, src, dst = root/"weights", root/"source", root/"joint"
            values = bytes(j | (j << 4) for j in range(16))
            # Both experts have two entries. Reusing a local index in
            # another expert changes the scale and/or the lookup bytes.
            scales = (0x3c00,0x4000,0x3c00,0x3c00,0x8000,0x0001,0x0001,0x0001)
            tables = bytearray((palette.TABLES+1)*32)
            tables[:64] = bytes(128 ^ i for i in range(64))
            raw.write_bytes(b"".join(struct.pack("<H", scale)+bytes(range((i//4)*32,(i//4+1)*32))
                                     for i, scale in enumerate(scales)))
            records = b"".join(values+struct.pack("<HH", scale, (i//4)*8) for i, scale in enumerate(scales))
            src.write_bytes(palette.HEADER.pack(palette.TAG, *shape, 0, 2)+tables+records)
            self.assertTrue(palette.join_tables(src,dst,shape,0))
            self.assertEqual(palette.compare(raw,0,dst,shape,0,joint=True),hashlib.sha256(raw.read_bytes()).hexdigest())
            with dst.open("rb") as f:
                self.assertEqual(palette.read_header(f,shape,0,joint=True), (8,4))
                self.assertEqual(struct.unpack("<II",f.read(8)), (0,2))
            valid = dst.read_bytes()
            with self.assertRaises(ValueError):
                palette.compare(raw,0,dst,shape,0)
            first = palette.HEADER.size+8
            lut = first+8*18
            scale = lut+(4+palette.JOINT_LIMIT)*32
            for i, value in [(64,1), (68,0), (first+16,1), (first+16,16), (first+17,255),
                             (lut,177), (scale,1), (scale+3,0x80), (scale+11,0)]:
                bad = bytearray(valid)
                bad[i] = value
                if bad == valid:
                    bad[i] ^= 1
                dst.write_bytes(bad)
                with self.assertRaises(ValueError):
                    palette.compare(raw,0,dst,shape,0,joint=True)
            dst.write_bytes(valid[:-1])
            with self.assertRaises(ValueError):
                palette.compare(raw,0,dst,shape,0,joint=True)
            with self.assertRaises(ValueError):
                palette.joint_directory([0,8193],8194)

    def test_direct_expert_dispatch_and_timing_evidence(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        combo = ["1x0", "0x2", "1x2"]
        self.assertEqual(check_lossless.modes("inkling2", core_groups=combo),
                         ["cpu", "cpu-cores-1x0", "cpu-cores-0x2", "cpu-cores-1x2"])
        for name,options in (("qwen4",["1x1"]),("inkling2",["0x0"]),("inkling2",["1x1","1x1"]),
                             ("qwen38",["1x0"]),("inkling2",["3x4"])):
            with self.assertRaises(ValueError):
                check_lossless.modes(name,core_groups=options)
        traces = ["llmcpu direct Q4_K expert group 1", "llmcpu direct raw expert group 2"]
        check_lossless.layout_dispatch("cpu-cores-1x2",base+traces)
        for bad in ([],traces[:1],traces[1:],traces*2):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch("cpu-cores-1x2",base+bad)
        row = dict(k=1152,m=2304,n=8,type="moe8",workers=8,mask="0x5555",plan="2",
                   evidence=base+traces[1:],hash="0"*16,ms=[.22,.23,.24])
        bench_tiles.validate(row)
        for changes in (dict(n=3),dict(evidence=base),dict(plan="4"),dict(type="moe4"),dict(mask="0x1",workers=1)):
            with self.assertRaises(ValueError):
                bench_tiles.validate(dict(row,**changes))

    def test_dense_q8_panel_dispatch(self):
        plans = ["64x64x2"]
        self.assertEqual(check_lossless.modes("qwen4",panels=plans),["cpu","cpu-panel-64x64x2"])
        base = ["llmcpu Q4_K AVX-VNNI", "llmcpu diagonal prompt AVX-VNNI"]
        trace = base+["llmcpu 2D Q8_0 AVX-VNNI 64x64 tail 2"]
        check_lossless.layout_dispatch("cpu",base,panels=plans)
        check_lossless.layout_dispatch("cpu-panel-64x64x2",trace,panels=plans)
        shaped = ["64x64x2","64x16x1","shape"]
        self.assertEqual(check_lossless.modes("qwen4", panels=shaped)[-1], "cpu-panel-shape")
        shape_trace = base+["llmcpu 2D Q8_0 AVX-VNNI shape"]
        check_lossless.layout_dispatch("cpu-panel-shape", shape_trace, panels=shaped)
        self.assertEqual(check_lossless.modes("qwen4",panels=["carry"]),["cpu","cpu-panel-carry"])
        carry_trace = base+["llmcpu carried K panel AVX-VNNI"]
        check_lossless.layout_dispatch("cpu-panel-carry",carry_trace,panels=["carry"])
        self.assertEqual(check_lossless.modes("qwen4",panels=["long"]),["cpu","cpu-panel-long"])
        for prompt in (32,255,256,512):
            low,high = base[:1],carry_trace
            check_lossless.layout_dispatch("cpu",low,panels=["long"],prompt=prompt)
            check_lossless.layout_dispatch("cpu-panel-long",high if prompt>=256 else low,
                                           panels=["long"],prompt=prompt)
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch("cpu-panel-long",low if prompt>=256 else high,
                                               panels=["long"],prompt=prompt)
        for kind, lines in (("cpu",carry_trace),("cpu-panel-carry",base),
                            ("cpu-panel-carry",shape_trace),("cpu-panel-carry",carry_trace*2)):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind,lines,panels=["carry"])
        for wrong in (base,trace,shape_trace+trace):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch("cpu-panel-shape", wrong, panels=shaped)
        for key,lines in (("cpu",trace),("cpu-panel-64x64x2",base),
                          ("cpu-panel-64x64x2",trace[2:]),("cpu-panel-64x16x0",trace)):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(key,lines,panels=plans)
        with self.assertRaises(ValueError):
            check_lossless.modes("inkling2",panels=plans)
        with self.assertRaises(ValueError):
            check_lossless.modes("qwen4",panels=plans,core_groups=["2x0"])

    def test_qsa_level_guards_and_panel_mix(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        kinds = ["cpu-op-union","cpu-op-fullset","cpu-op-qsa"]
        traces = ["llmcpu QSA "+s for s in ("compact pool union","full pool set","bounded mask F16C")]
        self.assertEqual(check_lossless.modes("qwen4",operators=["union","fullset","qsa"]),["cpu",*kinds])
        for level, kind in enumerate(kinds,1):
            self.assertEqual(check_lossless.kernel_env(kind)["LLMCPU_QSA"],str(level))
            check_lossless.layout_dispatch(kind,base+traces[:level])
            for wrong in (traces[:level-1],traces[:level]+traces[:1]):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(kind,base+wrong)
        for model, label in (("inkling2","qsa"),("qwen38","fullset"),("inkling2","long"),
                             ("qwen4","union+qsa"),("qwen4","qsa+fullset")):
            with self.assertRaises(ValueError):
                check_lossless.modes(model,operators=[label])
        kind = "cpu-op-qsa+kv+long"
        lines = base+traces+["llmcpu grouped KV F16C"]
        check_lossless.layout_dispatch(kind,lines,prompt=32)
        with self.assertRaises(ValueError):
            check_lossless.layout_dispatch(kind,lines,prompt=256)
        check_lossless.layout_dispatch(kind,lines+["llmcpu diagonal prompt AVX-VNNI",
                                        "llmcpu carried K panel AVX-VNNI"],prompt=256)

    def test_qsa_cache_owns_one_group_and_keeps_its_masks(self):
        base = ["llmcpu Q4_K AVX-VNNI","llmcpu grouped KV F16C"]
        for heads in (2,4,8):
            label = f"kv+cache{heads}"
            name = "cpu-op-"+label
            self.assertEqual(check_lossless.modes("qwen4",operators=[label]),["cpu",name])
            lines = base + [f"llmcpu QSA cache strip {heads} heads"]
            check_lossless.layout_dispatch(name,lines)
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(name,base)
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch("cpu-op-kv",lines)
        for model,label in (("inkling2","kv+cache8"),("qwen38","kv+cache2"),("qwen4","cache8"),
                            ("qwen4","kv+cache4+cache8"),("qwen4","kv+cache1")):
            with self.assertRaises(ValueError):
                check_lossless.modes(model,operators=[label])

    def test_grouped_kv_dispatch_requires_evidence(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        lines = base + ["llmcpu grouped KV F16C"]
        for name in ("qwen4","qwen38","inkling2"):
            self.assertEqual(check_lossless.modes(name,operators=["kv"]),["cpu","cpu-op-kv"])
        check_lossless.layout_dispatch("cpu-op-kv",lines)
        with self.assertRaises(ValueError):
            check_lossless.layout_dispatch("cpu-op-kv",base)
        with self.assertRaises(ValueError):
            check_lossless.layout_dispatch("cpu",lines)

    def test_hyper_mix_requires_the_same_model_and_exhaustive_check(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        streams = base + ["llmcpu four-stream mixer AVX2"]
        guards = streams + ["llmcpu guarded sigmoid AVX2","llmcpu sigmoid check ready 123.456 ms"]
        self.assertEqual(check_lossless.modes("qwen4",operators=["streams","sigmoid"]),
                         ["cpu","cpu-op-streams","cpu-op-sigmoid"])
        check_lossless.layout_dispatch("cpu-op-streams",streams)
        check_lossless.layout_dispatch("cpu-op-sigmoid",guards)
        for model,settings in (("inkling2",["streams"]),("qwen38",["sigmoid"]),("qwen4",["streams+sigmoid"])):
            with self.assertRaises(ValueError):
                check_lossless.modes(model,operators=settings)
        for kind,lines in (("cpu",streams),("cpu-op-streams",guards),("cpu-op-sigmoid",streams),
                           ("cpu-op-sigmoid",guards[:-1]),("cpu-op-sigmoid",guards+guards[-1:]),
                           ("cpu-op-sigmoid",guards[:-1]+["llmcpu sigmoid check disabled 123.456 ms"])):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind,lines)

    def test_delta_pipeline_requires_qwen_and_distinct_trace(self):
        base = ["llmcpu Q4_K AVX-VNNI","llmcpu gated delta AVX2-FMA"]
        trace = ["llmcpu pipelined delta AVX2-FMA"]
        for name in ("qwen4","qwen38"):
            self.assertEqual(check_lossless.modes(name,operators=["delta"]),["cpu","cpu-op-delta"])
        with self.assertRaises(ValueError):
            check_lossless.modes("inkling2",operators=["delta"])
        check_lossless.layout_dispatch("cpu-op-delta",base+trace)
        for kind,evidence in (("cpu",base+trace),("cpu-op-delta",base),("cpu-op-delta",base+trace*2)):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind,evidence)

    def test_record_timings_require_full_sweeps_and_balanced_orders(self):
        trial = dict(width=2048, tiles=64, bytes=576*1024, sweeps=29,
                     output="1234abcd5678efab", rounds=[])
        for i in range(12):
            trial["rounds"].append(dict(order=bench_layouts.order([0,1,2],i), ns=[20,10,25]))
        rates, speed, wins = report_cache.record_sample(trial)
        self.assertEqual(speed,[2,.8])
        self.assertEqual(wins,[12,0])
        self.assertEqual(rates[0],576*1024*29/20)
        for patch in (dict(tiles=63),dict(sweeps=28),dict(output="ok"),
                      dict(rounds=trial["rounds"][:6]),dict(rounds=trial["rounds"][:1]*12)):
            with self.assertRaises(ValueError):
                report_cache.record_sample(dict(trial,**patch))
        trial["rounds"][0]["ns"][0] = 0
        with self.assertRaises(ValueError):
            report_cache.record_sample(trial)

    def test_panel_reuse_needs_a_hit_in_the_expected_queue(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        for op, mode in (("reuse","1"),("reuse16","2"),("reuse32","3")):
            kind = "cpu-op-"+op
            hit = ["llmcpu Q8 reused input panel mode "+mode]
            self.assertEqual(check_lossless.kernel_env(kind)["LLMCPU_Q8_REUSE"],mode)
            self.assertEqual(check_lossless.modes("qwen4",operators=[op]), ["cpu",kind])
            check_lossless.layout_dispatch(kind,base+hit,prompt=192)
            for variant, lines, n in (("cpu",base+hit,248),(kind,base,509),(kind,base+hit,32),
                                     (kind,base+hit*2,512),(kind,base+hit,None)):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(variant,lines,prompt=n)
        for name,ops in (("inkling2",["reuse"]),("qwen38",["reuse32"]),("qwen4",["reuse+reuse16"])):
            with self.assertRaises(ValueError):
                check_lossless.modes(name,operators=ops)
        check_lossless.layout_dispatch("cpu-op-long+reuse",base+["llmcpu Q8 reused input panel mode 1",
            "llmcpu diagonal prompt AVX-VNNI","llmcpu carried K panel AVX-VNNI"],prompt=512)

    def test_worker_panels_require_width_preset_and_runtime_dispatch(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        used = ["llmcpu diagonal prompt AVX-VNNI", "llmcpu carried K panel AVX-VNNI"]
        for name, mode in (("core16","1"),("core32","2")):
            kind = "cpu-op-"+name
            self.assertEqual(check_lossless.modes("qwen4",operators=[name]), ["cpu",kind])
            env = check_lossless.kernel_env(kind)
            self.assertEqual(env["LLMCPU_Q8_CORES"],mode)
            self.assertEqual(env["LLMCPU_K_CHUNK"],"1")
            trace = ["llmcpu Q8 per-core panels mode "+mode]
            check_lossless.layout_dispatch(kind,base+used+trace,prompt=32)
            for variant, lines in (("cpu",base+trace),(kind,base+used),(kind,base+trace),
                                   (kind,base+used+trace+trace),(kind,base+used+
                                   ["llmcpu Q8 per-core panels mode "+str(3-int(mode))])):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(variant,lines,prompt=32)
        for name,ops in (("inkling2",["core16"]),("qwen38",["core32"]),("qwen4",["core16+long"]),
                         ("qwen4",["core32+core16"])):
            with self.assertRaises(ValueError):
                check_lossless.modes(name,operators=ops)

    def test_panel_timings_count_preparation_and_validate_both_workers(self):
        rounds = [dict(order=bench_layouts.order([0,1,2],i), ns=[8000,4000,10000]) for i in range(12)]
        cases = [dict(width=w, rows=64, tokens=n, sweeps=(1 << 20)//(w//32*64*n),
                      output=f"{w*n:016x}", rounds=rounds)
                 for w in (512,1152,2048,2304,4096,8192) for n in (8,16,32,64)]
        self.assertEqual(report_cache.panel_sample(cases[-2]), ([4,2,5],[2,.8],[12,0]))
        for change in (dict(width=0),dict(rows=32),dict(tokens=7),dict(sweeps=0),dict(output="oops"),
                       dict(rounds=rounds[:-1]),dict(rounds=rounds[::-1]),
                       dict(rounds=[dict(rounds[0],ns=[20,10,False])]+rounds[1:])):
            with self.assertRaises(ValueError):
                report_cache.panel_sample(dict(cases[0],**change))
        with tempfile.TemporaryDirectory() as tmp:
            def write(mask, samples):
                data = dict(mask=mask, kernels=["ordered","diagonal","inputs"], cases=samples)
                (Path(tmp)/f"panels-{mask}.json").write_text(json.dumps(data), encoding="utf8")
            write("0x4", cases)
            write("0x10000", cases[::-1])
            self.assertEqual(sum("2.000×" in line for line in report_cache.panel_kernels(Path(tmp))),48)
            for bad in (cases[:-1], cases+cases[:1], [dict(cases[0],output="0"*16)]+cases[1:]):
                write("0x10000", bad)
                with self.assertRaises(ValueError):
                    report_cache.panel_kernels(Path(tmp))

    def test_record_kernel_requires_consistent_repacking(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        op = "cpu-op-records"
        trace = ["llmcpu repacked 4 Q4_K records, 4608 bytes, 1.21 ms", "llmcpu Q4_K records AVX-VNNI"]
        for name in ("inkling2","qwen4","qwen38"):
            self.assertEqual(check_lossless.modes(name,operators=["records"]),["cpu",op])
        self.assertEqual(check_lossless.kernel_env(op)["LLMCPU_Q4_RECORDS"],"1")
        split = "cpu-op-split"
        alternate = [trace[0],"llmcpu Q4_K split AVX-VNNI"]
        self.assertEqual(check_lossless.kernel_env(split)["LLMCPU_Q4_RECORDS"],"2")
        check_lossless.layout_dispatch(split,base+alternate)
        for variant,wrong in ((split,trace),(op,alternate),(split,alternate+trace[1:]),("cpu",alternate)):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(variant,base+wrong)
        with self.assertRaises(ValueError):
            check_lossless.operator_set("split+records")
        self.assertEqual(check_lossless.kernel_env("cpu")["LLMCPU_Q4_RECORDS"],"0")
        check_lossless.layout_dispatch(op,base+trace)
        for hits in ([],trace[:1],trace[1:],trace*2,[trace[0].replace("4608","4607"),trace[1]],
                     [trace[0].replace("1.21","0.00"),trace[1]]):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(op,base+hits)
        with self.assertRaises(ValueError):
            check_lossless.layout_dispatch("cpu",base+trace)

    def test_depth_mix_requires_graph_evidence(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        op = "cpu-op-depth"
        traces = base+["llmcpu depth mix AVX2-FMA"]
        self.assertEqual(check_lossless.modes("inkling2",operators=["depth"]),["cpu",op])
        self.assertEqual(check_lossless.kernel_env(op)["LLMCPU_DEPTH_MIX"],"1")
        check_lossless.layout_dispatch(op,traces)
        for kind, lines in ((op,base),("cpu",traces),(op,traces+traces)):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind,lines)
        for label in ("depth+depth","wrong","depth+"):
            with self.assertRaises(ValueError):
                check_lossless.modes("inkling2",operators=[label])
        with self.assertRaises(ValueError):
            check_lossless.modes("qwen4",operators=["depth"])
        with self.assertRaises(ValueError):
            check_lossless.modes("inkling2",operators=["conv+depth","depth+conv"])
        both=traces+["llmcpu four-tap convolution AVX2","llmcpu dynamic taps AVX2"]
        check_lossless.layout_dispatch("cpu-op-depth+conv",both)
        for lines in (traces, both[:-1], both[1:]):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch("cpu-op-depth+conv",lines)

    def test_inkling_planes_and_pair(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        traces = base+["llmcpu depth mix AVX2-FMA","llmcpu depth planes AVX2","llmcpu paired RMS AVX2"]
        mode = "depth+planes+pair"
        kind = "cpu-op-"+mode
        self.assertEqual(check_lossless.modes("inkling2",operators=[mode]),["cpu",kind])
        check_lossless.layout_dispatch(kind,traces)
        for wrong in (traces[:-1],traces[:2]+traces[-1:],traces+traces[-1:]):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind,wrong)
        for label in ("planes","pair+planes"):
            with self.assertRaises(ValueError):
                check_lossless.modes("inkling2",operators=[label])
        for label in ("pair","depth+planes"):
            with self.assertRaises(ValueError):
                check_lossless.modes("qwen4",operators=[label])

    def test_inkling_controller_requires_matching_kernel_and_storage(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        storage = ["llmcpu compact controller 96 matrices"]
        for i, mode in enumerate(("gate","rank","short"),1):
            kind = "cpu-op-"+mode
            self.assertEqual(check_lossless.modes("inkling2",operators=[mode]),["cpu",kind])
            self.assertEqual(check_lossless.kernel_env(kind)["LLMCPU_CTRL"],str(i))
            traces = base+["llmcpu controller AVX2 mode "+str(i)]
            full = traces+storage if i == 3 else traces
            check_lossless.layout_dispatch(kind,full)
            for wrong in (base,full*2,traces if i == 3 else traces+storage,
                          traces+["llmcpu compact controller 0 matrices"]):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(kind,wrong)
            with self.assertRaises(ValueError):
                check_lossless.modes("qwen4",operators=[mode])
            with self.assertRaises(ValueError):
                check_lossless.modes("inkling2",operators=["conv+gate+"+mode])
        self.assertEqual(check_lossless.kernel_env("cpu-op-depth+conv+rms+short")["LLMCPU_CTRL"],"3")

    def test_inkling_index_requires_complete_calibration(self):
        kind="cpu-op-rank+index"
        base=["llmcpu Q4_K AVX-VNNI","llmcpu controller AVX2 mode 2"]
        entry="llmcpu gate index ready 15364 exceptions 201.009 ms"
        mode="llmcpu indexed tanh AVX2"
        check_lossless.layout_dispatch(kind,base+[mode,entry])
        for lines in ([entry],[mode],[mode,entry,entry],[mode,entry.replace("ready","disabled")],
                      [mode,entry.replace("15364","40000")],[mode,entry.replace("201.009","0.000")]):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind,base+lines)
        for incompatible in ("index","rms+index","depth+index"):
            with self.assertRaises(ValueError):
                check_lossless.modes("inkling2",operators=[incompatible])

    def test_rms_dispatch_modes_are_distinct(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        for i, mode in enumerate(("rows","rms"),1):
            kind = "cpu-op-"+mode
            self.assertEqual(check_lossless.modes("qwen4",operators=[mode]),["cpu",kind])
            self.assertEqual(check_lossless.kernel_env(kind)["LLMCPU_RMS"],str(i))
            trace = ["llmcpu RMS norm AVX2 mode "+str(i)]
            check_lossless.layout_dispatch(kind,base+trace)
            for wrong in (base,base+trace*2,base+["llmcpu RMS norm AVX2 mode "+str(3-i)]):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(kind,wrong)
        with self.assertRaises(ValueError):
            check_lossless.modes("inkling2",operators=["rows+rms"])
        with self.assertRaises(ValueError):
            check_lossless.modes("qwen38",operators=["conv+rms"])

    def test_bf16_staging_is_independent_of_q8_tiling(self):
        panels = ["weights", "tokens", "balanced"]
        base = ["llmcpu Q4_K AVX-VNNI"]
        self.assertEqual(check_lossless.modes("qwen4",panels=panels),
                         ["cpu","cpu-stage-weights","cpu-stage-tokens","cpu-stage-balanced"])
        check_lossless.layout_dispatch("cpu",base,panels=panels)
        for no,label in enumerate(panels,1):
            kind = "cpu-stage-"+label
            config = check_lossless.kernel_env(kind,panels=panels)
            self.assertEqual(config["LLMCPU_DIAGONAL"],"0")
            self.assertEqual(config["LLMCPU_BF_PANEL"],str(no))
            check_lossless.layout_dispatch(kind,base+[f"llmcpu staged BF16 prompt {no}"],panels=panels)
            for lines in (base,base+["llmcpu staged BF16 prompt 0"]):
                with self.assertRaises(ValueError):
                    check_lossless.layout_dispatch(kind,lines,panels=panels)
        with self.assertRaises(ValueError):
            check_lossless.modes("qwen4",panels=["64x64x2","weights"])

    def test_combined_layout_dispatch(self):
        self.assertEqual(check_lossless.modes("inkling2",combined=True)[-1],"cpu-joint")
        self.assertEqual(check_lossless.modes("qwen4",combined=True)[-1],"cpu-upper-bf12")
        for args in (("qwen38",False,False),("inkling2",True,False),("qwen4",False,True)):
            with self.assertRaises(ValueError):
                check_lossless.modes(*args,combined=True)
        lines = ["llmcpu reversible FP32 72/72 matrices", "llmcpu reversible FP32 decode"]
        for name in ("Q8_0", "Q5_0"):
            lines.extend([f"llmcpu mapped {name} palettes 10 matrices", f"llmcpu exact {name} palette decode",
                          f"llmcpu joint {name} palette decode"])
        bench.layout_evidence("cpu-joint",lines)
        routed = check_lossless.modes("inkling2", routed=True)
        self.assertEqual(routed, ["cpu","cpu-joint8","cpu-routed8","cpu-routed"])
        self.assertEqual(check_lossless.storage("cpu-routed8"), "cpu-joint8")
        self.assertEqual(check_lossless.kernel_env("cpu-joint8")["LLMCPU_JOINT_BATCH"], "0")
        self.assertEqual(check_lossless.kernel_env("cpu-routed8")["LLMCPU_JOINT_BATCH"], "7")
        trace = lines + ["llmcpu joint routed batch", "llmcpu Q8_0 AVX-VNNI"]
        check_lossless.layout_dispatch("cpu-routed", trace)
        for kind, proof in (("cpu-routed", trace[:-2]+trace[-1:]), ("cpu-joint",trace)):
            with self.assertRaises(ValueError):
                check_lossless.layout_dispatch(kind, proof)
        with self.assertRaises(ValueError):
            check_lossless.modes("qwen4", routed=True)
        for i in range(len(lines)):
            with self.assertRaises(ValueError):
                bench.layout_evidence("cpu-joint",lines[:i]+lines[i+1:])

    def test_screened_history_needs_an_independent_direct_control(self):
        case = dict(case="32",inputs=32,outputs=64,input_sha256="a"*64,output_sha256="b"*64)
        direct = dict(cases=[case],evidence=["llmcpu Q4_K AVX-VNNI"])
        logs = ["llmcpu recent screened target AVX2", "llmcpu recent target logits AVX2",
                "llmcpu recent MTP AVX2 4096 prefix, 8 per tile"]
        cases = [dict(case,drafted=2,accepted=1)]
        shadow = dict(mode="shadow",cases=cases,evidence=logs+["llmcpu masked reference candidates"])
        real = dict(mode="screen",cases=cases,evidence=logs)
        data = dict(name="qwen4",neural=3,recent=True,direct=direct,records=[shadow,real])
        check_screen.recent_coverage(data)
        invalid = [dict(neural=None),dict(recent=False),dict(direct=None),
                   dict(direct=dict(direct,cases=[dict(case,output_sha256="c"*64)])),
                   dict(direct=dict(direct,evidence=direct["evidence"]+logs)),
                   dict(records=[dict(shadow,evidence=logs),real]),
                   dict(records=[shadow,dict(real,evidence=shadow["evidence"])])]
        invalid += [dict(records=[shadow,dict(real,evidence=logs[:i]+logs[i+1:])]) for i in range(3)]
        for bad in invalid:
            with self.assertRaises(ValueError):
                check_screen.recent_coverage(dict(data,**bad))

    def test_operator_presets_are_isolated_and_require_the_bundled_runtime(self):
        for filename in local.MODELS.values():
            model = Path(filename)
            env = {"LLMCPU_SYNC":"3"}
            expected = local.select_operators(model, "cpu", None, env)
            self.assertEqual(env, dict(LLMCPU_SYNC="3", **expected))
            self.assertEqual(expected["LLMCPU_GROUPED_KV"], "1")
            for backend, server in [("cpu", Path("other")), ("cuda", None), ("stock", None)]:
                with self.assertRaises(ValueError):
                    local.select_operators(model, backend, server, {})
            with self.assertRaisesRegex(ValueError, "LLMCPU_GROUPED_KV"):
                local.select_operators(model, "cpu", None, {"LLMCPU_GROUPED_KV":"0"})
            expected.clear()
            self.assertTrue(local.operator_profile(filename))
        with self.assertRaises(ValueError):
            local.operator_profile("unrelated.gguf")

    def test_paired_qwen_operator_profile(self):
        model = Path(local.MODEL_FILES["qwen3-0.6b"])
        expected = dict(LLMCPU_KV512="1", LLMCPU_KV512_PREFETCH="1", LLMCPU_KV512_LONG="1",
                        LLMCPU_GROUPED_KV="0", LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1")
        env = {"LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}
        profile = local.select_operators(model, "cpu", None, env)
        self.assertEqual(profile, expected)
        self.assertEqual(env, dict(LLMCPU_AVX512="0", LLMCPU_VNNI="0", **expected))
        profile.clear()
        self.assertEqual(local.operator_profile(model.name), expected)
        for key, value in expected.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                local.select_operators(model, "cpu", None, {key:"0" if value=="1" else "1"})
        for engine, server in (("stock", None), ("cuda", None), ("cpu", Path("other"))):
            with self.assertRaises(ValueError):
                local.select_operators(model, engine, server, {})

    def test_paired_qwen_operator_trace(self):
        status = local.paired_attention_status
        marker = "llmcpu paired KV AVX-512"
        hint = "llmcpu paired KV prefetch AVX-512"
        long = "llmcpu paired KV long AVX-512"
        medium = "llmcpu paired KV medium AVX-512"
        self.assertIn("LLMCPU_KV512_MID=1", status([medium]))
        self.assertIn("1,025", status([]))
        self.assertEqual(status([marker, medium + " text"]), status([marker]))
        self.assertEqual(status([marker, medium]), "Paired attention used AVX-512, 1,025 to 2,048 cache positions.")
        self.assertEqual(status([marker, hint, medium, long]),
                         "Paired attention used AVX-512, prefetch, 1,025 to 2,048 cache positions, extended range.")
        self.assertIn("stayed off", status([]))
        self.assertIn("stayed off", status([hint, long, marker+" text"]))
        self.assertEqual(status([marker]), "Paired attention used AVX-512.")
        self.assertEqual(status([marker,hint]), "Paired attention used AVX-512, prefetch.")
        self.assertEqual(status([marker,hint,long]), "Paired attention used AVX-512, prefetch, extended range.")

    def test_prompt_attention_trace(self):
        status = local.prompt_attention_status
        mark = "llmcpu tiled attention AVX-512"
        pack = "llmcpu tiled attention K pack AVX-512"
        mask = "llmcpu tiled attention mask AVX-512"
        for trace in ([], [pack, mark+" text"], ["llmcpu paired KV AVX-512"]):
            self.assertIn("stayed off", status(trace))
        self.assertIn("uniform mask shortcut alone", status([mask]))
        self.assertEqual(status([mark]), "Prompt attention used AVX-512.")
        self.assertEqual(status([pack, mark]), "Prompt attention used AVX-512, key transpose.")
        self.assertEqual(status([mark, mask]), "Prompt attention used AVX-512, uniform masks.")
        for trace in ([mask, pack, mark], [pack, mark, mask]):
            self.assertEqual(status(trace), "Prompt attention used AVX-512, key transpose, uniform masks.")

    def test_prompt_reduction_trace(self):
        status = local.prompt_attention_status
        mark = "llmcpu tiled attention AVX-512"
        maximum = "llmcpu tiled attention max AVX-512"
        softmax = "llmcpu tiled attention softmax AVX-512"
        self.assertIn("stayed off", status([maximum, softmax]))
        self.assertEqual(status([mark, maximum+" disabled", softmax+"?"]), "Prompt attention used AVX-512.")
        self.assertEqual(status([mark, maximum]), "Prompt attention used AVX-512, maximum.")
        self.assertEqual(status([softmax, mark]), "Prompt attention used AVX-512, softmax.")
        self.assertEqual(status([mark, softmax, maximum, softmax]),
                         "Prompt attention used AVX-512, maximum, softmax.")

    def test_four_query_operator_profile(self):
        model = Path(local.MODEL_FILES["qwen3-4b"])
        expected = dict(LLMCPU_GROUPED_KV="0", LLMCPU_KV512="1", LLMCPU_KV512_PREFETCH="1",
                        LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1")
        env = {"LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}
        self.assertEqual(local.select_operators(model, "cpu", None, env), expected)
        self.assertEqual(env, dict(LLMCPU_AVX512="0", LLMCPU_VNNI="0", **expected))
        for key, value in expected.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                local.select_operators(model, "cpu", None, {key:"0" if value=="1" else "1"})
        for engine, server in (("stock", None), ("cuda", None), ("cpu", Path("other"))):
            with self.assertRaises(ValueError):
                local.select_operators(model, engine, server, {})

    def test_four_query_prompt_controls(self):
        small = local.operator_profile(local.MODEL_FILES["qwen3-0.6b"])
        large = local.operator_profile(local.MODEL_FILES["qwen3-4b"])
        self.assertEqual(small.pop("LLMCPU_KV512_LONG"), "1")
        self.assertEqual(small, large)
        self.assertNotIn("LLMCPU_KV512_LONG", large)
        self.assertEqual(local.operator_profile(local.MODEL_FILES["qwen3-0.6b"])["LLMCPU_KV512_LONG"], "1")

    def test_four_query_preset_uses_mapped_weights(self):
        model = Path(local.MODEL_FILES["qwen3-4b"])
        small = Path(local.MODEL_FILES["qwen3-0.6b"])
        with patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(cache, "options", side_effect=RuntimeError("preflight")) as load:
            for target, options, mode in (
                    (model, {}, "mapped"), (model, {"weights":"mapped"}, "mapped"),
                    (model, {"tuned_ops":False}, "auto"), (small, {}, "auto")):
                with self.subTest(target=target, options=options), self.assertRaisesRegex(RuntimeError, "preflight"):
                    with local.running(target, "cpu", 3, 4096, **({"tuned_ops":True} | options)):
                        self.fail("Unexpected server launch")
                self.assertEqual(load.call_args.args[2], mode)
            load.reset_mock()
            invalid = [dict(weights=w) for w in cache.MODES if w not in ("auto", "mapped")]
            invalid.extend((dict(create=Path("pack")), dict(pack_dir=Path("pack"), weights="mapped")))
            for options in invalid:
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "--weights mapped"):
                    with local.running(model, "cpu", 3, 4096, tuned_ops=True, **options):
                        self.fail("Unexpected server launch")
            load.assert_not_called()

    def test_four_query_preset_dispatch(self):
        base = "llmcpu paired KV AVX-512"
        four = "llmcpu paired KV four queries AVX-512"
        hint = "llmcpu paired KV prefetch AVX-512"
        status = local.paired_attention_status
        for markers in ([], [base, hint], [four], [base, four+" more"]):
            text = status(markers, four_queries=True)
            for phrase in ("stayed off", "three workers", "2,049", "4,096", "padding"):
                self.assertIn(phrase, text)
        self.assertEqual(status([base, four], four_queries=True),
                         "Paired attention used AVX-512, four queries per KV head.")
        self.assertEqual(status([base, hint, four], four_queries=True),
                         "Paired attention used AVX-512, four queries per KV head, prefetch.")
        medium = "llmcpu paired KV medium AVX-512"
        self.assertEqual(status([base, four, medium], four_queries=True), status([base, four], four_queries=True))
        for phrase in ("4,097", "8,192", "LLMCPU_KV512_LONG=1"):
            self.assertIn(phrase, status([], four_queries=True))
        long = "llmcpu paired KV long AVX-512"
        self.assertEqual(status([base, hint, four, long], four_queries=True),
                         "Paired attention used AVX-512, four queries per KV head, prefetch, extended range.")

    def test_gpt_oss_operator_profile(self):
        model = Path(local.MODEL_FILES[local.PREFIX_OSS])
        env = {"LLMCPU_AVX512":"0"}
        expected = dict(LLMCPU_RAW_DEMAND="1", LLMCPU_RAW_META="0", LLMCPU_RAW_NEXT="0")
        self.assertEqual(local.select_operators(model, "cpu", None, env), expected)
        self.assertEqual(env, dict(LLMCPU_AVX512="0", **expected))
        for key, value in (("LLMCPU_RAW_DEMAND","0"), ("LLMCPU_RAW_META","1"),
                           ("LLMCPU_RAW_NEXT","observe"), ("LLMCPU_RAW_NEXT","issue")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                local.select_operators(model, "cpu", None, {key:value})
        for engine, server in (("stock", None), ("cuda", None), ("cpu", Path("other"))):
            with self.assertRaises(ValueError):
                local.select_operators(model, engine, server, {})

    def test_gpt_oss_preset_streams_original_weights(self):
        model = Path(local.MODEL_FILES[local.PREFIX_OSS])
        with patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(cache, "options", side_effect=RuntimeError("preflight")) as load:
            for tuned, weights, mode in ((True,"auto","stream-gguf"), (True,"stream-gguf","stream-gguf"),
                                         (False,"auto","auto"), (False,"mapped","mapped")):
                with self.subTest(tuned=tuned, weights=weights), self.assertRaisesRegex(RuntimeError, "preflight"):
                    with local.running(model, "cpu", 3, 2048, tuned_ops=tuned, weights=weights):
                        self.fail("Unexpected server launch")
                self.assertEqual(load.call_args.args[2], mode)
            load.reset_mock()
            invalid = [dict(weights=w) for w in cache.MODES if w not in ("auto", "stream-gguf")]
            invalid.extend((dict(create=Path("pack")), dict(pack_dir=Path("pack"), weights="stream-gguf")))
            for options in invalid:
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "--weights stream-gguf"):
                    with local.running(model, "cpu", 3, 2048, tuned_ops=True, **options):
                        self.fail("Unexpected server launch")
            load.assert_not_called()

    def test_gpt_oss_expert_read_status(self):
        status = local.expert_read_status
        full = "llmcpu raw GGUF demand routes 24 projections 72 selected_bytes 256 hint_bytes 128 fallback 0"
        cached = full.replace("hint_bytes 128", "hint_bytes 0")
        self.assertEqual(status([full, cached]), "Expert reads used the current layer's selected projections.")
        self.assertIn("No current-layer", status(["llmcpu prefetched dense GGUF tensors"]))
        for partial in (full+" other", full.replace("24", "23"), full.replace("72", "71"),
                        full.replace("fallback 0", "fallback 1")):
            self.assertIn("fallback", status([full, partial]))

    def test_operator_reports_require_matching_dispatch_and_controls(self):
        name = local.MODELS["qwen38"]
        ops = local.operator_profile(name)
        lines = ["llmcpu grouped KV F16C", "llmcpu pipelined delta AVX2-FMA"]
        bench.operator_evidence("cpu-hybrid", name, ops, lines)
        for engine, profile, evidence in [
                ("cpu", ops, lines[1:]), ("cpu", ops, lines * 2), ("cuda", ops, lines),
                ("cpu", local.operator_profile(local.MODELS["inkling2"]), lines)]:
            with self.assertRaises(ValueError):
                bench.operator_evidence(engine, name, profile, evidence)
        records = [dict(engine=e, operators=ops) for e in ("cpu", "cpu-exact")]
        self.assertIn("DELTA_PIPE=1", bench.operator_description(records + [dict(engine="cuda")])[0])
        with self.assertRaises(ValueError):
            bench.operator_description(records + [dict(engine="cpu-auto")])
        self.assertEqual(bench.operator_description([dict(engine="cpu")]), [])

    def test_grouped_bf16_needs_tables_and_full_group_kernels(self):
        opts = dict(model="qwen4", transpose_mtp=3, bf12=True)
        table = ["llmcpu mapped dense BF16 130 matrices, 285278560 bytes"]
        pair = ["llmcpu BF16 lookup pair AVX2"]
        triple = ["llmcpu BF16 lookup triple AVX2"]
        check_verification.bf12_dispatch("qwen4",[],1,False,False)
        for width, kernels in ((2,pair),(3,triple),(4,pair),(5,pair+triple),(6,triple),
                               (7,pair+triple),(8,pair+triple)):
            kinds = bench_layouts.data_modes(dict(opts,transpose_mtp=width-1))
            self.assertEqual(kinds,["cpu-transpose","cpu-bf12-group"])
            check_verification.bf12_dispatch("qwen4",table,width,True,False)
            check_verification.bf12_dispatch("qwen4",table+kernels,width,True,True)
            for lines in ([],kernels,table+kernels[:-1],table+kernels*2,table*2+kernels):
                with self.assertRaises(ValueError):
                    check_verification.bf12_dispatch("qwen4",lines,width,True,True)
        for change in (dict(transpose_mtp=None),dict(model="qwen38"),dict(twin=True),dict(sliced=True)):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(dict(opts,**change))

    def test_sliced_q8_products_need_their_own_dispatch(self):
        trace = ["llmcpu Q8_0_slice AVX-VNNI"]
        opts = dict(model="qwen4", transpose_mtp=3, sliced=True)
        check_verification.slice_dispatch("qwen4",[],1,False)
        for width in range(3,9):
            kinds = bench_layouts.data_modes(dict(opts,transpose_mtp=width-1))
            self.assertEqual(kinds,["cpu-transpose","cpu-sliced"])
            check_verification.slice_dispatch("qwen4",trace,width,True)
        for change in (dict(transpose_mtp=None),dict(transpose_mtp=1),dict(model="inkling2"),
                       dict(trim_mtp=7),dict(twin=True)):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(dict(opts,**change))
        for name,lines,width,flag in (("inkling2",trace,4,True),("qwen4",trace,2,True),
                                     ("qwen4",[],8,True),("qwen4",trace*2,4,True),
                                     ("qwen4",trace,4,False),("qwen4",trace,4,1)):
            with self.assertRaises(ValueError):
                check_verification.slice_dispatch(name,lines,width,flag)

    def test_four_position_second_row_requires_correct_kernel(self):
        opts = dict(model="qwen4",transpose_mtp=3,twin=True)
        self.assertEqual(bench_layouts.data_modes(opts),["cpu-transpose","cpu-twin","cpu-integer"])
        for change in (dict(transpose_mtp=None),dict(transpose_mtp=4),dict(model="inkling2"),dict(trim_mtp=7)):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(dict(opts,**change))
        check_verification.twin_dispatch("qwen4",[],4,0)
        exact = ["llmcpu Q8 integer correction AVX-VNNI"]
        for mode in (1,2):
            trace = [f"llmcpu Q8 two rows mode {mode}"]
            live = trace + (exact if mode==2 else [])
            check_verification.twin_dispatch("qwen4",live,4,mode)
            for m,lines,w,v in (("qwen4",live,4,0),("qwen4",live,3,mode),("qwen4",[],4,mode),
                                ("qwen4",live*2,4,mode),("inkling2",live,4,mode),("qwen4",live,4,3-mode),
                                ("qwen4",trace+(exact if mode==1 else []),4,mode)):
                with self.assertRaises(ValueError):
                    check_verification.twin_dispatch(m,lines,w,v)

    def test_q8_token_layouts_require_the_selected_width_and_kernel(self):
        self.assertEqual(set(check_verification.TRANSPOSE_BITS.values()), {1<<i for i in range(7)})
        for n in range(1,8):
            config = dict(model="qwen4", transpose_mtp=n)
            if n in (1,3):
                self.assertEqual(bench_layouts.data_modes(config),["cpu","cpu-dual","cpu-transpose"])
            else:
                self.assertEqual(bench_layouts.data_modes(config),["cpu","cpu-transpose"])
                with self.assertRaises(ValueError):
                    check_verification.transpose_dispatch("qwen4",[f"llmcpu Q8_0_dual{n+1} AVX-VNNI"],n+1,"dual")
            for key in (("transpose","dual") if n in (1,3) else ("transpose",)):
                trace = [f"llmcpu Q8_0_{key}{n+1} AVX-VNNI"]
                check_verification.transpose_dispatch("qwen4",trace,n+1,key)
                check_verification.transpose_dispatch("qwen4",[],n+1,None)
                for model, lines, width, mode in (("qwen4",trace,n+1,None), ("qwen4",trace,2 if n>1 else 4,key),
                        ("qwen4",trace*2,n+1,key), ("qwen4",[],n+1,key), ("inkling2",trace,n+1,key)):
                    with self.assertRaises(ValueError):
                        check_verification.transpose_dispatch(model, lines, width, mode)
            for patch in (dict(model="inkling2"), dict(transpose_mtp=8),dict(transpose_mtp=0),dict(pipe_mtp=n),
                          dict(operators=["rms"]),dict(builds=True)):
                with self.assertRaises(ValueError):
                    bench_layouts.data_modes(dict(config,**patch))

    def test_mtp_experts_require_a_full_group(self):
        logs = ["llmcpu Q4_K AVX-VNNI","llmcpu recent target logits AVX2",
                "llmcpu recent MTP AVX2 4096 prefix, 8 per tile"]
        for n in (1,3,7):
            data = dict(model="qwen4",pipe_mtp=n)
            self.assertEqual(bench_layouts.data_modes(data),["cpu","cpu-pipe"])
            item = dict(evidence=logs,draft_tokens=n,projection=dict(recent=True,keep=4096))
            bench_layouts.draft_evidence("recent","cpu",item,n,pipe=True)
            joined = dict(item,evidence=logs+[f"llmcpu Q4_K expert pipeline AVX-VNNI {n+1}"])
            bench_layouts.draft_evidence("recent","cpu-pipe",joined,n,pipe=True)
            for mode,wrong in (("cpu",joined),("cpu-pipe",item)):
                with self.assertRaises(ValueError):
                    bench_layouts.draft_evidence("recent",mode,wrong,n,pipe=True)
        for bad in (dict(builds=True),dict(model="inkling2"),dict(pipe_mtp=4),dict(operators=["pipe"])):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(dict(data,**bad))

    def test_variable_mtp_limits_check_active_widths_and_preserve_outputs(self):
        for change in (dict(model="inkling2"),dict(trim_mtp=3),dict(transpose_mtp=2),
                       dict(operators=["core16"]),dict(vocabulary="fit"),dict(pipe_mtp=1)):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(dict(dict(model="qwen4",trim_mtp=7),**change))
        for cap in (7,15):
            logs = ["llmcpu Q4_K AVX-VNNI","llmcpu recent target logits AVX2",
                    "llmcpu recent MTP AVX2 4096 prefix, 8 per tile","llmcpu draft cost window",
                    "llmcpu MTP prefix 5 3"]
            if cap==15:
                logs.append("llmcpu MTP cost cap 15")
            sessions = {}
            for variant,mask in bench_layouts.TRIM_MASKS.items():
                enabled = [f"llmcpu Q8_0_transpose{width} AVX-VNNI"
                           for width,bit in check_verification.TRANSPOSE_BITS.items() if mask & bit]
                sessions[variant] = dict(batch={}, threads=8, mask=None, checkpoints_disabled=True,
                    weights="adaptive", evidence=logs+enabled, draft_tokens=cap, transpose_mask=mask,
                    projection=dict(recent=True,keep=4096))
            data = dict(model="qwen4", trim_mtp=cap, sessions=sessions, rounds=4)
            modes = bench_layouts.data_modes(data)
            trial = dict(input_sha256="0"*64, output_sha256="a"*64, ttft_s=.15, wall_s=.45,
                         visible_s=.16, itl_median_ms=50., itl_p95_ms=52.)
            def run(k,i):
                return dict(trial, variant=k, timings=dict(predicted_n=7,prompt_n=32,
                            predicted_per_second=20,draft_n=6+i,draft_n_accepted=4))
            runs = [[run(k,i) for k in bench_layouts.order(modes,i)] for i in range(4)]
            data["cases"] = [dict(input_tokens=32, output_tokens=7, input_sha256=trial["input_sha256"], trials=runs)]
            bench_layouts.validate(data)
            for change in (dict(evidence=logs),dict(evidence=logs+["llmcpu Q8_0_transpose5 AVX-VNNI"]),
                           dict(transpose_mask=63),dict(evidence=logs+["llmcpu Q8_0_dual2 AVX-VNNI"])):
                with self.assertRaises(ValueError):
                    bench_layouts.trim_evidence("cpu-width4",dict(sessions["cpu-width4"],**change),cap)
            runs[1][0]["output_sha256"]="c"*64
            with self.assertRaisesRegex(ValueError,"token stream"):
                bench_layouts.validate(data)
            runs[1][0]["output_sha256"]=trial["output_sha256"]
            runs[1][0]["timings"]["draft_n"]=3
            with self.assertRaisesRegex(ValueError,"proposals"):
                bench_layouts.validate(data)

    def test_isolate_mtp_dot_at_fixed_acceptance(self):
        for opts in (dict(model="inkling2"), dict(draft_q40="partial"), dict(operators=["rms"]),
                     dict(vocabulary="fit"), dict(prefetch=True)):
            data = dict(model="qwen4", draft_q40="full")
            data.update(opts)
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(data)
        for method in ("full", "recent"):
            shortlist = method == "recent"
            logs = ["llmcpu Q4_K AVX-VNNI"]
            kernel = ["llmcpu Q4_0 AVX-VNNI", "llmcpu Q4_0 matrix AVX-VNNI"]
            if shortlist:
                logs += ["llmcpu recent target logits AVX2", "llmcpu recent MTP AVX2 4096 prefix, 8 per tile"]
                kernel.append("llmcpu Q4_0 shortlist AVX-VNNI")
            base = dict(batch={}, threads=8, mask=None, checkpoints_disabled=True, weights="adaptive", evidence=logs,
                        draft_tokens=3, projection=dict(recent=True, keep=4096) if shortlist else None)
            sessions = {"cpu": base, "cpu-q40": dict(base, evidence=logs+kernel)}
            data = dict(model="qwen4", draft_q40=method, rounds=2, sessions=sessions)
            variants = bench_layouts.data_modes(data)
            stats = dict(predicted_n=7, prompt_n=32, predicted_per_second=20, prompt_ms=149.,
                         draft_n=6, draft_n_accepted=4)
            trial = dict(input_sha256="0"*64, output_sha256="a"*64, ttft_s=.15, wall_s=.45, visible_s=.16,
                         itl_median_ms=50., itl_p95_ms=52.)
            trials = [[dict(trial, variant=k, timings=stats.copy()) for k in bench_layouts.order(variants, i)]
                      for i in range(2)]
            data["cases"] = [dict(input_tokens=32, output_tokens=7, input_sha256=trial["input_sha256"], trials=trials)]
            bench_layouts.validate(data)
            for key, value in (("draft_n", 0), ("draft_n_accepted", 3)):
                trials[1][0]["timings"][key] = value
                with self.assertRaisesRegex(ValueError, "draft work"):
                    bench_layouts.validate(data)
                trials[1][0]["timings"] = stats.copy()
            for wrong in (dict(base, draft_tokens=2), dict(base, evidence=logs+kernel),
                          dict(base, evidence=logs+["llmcpu projection check 2 3 4"])):
                with self.assertRaises(ValueError):
                    bench_layouts.draft_evidence(method, "cpu", wrong)
            with self.assertRaises(ValueError):
                bench_layouts.draft_evidence(method, "cpu-q40", base)

    def test_symbol_costs_include_fixed_block_headers(self):
        uniform = profile_codes.estimate("Q4_K", [16]*16)
        self.assertEqual(uniform["entropy"], 4.)
        self.assertEqual(uniform["huffman_saving"], 0.)
        binary = profile_codes.estimate("Q4_K", [64,192]+[0]*14)
        self.assertLess(binary["entropy"], binary["huffman"])
        self.assertAlmostEqual(binary["huffman_saving"], 2/3)
        for bad in ([1]*16, [16]*15, [1.]*16, [-1,257]+[0]*14):
            with self.assertRaises(ValueError):
                profile_codes.estimate("Q4_K", bad)

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "GGUF reference requires gguf and NumPy")
    def test_symbol_unpacking_matches_gguf_at_unit_scale(self):
        import gguf
        import numpy as np
        rng = np.random.default_rng(117)
        for kind, (size, n, bits) in profile_codes.FORMATS.items():
            data = rng.integers(0, 256, (113, size), dtype=np.uint8)
            if kind == "Q6_K":
                data[:, -2:] = [0,60]
                data[:, -18:-2] = 1
            else:
                data[:, :2] = [0,60]
                if kind == "Q4_K":
                    data[:, 2:16] = [0,0]+[1]*4+[0]*4+[1]*4
            symbols = profile_codes.symbols(kind, data)
            self.assertEqual(symbols.shape, (113, n))
            self.assertLess(int(symbols.max()), 1<<bits)
            values = symbols.view("i1") if kind == "Q8_0" else symbols.astype("i2")
            if kind in ("Q5_0", "Q6_K"):
                values -= 1 << (bits-1)
            reference = getattr(gguf.quants,kind).dequantize_blocks(data)
            np.testing.assert_array_equal(values,reference)
            with self.assertRaises(ValueError):
                profile_codes.symbols(kind, data[:, :-1])

    def test_mtp_request_boundaries_match_window_by_window(self):
        sample = dict(inputs=256, outputs=8, prompt_sha256="f"*64, output_sha256="a"*64,
                      offered=6, accepted=4, cache_n=0)
        rows = [dict(sample, inputs=n, prompt_sha256=str(n%10)*64) for n in fresh_state.ORDER]
        lines = []
        for i, _ in enumerate(rows):
            lines += [fresh_state.MARKER, f"llmcpu window 3 1 0.420000 {i+1} 19000",
                      f"llmcpu window 3 3 1.000000 132 {i+3}"]
        data = dict(model="qwen4", scope="recent", steps=8, limit=3, requests=rows, trace=lines)
        self.assertIn("20 / 30", fresh_state.report([data]))
        with self.assertRaises(ValueError):
            fresh_state.report([data, data])
        for change in (dict(outputs=6), dict(offered=5), dict(accepted=3), dict(cache_n=1),
                       dict(output_sha256="d"*64), dict(prompt_sha256="e"*64), dict(inputs=256)):
            with patch.dict(rows[-1], change), self.assertRaises(ValueError):
                fresh_state.validate(data)
        for trace in (lines[:-1], lines[1:], lines+[fresh_state.MARKER],
                      lines[:-1]+["llmcpu window 3 3 0.999900 132 123"],
                      lines[:-1]+["llmcpu window 3 4 0.200000 1 1"],
                      lines[:-1]+["llmcpu window 3 3 nan 1 1"]):
            with self.assertRaises(ValueError):
                fresh_state.validate(dict(data, trace=trace))

    def test_same_settings_across_two_binaries(self):
        base = dict(sha256="a"*64, batch={}, threads=8, mask=None, checkpoints_disabled=True,
                    weights="adaptive", evidence=["llmcpu Q4_K AVX-VNNI"])
        trial = dict(input_sha256="0"*64, output_sha256="a"*64, ttft_s=.15, wall_s=.45,
                     visible_s=.16, itl_median_ms=50., itl_p95_ms=52.,
                     timings=dict(predicted_n=7, prompt_n=32, predicted_per_second=20, prompt_ms=149.))
        trials = [[dict(trial, variant=k) for k in row] for row in (["base","test"],["test","base"])]
        case = dict(input_tokens=32, output_tokens=7, input_sha256=trial["input_sha256"], trials=trials)
        other = dict(base,sha256="b"*64)
        data = dict(model="qwen4", builds=True, cases=[case], rounds=2, sessions={"base":base,"test":other})
        bench_layouts.validate(data)
        for change in (dict(threads=4), dict(sha256="a"*64), dict(sha256="b"), dict(checkpoints_disabled=False)):
            with patch.dict(other,change), self.assertRaises(ValueError):
                bench_layouts.validate(data)
        for change in (dict(settings={"test":{"flags":1}}), dict(draft_q40="full"), dict(tiles="small"),
                       dict(build_mtp=2), dict(build_mtp=3,model="inkling2"), dict(build_mtp=1,builds=False)):
            with patch.dict(data,change), self.assertRaises(ValueError):
                bench_layouts.validate(data)
        for n in (1,3):
            data["build_mtp"]=n
            for row in trials:
                for t in row:
                    t["timings"].update(draft_n=5, draft_n_accepted=3)
            for entry in (base,other):
                entry.update(draft_tokens=n, projection=dict(recent=True,keep=4096),
                             evidence=["llmcpu Q4_K AVX-VNNI", "llmcpu recent target logits AVX2",
                                       "llmcpu recent MTP AVX2 4096 prefix, 8 per tile"])
            bench_layouts.validate(data)
            with patch.dict(other,dict(draft_tokens=n+2)), self.assertRaises(ValueError):
                bench_layouts.validate(data)

    def test_balanced_layout_order_and_identical_outputs(self):
        from collections import Counter
        for n in range(2,12):
            variants = list(range(n))
            repeat = 2 if n%2 else 1
            self.assertEqual(bench_layouts.cycle_length(variants),n*repeat)
            rows = [bench_layouts.order(variants, i) for i in range(n*repeat)]
            self.assertEqual(rows[0],bench_layouts.order(variants,n*repeat))
            for col in zip(*rows):
                self.assertEqual(Counter(col), Counter(variants*repeat))
            pairs = Counter((a, b) for row in rows for a, b in zip(row, row[1:]))
            self.assertEqual(pairs, Counter((a, b) for a in variants*repeat for b in variants if a != b))
        for bad in ([],["a"],["a","b","b"]):
            with self.assertRaises(ValueError):
                bench_layouts.order(bad, 0)
        base = dict(batch={}, threads=8, mask=None, checkpoints_disabled=True,
                    weights="adaptive", evidence=["llmcpu Q4_K AVX-VNNI"])
        upper = dict(base, evidence=base["evidence"]+[
            "llmcpu reversible FP32 2/2 matrices, 1024 -> 512 bytes", "llmcpu reversible FP32 decode"])
        trial = dict(input_sha256="0"*64, output_sha256="a"*64, ttft_s=.15, wall_s=.45, visible_s=.16,
                     itl_median_ms=50., itl_p95_ms=52.,
                     timings=dict(predicted_n=7, prompt_n=32, predicted_per_second=20, prompt_ms=149.))
        trials = [[dict(trial, variant=k) for k in row] for row in (["cpu", "cpu-upper"], ["cpu-upper", "cpu"])]
        case = dict(input_tokens=32, output_tokens=7, input_sha256=trial["input_sha256"], trials=trials)
        data = dict(model="qwen4", cases=[case], rounds=2, sessions={"cpu": base, "cpu-upper": upper})
        bench_layouts.validate(data)
        trials[-1].reverse()
        with self.assertRaises(ValueError):
            bench_layouts.validate(data)
        trials[-1].reverse()
        trials[-1][-1]["output_sha256"] = "b"*64
        with self.assertRaises(ValueError):
            bench_layouts.validate(data)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "palette verification requires NumPy")
    def test_palette_roundtrip_rejects_any_byte_change(self):
        with tempfile.TemporaryDirectory() as td, patch.object(cache, "STORE", Path(td)):
            root = Path(td)
            src = root / "tiny.gguf"
            shape = [32, 4, 2]
            n = 8
            # Different scales, lane tables and index nibbles. Index 0
            # and 15 in each lane expose high/low nibble mixups.
            values = bytes(i for i in range(16)) + bytes(255-i for i in range(16))
            original = b"".join(struct.pack("<H", 0x3c00+i)+values for i in range(n))
            src.write_bytes(b"head" + original + b"trailer")
            folder = palette.location(src)
            folder.mkdir(parents=True)
            path = folder / "3.bin"
            tables = bytearray((palette.TABLES+1)*32)
            tables[32:64] = bytes(128 ^ i for i in range(16)) + bytes(128 ^ i for i in range(240, 256))
            blocks = b"".join(bytes(j | ((15-j) << 4) for j in range(16)) +
                              struct.pack("<HH", 0x3c00+i, 8) for i in range(n))
            good = palette.HEADER.pack(palette.TAG, *shape, 3, 2) + tables + blocks
            path.write_bytes(good)
            digest = hashlib.sha256(original).hexdigest()
            item = dict(layer=3, shape=shape, blocks=n, tables=2, offset=4, original_sha256=digest,
                        file=cache.identity(path), sha256=cache.sha256(path))
            manifest = folder / "manifest.json"
            data = dict(matrices=[item], sources=cache.sources(src))
            manifest.write_text(json.dumps(data))
            self.assertEqual(palette.verify(src, full=True), (folder, 8))
            data["matrices"].append(item)
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                palette.verify(src)
            for offset in (0, 8, 20, palette.HEADER.size+32, palette.START,
                           palette.START+16, palette.START+18, -1):
                bad = bytearray(good)
                bad[offset] ^= 1
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    palette.compare(src, 4, path, shape, 3)
            path.write_bytes(good[:-1])
            with self.assertRaises(ValueError):
                palette.compare(src, 4, path, shape, 3)
            path.write_bytes(good)
            src.write_bytes(b"head" + original[:-1])
            with self.assertRaises(ValueError):
                palette.compare(src, 4, path, shape, 3)

    def test_exact_modes_require_their_own_kernel_and_compatible_runtime(self):
        base = ["llmcpu Q4_K AVX-VNNI"]
        upper = ["llmcpu reversible FP32 2/2 matrices, 1024 -> 512 bytes", "llmcpu reversible FP32 decode"]
        table = ["llmcpu mapped Q8_0 palettes 1 matrices", "llmcpu exact Q8_0 palette decode"]
        five = ["llmcpu mapped Q5_0 palettes 1 matrices", "llmcpu exact Q5_0 palette decode"]
        high = ["llmcpu mapped dense BF16 1 matrices", "llmcpu BF16 high-byte lookup AVX2"]
        paired = ["llmcpu mapped dense Q8D 3 matrices", "llmcpu paired Q8_0 AVX-VNNI"]
        tiled = ["llmcpu mapped dense Q8_0 3 matrices", "llmcpu tiled Q8_0 AVX-VNNI"]
        for kind, trace in (("cpu-upper", upper), ("cpu-palette", table), ("cpu-compact", upper+table),
                            ("cpu-palette5", five), ("cpu-palettes", table+five),
                            ("cpu-compact-all", upper+table+five), ("cpu-bf12", high),
                            ("cpu-q8d", paired), ("cpu-upper-bf12-q8d", upper+high+paired),
                            ("cpu-q8x8", tiled), ("cpu-bf12-q8x8", high+tiled),
                            ("cpu-upper-bf12-q8x8", upper+high+tiled)):
            bench.evidence(kind, base+trace)
            for i in range(len(trace)):
                with self.assertRaises(ValueError):
                    bench.evidence(kind, base+trace[:i]+trace[i+1:])
        ink = Path(local.MODELS["inkling2"])
        qwen = Path(local.MODELS["qwen4"])
        for model, backend, options in [(ink, "cuda", dict(upper=True)), (ink, "stock", dict(palette=True)),
                                        (ink, "cpu", dict(server="external", palette=True)),
                                        (qwen, "cpu", dict(palette=True)),
                                        (qwen, "cpu", dict(dense="unknown")),
                                        (ink, "cpu", dict(dense="q8"))]:
            with self.assertRaises(ValueError):
                local.lossless_options(model, backend, {}, **options)
        with patch.object(palette, "verify", return_value=(Path("test"), 17)):
            env = {}
            local.lossless_options(ink, "cpu", env, upper=True, palette=True)
            self.assertEqual((env["LLMCPU_UPPER"], env["LLMCPU_PALETTE_MASK"]), ("1", "11"))
            local.lossless_options(ink, "cpu", env, palette="both")
            self.assertEqual(env["LLMCPU_PALETTE5_MASK"], "11")
            self.assertNotIn("LLMCPU_UPPER", env)
            with patch.object(local, "tuned_host", return_value=True):
                local.lossless_options(ink, "cpu", env, palette="joint-q8")
                self.assertEqual(env["LLMCPU_JOINT_BATCH"], "7")
                env["LLMCPU_JOINT_BATCH"] = "0"
                local.lossless_options(ink, "cpu", env, palette="joint")
                self.assertEqual(env["LLMCPU_JOINT_BATCH"], "0")
            with patch.object(dense, "verify", side_effect=[Path("bf"), Path("pairs")]):
                local.lossless_options(qwen, "cpu", env, dense="bf16-q8d")
                self.assertEqual((env["LLMCPU_DENSE_BF16"], env["LLMCPU_DENSE_Q8D"]), ("bf","pairs"))
                self.assertNotIn("LLMCPU_DENSE_Q8",env)
            with patch.object(dense, "verify", side_effect=[Path("bf"), Path("eight")]):
                local.lossless_options(qwen, "cpu", env, dense="both")
                self.assertNotIn("LLMCPU_DENSE_Q8D",env)
                self.assertEqual((env["LLMCPU_DENSE_BF16"], env["LLMCPU_DENSE_Q8"]), ("bf", "eight"))
            local.lossless_options(qwen, "cpu", env)
            self.assertFalse(any(k.startswith(("LLMCPU_PALETTE", "LLMCPU_DENSE_")) for k in env))

    def test_lossless_report_checks_every_logit_not_just_winners(self):
        base = dict(prefix=32, positions=64, width=8, logits=512, different_rows=0, different_top=0,
                    evidence=["llmcpu Q4_K AVX-VNNI"], variant="cpu", threads=8, batch_threads=24,
                    weights="repack", expert_rows=64, expert_strip=8, batch_min=32, matrix_rows=16,
                    prefix_sha256="0"*64, input_sha256="1"*64, top_sha256="2"*64, logits_sha256="3"*64)
        variant = dict(base, variant="cpu-upper", evidence=base["evidence"]+[
            "llmcpu reversible FP32 2/2 matrices, 1024 -> 512 bytes", "llmcpu reversible FP32 decode"])
        data = dict(model="qwen4", prefix=32, runs=[base, variant])
        check_lossless.check_run(data)
        for changes in (dict(logits_sha256="e"*64), dict(threads=4), dict(prefix=31),
                        dict(logits=511), dict(positions=63), dict(different_rows=1),
                        dict(evidence=base["evidence"])):
            with self.assertRaises(ValueError):
                check_lossless.check_run(dict(data, runs=[base, dict(variant, **changes)]))
        for epilogue in ("fma", "separate"):
            logs = base["evidence"]+[f"llmcpu folded Q6_K tiled prompt AVX-VNNI 96x128 {epilogue}"]
            folded = dict(base, variant="cpu-fold6", evidence=logs)
            check_lossless.check_run(dict(data, model="qwen38", runs=[base, folded]))
            for when, flag in (("prompt", "1"), ("decode", "2"), ("both", "3")):
                name = "cpu-tiles-" + when
                control = dict(base, evidence=logs)
                trial = dict(base, variant=name, evidence=logs+["llmcpu 2D Q4_K AVX-VNNI 64x64 tail 2"])
                case = dict(data, model="qwen38", tiles=when, runs=[control, trial])
                check_lossless.check_run(case)
                self.assertEqual(check_lossless.kernel_env("cpu", when)["LLMCPU_Q4_TILES"], "0")
                self.assertEqual(check_lossless.kernel_env("cpu", when)["LLMCPU_FOLD6"], "1")
                self.assertEqual(check_lossless.kernel_env(name, when)["LLMCPU_Q4_TILES"], flag)
                for bad in ([control, dict(trial, evidence=logs)], [base, trial],
                            [dict(control, evidence=trial["evidence"]), trial]):
                    with self.assertRaises(ValueError):
                        check_lossless.check_run(dict(case, runs=bad))
                with self.assertRaises(ValueError):
                    check_lossless.check_run(dict(case, model="inkling2"))
            for bad in ([base, dict(folded, evidence=base["evidence"])],
                        [dict(base, evidence=logs), folded]):
                with self.assertRaises(ValueError):
                    check_lossless.check_run(dict(data, model="qwen38", runs=bad))


class Screen(unittest.TestCase):
    def test_private_log_after_unfinished_logger_prefix(self):
        raw = (b"llmcpu 3-bit screen AVX-VNNI\r\n"
               b"0.00.453.887 llmcpu rollback window 31\r\n"
               b"0.00.453.888 I llmcpu rollback window 7\r\n"
               b"1.01.456.111 W srv: llmcpu rollback window 1\n"
               b"0.00.222.333 I using device CUDA0\n"
               b"prompt llmcpu screen check 0 0 0 0 0 0\n")
        self.assertEqual(local.trace_evidence(raw),["llmcpu 3-bit screen AVX-VNNI",
                        "llmcpu rollback window 31","llmcpu rollback window 7","0.00.222.333 I using device CUDA0"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_code_layout_and_error_bound(self):
        import numpy as np
        rng = np.random.default_rng(2468)
        for k in (32, 256, 2048, 2304, 5120):
            w = rng.standard_normal((24, k)).astype("f4")
            w[0] = 0
            w[1, ::4] = 8
            w[2, ::4] = -8
            packed, radii = screen.pack_rows(w)
            self.assertEqual(packed.nbytes + radii.nbytes, screen.size(24, k)-screen.HEADER.size)
            # Independent reconstruction in the order consumed by the assembly.
            tiles = packed[:, :4*k].reshape(3, -1, 4, 8, 4).transpose(0, 3, 1, 2, 4).reshape(24, -1, 16)
            q = np.concatenate((tiles & 15, tiles >> 4), axis=2).astype("f8")-8
            scales = packed[:, 4*k:].copy().view("<f2").reshape(3, -1, 8).transpose(0, 2, 1)
            approx = (q * scales.reshape(24, -1, 1)).reshape(24, k)
            error = np.linalg.norm(w-approx, axis=1)
            self.assertTrue(np.all(radii >= error))
            self.assertTrue(np.all(radii[1:] < np.linalg.norm(w[1:], axis=1) * .18))
            v = rng.standard_normal((k, 5))
            bound = radii[:, None] * np.linalg.norm(v, axis=0)
            self.assertTrue(np.all(abs(w@v - approx@v) <= bound))
        for bad in (np.zeros((9, 32)), np.zeros((8, 33)), np.full((8, 32), np.nan)):
            with self.assertRaises(ValueError):
                screen.pack_rows(bad)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_three_bit_estimate_reconstructs_split_fields_and_bounds(self):
        import numpy as np
        rng = np.random.default_rng(7913)
        for k in (32, 64, 256, 2048, 5120):
            w = rng.normal(size=(24,k)).astype("<f4")
            w[0] = 0
            w[1,::8] = -3
            w[2,::8] = 3
            packed,radii = screen.pack_rows(w,3)
            self.assertEqual(packed.nbytes+radii.nbytes,screen.size(24,k,3)-screen.HEADER.size)
            a,b,c = packed[:,:3*k].reshape(3,-1,3,8,4).transpose(2,0,3,1,4).reshape(3,24,-1,4)
            q = np.concatenate([a&7,(a>>3)&7,b&7,(b>>3)&7,c&7,(c>>3)&7,
                                ((a>>5)&6)|((c>>6)&1), ((b>>5)&6)|(c>>7)],axis=2).astype(float)-4
            d = packed[:,3*k:].copy().view("<f2").reshape(3,-1,8).transpose(0,2,1)
            approx = (q*d.reshape(24,-1,1)).reshape(24,k)
            self.assertTrue(np.all(np.linalg.norm(w-approx,axis=1)<=radii))
            self.assertTrue(np.all(radii[1:] < np.linalg.norm(w[1:], axis=1)*.35))
            x = rng.normal(size=(k,3))
            self.assertTrue(np.all(abs((w-approx)@x)<=radii[:,None]*np.linalg.norm(x,axis=0)))
            again,dual = screen.pack_rows(w,3,True)
            self.assertEqual(again.nbytes+dual.nbytes,screen.size(24,k,3,True)-screen.HEADER.size)
            np.testing.assert_array_equal(packed,again)
            np.testing.assert_array_equal(dual[:,0],radii)
            self.assertTrue(np.all(np.linalg.norm(w-approx,ord=3,axis=1)<=dual[:,1]))
            # Exercise highly concentrated inputs as well as dense ones.
            x[0,1] = 1e5
            x[1:,2] = 0
            x[0,2] = 1
            r2 = dual[:,0,None]*np.linalg.norm(x,axis=0)
            r3 = dual[:,1,None]*np.linalg.norm(x,ord=1.5,axis=0)
            self.assertTrue(np.all(abs((w-approx)@x)<=np.minimum(r2,r3)))
            self.assertTrue(np.any(r3[:,2]<r2[:,2]))
        with self.assertRaises(ValueError):
            screen.pack_rows(w,2)
        with self.assertRaises(ValueError):
            screen.pack_rows(w,4,True)
        for bits in (3,4):
            lines=["llmcpu bounded greedy AVX-VNNI"]+(["llmcpu 3-bit screen AVX-VNNI"] if bits==3 else [])
            bench.evidence("cpu-screen3" if bits==3 else "cpu-screen",lines)
            with self.assertRaises(ValueError):
                bench.evidence("cpu-screen3" if bits==4 else "cpu-screen",lines)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_mixed_screen_byte_planes_and_error_bound(self):
        import numpy as np
        rng = np.random.default_rng(827)
        for k in (32,256,2304):
            w = rng.normal(size=(16,k)).astype("f4")
            w[0] = 0
            w[1] = .03125
            basis = screen.basis_rows(rng.normal(size=(10,k)))
            # Force ties across the 8/24 boundary.
            basis[0,:32] = 1
            packed,radii = screen.pack_rows(w,3,basis=basis,mixed=True)
            self.assertEqual(packed.nbytes+radii.nbytes+basis.nbytes+screen.HEADER.size,
                             screen.size(16,k,3,mixed=True))
            rebuilt = np.zeros(w.shape,dtype="f8")
            g = k//32
            for t,tile in enumerate(packed):
                for j in range(g):
                    order = sorted(range(32),key=lambda i:-basis[0,j*32+i])
                    for r in range(8):
                        a = tile[j*72+4*r:j*72+4*r+4]
                        b = tile[j*72+32+4*r:j*72+36+4*r]
                        c = int(tile[j*72+64+r])
                        codes = ([int(v)&7 for v in a]+[(int(v)>>3)&7 for v in a]+
                                 [2*(int(v)>>6) for v in a]+
                                 [2*((int(v)>>i)&3) for i in (0,2,4,6) for v in b]+
                                 [2*((c>>i)&3) for i in (0,2,4,6)])
                        scale = struct.unpack_from("<e",tile,72*g+16*j+2*r)[0]
                        for idx,v in zip(order,codes,strict=True):
                            rebuilt[8*t+r,j*32+idx] = (v-4)*scale
            np.testing.assert_array_equal(rebuilt,screen.stored_estimates(packed,basis,True))
            residual = w.astype("f8")-rebuilt
            self.assertTrue(np.all(np.linalg.norm(residual,axis=1)<=radii[:,0]))
            self.assertTrue(np.all(np.linalg.norm(residual,ord=3,axis=1)<=radii[:,1]))
            self.assertTrue(np.all(np.linalg.norm(residual*basis[0],axis=1)<=radii[:,2]))
            self.assertTrue(np.all(np.linalg.norm((residual*basis[0])@basis[1:].T,axis=1)<=radii[:,3]))
            self.assertLess(np.linalg.norm(residual),.55*np.linalg.norm(w))
        for args in (dict(bits=3),dict(bits=4,basis=basis)):
            with self.assertRaises(ValueError):
                screen.pack_rows(w,mixed=True,**args)
        traces = ["llmcpu bounded greedy AVX-VNNI","llmcpu vocabulary subspace rank 8",
                  "llmcpu mixed 3/2-bit screen AVX-VNNI"]
        bench.evidence("cpu-mixed",traces)
        for mode,lines in (("cpu-mixed",traces[:-1]),("cpu-subspace",traces),("cpu-screen3",traces),
                           ("cpu-mixed",traces+["llmcpu 3-bit screen AVX-VNNI"])):
            with self.assertRaises(ValueError):
                bench.evidence(mode,lines)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_calibrated_screen_does_not_require_an_orthogonal_basis(self):
        import numpy as np
        rng = np.random.default_rng(7021)
        for k in (32,256,2048,8192):
            w = rng.standard_normal((16,k)).astype("f4")
            w[0] = 0
            train = rng.normal(size=(17,k))
            train[:,1] *= 100
            train[:,2] = 0
            basis = screen.basis_rows(train)
            self.assertTrue(np.all((basis[0] >= .25) & (basis[0] <= 4)))
            # Duplicate two directions. The bound needs only their
            # finite norm and the actual remainder of this particular x.
            basis[3] = basis[1]
            packed,radii = screen.pack_rows(w,3,basis=basis)
            self.assertEqual(packed.nbytes+radii.nbytes+basis.nbytes+screen.HEADER.size,
                             screen.size(16,k,3,subspace=True))
            plain,r2 = screen.pack_rows(w,3,True)
            np.testing.assert_array_equal(plain,packed)
            np.testing.assert_array_equal(radii[:,:2],r2)
            a,b,c = packed[:,:3*k].reshape(2,-1,3,8,4).transpose(2,0,3,1,4).reshape(3,16,-1,4)
            q = np.concatenate([a&7,(a>>3)&7,b&7,(b>>3)&7,c&7,(c>>3)&7,
                                ((a>>5)&6)|((c>>6)&1), ((b>>5)&6)|(c>>7)],axis=2).astype(float)-4
            d = packed[:,3*k:].copy().view("<f2").reshape(2,-1,8).transpose(0,2,1)
            approx = (q*d.reshape(16,-1,1)).reshape(16,k)
            x = rng.normal(size=(7,k))
            x[0] = 0
            x[1,2] = 1e6
            x[2] = basis[1]*basis[0]
            h = x/basis[0]
            coeff = []
            for direction in basis[1:].astype("f8"):
                coeff.append(h@direction)
                h -= coeff[-1][:,None]*direction
            rad = radii[:,2,None]*np.linalg.norm(h,axis=1) + radii[:,3,None]*np.linalg.norm(coeff,axis=0)
            self.assertTrue(np.all(abs((w-approx)@x.T) <= rad))
        for bad in (np.zeros((5,16)),np.zeros((12,16)),np.full((13,16),np.nan)):
            with self.assertRaises(ValueError):
                screen.basis_rows(bad)
        basis[1] *= 12
        with self.assertRaises(ValueError):
            screen.pack_rows(w,3,basis=basis)
        with self.assertRaises(ValueError):
            screen.location(Path("unused.gguf"),4,subspace=True)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_two_bit_offset_lives_in_low_scale_bits(self):
        import numpy as np
        # Exhaust all offsets at either side of exponent boundaries, the
        # smallest normal, both signed zeros and the largest finite step.
        steps = np.array([0., 2**-25, 2**-24, 2**-14-2**-24, 2**-14, .9999,
                          1., 1.001, 31.99, 32., 65503., 65504.])
        steps = np.r_[steps, -steps]
        tag = np.arange(16,dtype=np.int16)[:,None,None]
        codes = (16*np.arange(32)%64-16-tag).astype(np.int8)
        codes = np.broadcast_to(codes,(16,len(steps),32))
        encoded = screen.affine_scales(codes,np.broadcast_to(steps[None,:,None]/16,codes.shape[:2]+(1,)))
        self.assertTrue(np.isfinite(encoded).all())
        self.assertTrue(((encoded.view("<u2") & 15) == tag).all())
        self.assertTrue((np.signbit(encoded[:,:,0]) == np.signbit(steps)).all())
        for b in range(16):
            # Exhaustive oracle, independent of the three-neighbor encoder.
            legal = np.arange(b,0x7c00,16,dtype="<u2").view("<f2").astype("f8")
            opt = abs(legal[:,None]-abs(steps)).min(axis=0)
            np.testing.assert_array_equal(abs(encoded[b,:,0].astype("f8")-steps),opt)
        bad = codes.copy()
        bad[0,0,1] += 1
        with self.assertRaises(ValueError):
            screen.affine_scales(bad,encoded)
        with self.assertRaises(ValueError):
            screen.affine_scales(codes,np.full(encoded.shape,65505./16))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_affine_codes_and_radii_reference_the_packed_estimate(self):
        import numpy as np
        try:
            helper = screen.fit_binary()
        except (ValueError,FileNotFoundError):
            self.skipTest("Build fit-screen to exercise the offline fit")
        if not helper.is_file():
            self.skipTest("Build fit-screen to exercise the offline fit")
        rng = np.random.default_rng(264)
        for k in (32,256,2048):
            basis = screen.basis_rows(rng.normal(size=(15,k)))
            basis[2] = basis[1]
            w = rng.normal(size=(16,k)).astype("f4")
            w[0] = 0
            w[1,:32] = 1e-6
            w[2,:32] = -5.
            w[3,:32] = np.tile([.75,-.25,-1.25,1.75],8)
            with screen.fitter(basis,bits=2) as optimize:
                q,scale = optimize(w.reshape(16,-1,32))
                packed,radii = screen.pack_rows(w,2,basis=basis,optimizer=optimize)
            self.assertEqual(packed.nbytes+radii.nbytes+basis.nbytes+screen.HEADER.size,
                             screen.size(len(w),k,2,fit=True))
            a = screen.stored_estimates(packed,basis,False,True)
            np.testing.assert_array_equal(a,(q*scale.astype("f8")/16).reshape(w.shape))
            np.testing.assert_array_equal(a[0],0.)
            r = w-a
            self.assertTrue(np.all(np.linalg.norm(r,axis=1) <= radii[:,0]))
            self.assertTrue(np.all(np.linalg.norm(r*basis[0],axis=1) <= radii[:,2]))
            self.assertTrue(np.all(np.linalg.norm((r*basis[0])@basis[1:].T,axis=1) <= radii[:,3]))
            self.assertLess(np.linalg.norm(r),.45*np.linalg.norm(w))
            with self.assertRaises(ValueError):
                screen.stored_estimates(packed,basis,False)
            with self.assertRaises(ValueError):
                screen.pack_rows(w,2,basis=basis)
            with self.assertRaises(ValueError):
                screen.pack_rows(w,2,basis=basis,optimizer=lambda _: (q,(scale.view("<u2")^1).view("<f2")))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_lattice_sign_removes_exactly_one_parity_bit(self):
        import numpy as np
        # Exhaust all four-bit patterns, four fields and both slope signs.
        codes=np.tile(np.arange(32)%4,(32,1,1))
        parity=(np.arange(32)[:,None,None]>>np.arange(4)[None,None,:])&1
        raw=(4*(4*codes+2*parity.repeat(8,axis=2)-7)).astype("i1")
        scale=np.full((32,1,1),.04248047)
        scale[16:]*=-1
        q,s=screen.lattice_scales(raw,scale)
        signed=np.where(parity[:,:,3:4],-1,1)
        np.testing.assert_array_equal(raw,4*q*signed)
        np.testing.assert_array_equal(np.signbit(s),np.signbit(scale*signed))
        shifted=q+screen.lattice_offsets(s)
        np.testing.assert_array_equal(shifted,4*np.where(signed<0,3-codes,codes))
        self.assertEqual(set((s.view("<u2")&7).flatten()),set(range(8)))
        self.assertLess(np.max(np.abs(s/(scale*4*signed)-1.)),.004)
        for malformed in (raw+1,raw*2,np.roll(raw,1,axis=2)):
            with self.assertRaises(ValueError):
                screen.lattice_scales(malformed,scale)
        with self.assertRaises(ValueError):
            screen.lattice_scales(raw,scale*np.inf)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_lattice_bounds_cover_the_stored_step_and_projection(self):
        import numpy as np
        try:
            helper=screen.fit_binary()
        except (ValueError,FileNotFoundError):
            self.skipTest("Build fit-screen to exercise the offline fit")
        if not helper.is_file():
            self.skipTest("Build fit-screen to exercise the offline fit")
        rng=np.random.default_rng(5142)
        for k in (256,2048,2304):
            basis=screen.basis_rows(rng.normal(size=(18,k)))
            w=rng.normal(size=(32,k)).astype("f4")
            w[0]=0
            w[1]=w[2]*1e-6
            w[3]=1
            w[4]=-w[3]
            axis=screen.shared_direction(w,basis[0])
            factors=screen.factor_rows(w,axis,basis[0])
            shift=np.outer(factors.astype("f8"),axis)
            with screen.fitter(basis,bits=2,lattice=True) as optimize:
                q,d=optimize((w-shift).astype("f4").reshape(32,-1,32))
                packed,r=screen.pack_rows(w,2,basis=basis,optimizer=optimize,shift=shift,lattice=True)
                with self.assertRaises(ValueError):
                    screen.pack_rows(w,2,basis=basis,optimizer=optimize,lattice=True)
            self.assertEqual(packed.nbytes,32*(k//32)*10)
            est=screen.stored_estimates(packed,basis,False,True,True)
            np.testing.assert_array_equal(est,(q*d.astype("f8")).reshape(32,k))
            err=w-est-shift
            u=err*basis[0]
            self.assertTrue(np.all(np.linalg.norm(err,axis=1)<=r[:,0]))
            self.assertTrue(np.all(np.linalg.norm(err,ord=3,axis=1)<=r[:,1]))
            self.assertTrue(np.all(np.linalg.norm(u,axis=1)<=r[:,2]))
            self.assertTrue(np.all(np.linalg.norm(u@basis[1:].T,axis=1)<=r[:,3]))
            self.assertLess(np.linalg.norm(err),.4*np.linalg.norm(w))
            with self.assertRaises(ValueError):
                screen.pack_rows(w,2,basis=basis,shift=shift,lattice=True,
                                 optimizer=lambda _: (q,(d.view("<u2")^1).view("<f2")))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_shared_axis_handles_opposites_and_checked_cancellation(self):
        import numpy as np
        rng = np.random.default_rng(169)
        for k in (256,2048):
            basis = screen.basis_rows(rng.normal(size=(15,k)))
            d = basis[0]
            direction = rng.normal(size=k).astype("f4")
            # Mean exactly zero. A nonzero row must initialize the solve.
            w = np.tile([direction,-direction],(8,1))
            u = screen.shared_direction(w,d)
            self.assertAlmostEqual(float(np.linalg.norm(u*d)),1.,places=5)
            coeff = screen.factor_rows(w,u,d)
            self.assertEqual(coeff.dtype,np.dtype("<f2"))
            shift = np.outer(coeff.astype("f8"),u)
            self.assertLess(np.linalg.norm(w-shift),.001*np.linalg.norm(w))
            with self.assertRaises(ValueError):
                screen.shared_direction(np.zeros_like(w),d)
            with self.assertRaises(ValueError):
                screen.factor_rows(w,2*u,d)
            with self.assertRaises(ValueError):
                screen.location(Path("unused"),3,fit=True,axis=True)
            n = len(w)
            self.assertEqual(screen.size(n,k,2,fit=True,axis=True),
                             screen.size(n,k,2,fit=True)+k*4+2*n)
            # Deliberately place a large component on the wrong side
            # of each row. The allowance must cover both magnitudes.
            shift *= 2.
            w[4:] *= -.01
            try:
                helper = screen.fit_binary()
            except (ValueError,FileNotFoundError):
                continue
            if not helper.is_file():
                continue
            with screen.fitter(basis,bits=2) as optimize:
                data,r = screen.pack_rows(w,2,basis=basis,optimizer=optimize,shift=shift)
                with self.assertRaises(ValueError):
                    screen.pack_rows(w,2,basis=basis,optimizer=optimize,shift=shift[:2])
            est = screen.stored_estimates(data,basis,False,True)
            residual = w-est-shift
            stored = np.linalg.norm(est,axis=1)+np.linalg.norm(shift,axis=1)
            self.assertTrue(np.all(np.linalg.norm(residual,axis=1)+stored*2**-12 <= r[:,0]))
            self.assertTrue(np.all(np.linalg.norm(residual*d,axis=1) <= r[:,2]))
            self.assertTrue(np.all(np.linalg.norm((residual*d)@basis[1:].T,axis=1) <= r[:,3]))
            signs,meta = screen.sign_rows(w,est,basis,shift)
            self.assertTrue(np.all(np.linalg.norm(abs(residual*d)-meta[:,:1],axis=1) <= meta[:,1]))
            np.testing.assert_array_equal(np.unpackbits(signs.reshape(n,-1,1,32),axis=2,
                                         bitorder="little").reshape(n,k),residual>=0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_fitted_three_bit_scales_against_full_least_squares(self):
        import numpy as np
        try:
            helper = screen.fit_binary()
        except (ValueError,FileNotFoundError):
            self.skipTest("Build fit-screen to exercise the offline fit")
        if not helper.is_file():
            self.skipTest("Build fit-screen to exercise the offline fit")
        rng = np.random.default_rng(7053)
        for k in (32,256,2048):
            basis = screen.basis_rows(rng.normal(size=(15,k)))
            basis[1] = basis[2]
            v = basis[1:].astype(float)
            w = rng.normal(size=(16,k)).astype("f4")
            w[0] = 0
            w[1,:32] = 0
            w[2,:32] = -3
            w[3,:32] = 1e-6
            w[4,:32] = np.tile(np.arange(-4,4),4)
            with screen.fitter(basis) as optimize:
                packed,radii = screen.pack_rows(w,3,basis=basis,optimizer=optimize)
                again,r2 = screen.pack_rows(w,3,basis=basis,optimizer=optimize)
            np.testing.assert_array_equal(again,packed)
            np.testing.assert_array_equal(radii,r2)
            self.assertEqual(packed.nbytes+radii.nbytes+basis.nbytes+screen.HEADER.size,
                             screen.size(len(w),k,3,fit=True))
            a,b,c = packed[:,:3*k].reshape(2,-1,3,8,4).transpose(2,0,3,1,4).reshape(3,16,-1,4)
            q = np.concatenate([a&7,(a>>3)&7,b&7,(b>>3)&7,c&7,(c>>3)&7,
                                ((a>>5)&6)|((c>>6)&1), ((b>>5)&6)|(c>>7)],axis=2).astype(float)-4
            d = packed[:,3*k:].copy().view("<f2").reshape(2,-1,8).transpose(0,2,1).reshape(16,-1)
            approx = (q*d[:,:,None]).reshape(w.shape)
            residual = (w-approx)*basis[0]
            np.testing.assert_array_equal(approx,screen.stored_estimates(packed,basis,False))
            # Compare the small Woodbury solve to a full least-squares
            # design. Allow one binary16 rounding step at halfway cases.
            for i in range(6):
                mat = np.zeros((k,k//32))
                mat[np.arange(k),np.arange(k)//32] = q[i].ravel()*basis[0]
                wd = (w[i]*basis[0]).astype(float)
                ref = np.linalg.lstsq(np.vstack((mat,np.sqrt(15.)*(v@mat))),
                                      np.r_[wd,np.sqrt(15.)*(v@wd)],rcond=None)[0]
                np.testing.assert_allclose(d[i],ref,rtol=.001,atol=6e-8)
            self.assertTrue(np.all(np.linalg.norm(residual,axis=1) <= radii[:,2]))
            self.assertTrue(np.all(np.linalg.norm(residual@v.T,axis=1) <= radii[:,3]))
            self.assertLess(np.linalg.norm(w-approx),.22*np.linalg.norm(w))
            np.testing.assert_array_equal(approx[0],0)
        with self.assertRaises(ValueError):
            screen.location(Path("unused.gguf"),3,mixed=True,fit=True)
        with self.assertRaises(ValueError):
            screen.pack_rows(w,3,optimizer=object())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "screen preparation requires NumPy")
    def test_sign_plane_and_bound_after_quantizing_the_remainder(self):
        import numpy as np

        rng = np.random.default_rng(5342)
        for k in (256,2048,2304,8192):
            w = rng.normal(size=(16,k)).astype("f4")
            w[0] = 0
            w[1] = -1/128
            basis = screen.basis_rows(rng.normal(size=(11,k)))
            basis[0,:32] = 1
            basis[2] = basis[1]  # Projection directions need not be independent.
            for mixed in (True,False):
                packed,radii = screen.pack_rows(w,3,basis=basis,mixed=mixed)
                a = screen.stored_estimates(packed,basis,mixed)
                plane,meta = screen.sign_rows(w,a,basis)
                self.assertEqual(plane.nbytes+meta.nbytes,16*(k//8+8))
                d = basis[0].astype(np.float64)
                u = (w-a)*d
                sigma = np.empty_like(u)
                for j in range(k):
                    bit = (plane[:,j//256*32+j%32] >> (j//32%8)) & 1
                    sigma[:,j] = np.where(bit,1,-1)
                np.testing.assert_array_equal(sigma,np.where(u>=0,1,-1))
                beta,upper = meta.T
                np.testing.assert_allclose(beta,np.abs(u).mean(axis=1),rtol=1e-7)
                self.assertTrue(np.all(np.linalg.norm(u-beta[:,None]*sigma,axis=1)<=upper))
                for x in (rng.normal(size=k),np.zeros(k),basis[1]*d,u[3]*d):
                    h = x/d
                    c = []
                    for v in basis[1:].astype("f8"):
                        c.append(h@v)
                        h -= c[-1]*v
                    step = float(np.float32(np.max(np.abs(h))/127))
                    t = np.rint(h/(step or 1))
                    center = a@x + beta.astype(float)*step*(2*((sigma>0)@t)-t.sum())
                    radius = (radii[:,2]*np.linalg.norm(h-step*t)+upper*np.linalg.norm(step*t)
                              + radii[:,3]*np.linalg.norm(c))
                    self.assertTrue(np.all(np.abs(w@x-center)<=radius))
            with self.assertRaises(ValueError):
                screen.sign_rows(w,w[:1],basis)

    def test_residual_sign_checks_bind_the_first_pass_and_all_rows(self):
        good = "llmcpu screen check 1000 8 0 0 0 1"
        sign = "llmcpu sign check 1000 82 8 0"
        info = check_screen.coverage([good,sign],1,True)
        self.assertEqual((info["candidates"],info["kept"]),(82,8))
        for cases in ([good],[good,sign,sign],[good,sign[:-1]+"1"],[good,sign.replace("82","7")],
                      [good,sign.replace(" 8 "," 9 ")],[good,sign.replace("1000","999")]):
            with self.assertRaises(ValueError):
                check_screen.coverage(cases,1,True)
        with self.assertRaises(ValueError):
            check_screen.coverage([good,sign],1)

    def test_sign_file_requires_the_same_estimate_and_weights(self):
        with tempfile.TemporaryDirectory() as td, patch.object(cache,"STORE",Path(td)):
            src = Path(td)/"model.gguf"
            src.write_bytes(b"abcd")
            base = screen.location(src,3,fit=True)/"screen.bin"
            base.parent.mkdir(parents=True)
            with base.open("wb") as f:
                f.write(screen.HEADER.pack(screen.FIT,1024,256,32,8))
                f.truncate(screen.size(1024,256,3,fit=True))
            main = dict(sha256=cache.sha256(base),head_sha256=cache.sha256(src))
            base.with_name("manifest.json").write_text(json.dumps(main))
            path = screen.sign_folder(base)/"screen.bin"
            path.parent.mkdir(parents=True)
            with path.open("wb") as f:
                f.write(screen.sign_header(base))
                f.truncate(screen.HEADER.size+1024*(32+8))
            info = dict(sources=cache.sources(src),file=cache.identity(path),sha256=cache.sha256(path),
                        base_sha256=main["sha256"],head_sha256=main["head_sha256"])
            for key in ("sha256","base_sha256","head_sha256","file","sources",None):
                doc = {**info,key:"wrong"} if key else info
                path.with_name("manifest.json").write_text(json.dumps(doc))
                if key:
                    with self.assertRaises(ValueError):
                        screen.verify_sign(src,base,full=True)
                else:
                    self.assertEqual(screen.verify_sign(src,base,full=True),path)

    def test_screen_dispatch_requires_the_advertised_bounds(self):
        simple = ["llmcpu bounded greedy AVX-VNNI","llmcpu 3-bit screen AVX-VNNI"]
        projected = simple + ["llmcpu vocabulary subspace rank 8"]
        bench.evidence("cpu-subspace",projected)
        fitted = projected + ["llmcpu fitted vocabulary estimates"]
        bench.evidence("cpu-fit",fitted)
        signed = fitted + ["llmcpu residual sign screen AVX-VNNI"]
        bench.evidence("cpu-sign",signed)
        affine = [fitted[0],"llmcpu affine 2-bit screen AVX-VNNI",*fitted[2:]]
        bench.evidence("cpu-affine",affine)
        bench.evidence("cpu-affine-sign",affine+signed[-1:])
        axis = affine+["llmcpu vocabulary rank-one correction AVX2"]
        bench.evidence("cpu-axis",axis)
        bench.evidence("cpu-axis-sign",axis+signed[-1:])
        grid=axis+["llmcpu octet lattice AVX-VNNI"]
        bench.evidence("cpu-lattice",grid)
        bench.evidence("cpu-lattice-sign",grid+signed[-1:])
        with self.assertRaises(ValueError):
            bench.evidence("cpu-axis",grid)
        with self.assertRaises(ValueError):
            bench.evidence("cpu-lattice",axis)
        for mode,lines in (("cpu-axis",affine),("cpu-affine",axis),("cpu-axis-sign",axis)):
            with self.assertRaises(ValueError):
                bench.evidence(mode,lines)
        for mode,lines in (("cpu-affine",fitted),("cpu-fit",affine),("cpu-affine-sign",affine)):
            with self.assertRaises(ValueError):
                bench.evidence(mode,lines)
        for mode,lines in (("cpu-fit",signed),("cpu-sign",fitted),("cpu-sign-mixed",signed)):
            with self.assertRaises(ValueError):
                bench.evidence(mode,lines)
        for mode,lines in (("cpu-fit",projected),("cpu-fit",simple),("cpu-subspace",fitted)):
            with self.assertRaises(ValueError):
                bench.evidence(mode,lines)
        with self.assertRaises(ValueError):
            bench.evidence("cpu-subspace",simple)
        with self.assertRaises(ValueError):
            bench.evidence("cpu-screen3",projected)

    def test_draft_pause_and_lookup_options(self):
        for mode,flag in ((True,"1"),("margin","2"),("odds","3")):
            env={}
            local.pause_options(env,True,mode,True,True)
            self.assertEqual(env,{"LLMCPU_DRAFT_ADAPTIVE":flag})
            with self.assertRaisesRegex(ValueError,"CPU neural"):
                local.pause_options({},False,mode,True,True)
        with self.assertRaisesRegex(ValueError,"draft-block"):
            local.pause_options({},True,"odds",True,False)
        with self.assertRaisesRegex(ValueError,"draft-recent"):
            local.pause_options({},True,"margin",False,True)
        env={}
        local.lookup_options(env,"hybrid",7,511,None)
        self.assertEqual(env,{"LLMCPU_LOOKUP_MIN":"8"})
        for n in (0,16,511):
            local.lookup_options(env,"hybrid",7,511,n)
            self.assertEqual(env,{"LLMCPU_LOOKUP_MIN":str(n)})
        for kind,span,n in (("mtp",511,16),("hybrid",511,-1),("hybrid",511,512),
                            ("hybrid",None,32),("hybrid",31,True)):
            with self.assertRaisesRegex(ValueError,"draft-lookup-min"):
                local.lookup_options({},kind,7,span,n)

    def test_proposal_budget_only_tracks_neural_windows(self):
        for name,draft,code in (("qwen4","mtp","17"),("qwen38","hybrid","27"),("inkling2","dspark","37")):
            env = {"LLMCPU_DRAFT_FAST":"1","LLMCPU_DRAFT_JOINT":"450"}
            model=Path(local.MODELS[name])
            local.proposal_budget(env,model,"cpu",None,draft,7,None,True)
            self.assertEqual(env,{"LLMCPU_DRAFT_BUDGET":code})
            local.proposal_budget(env,model,"cpu",None,draft,3,None,False)
            self.assertNotIn("LLMCPU_DRAFT_BUDGET",env)
        for args in (("cpu",None,"edit",3,None),("cuda",None,"mtp",3,None),("cpu","other","mtp",2,None),
                     ("cpu",None,"hybrid",3,.3),("cpu",None,"mtp",16,None)):
            with self.assertRaisesRegex(ValueError,"draft-budget"):
                local.proposal_budget({},Path(local.MODELS["qwen4"]),*args,True)

    def test_trim_charges_the_generated_prefix_and_remains_qwen_only(self):
        for i,key in enumerate(("qwen4","qwen38"),1):
            m=Path(local.MODELS[key])
            for kind in ("mtp","hybrid"):
                env={"LLMCPU_DRAFT_FAST":"1","LLMCPU_DRAFT_BLOCK":"1"}
                local.proposal_budget(env,m,"cpu",None,kind,7,None,False,trim=True)
                self.assertEqual(env,{"LLMCPU_DRAFT_TRIM":"1","LLMCPU_DRAFT_BUDGET":str(i*10+7)})
                local.proposal_budget(env,m,"cpu",None,kind,3,None,False)
                self.assertFalse(env)
        for model,kind,block in (("qwen4","mtp",True),("qwen4","dspark",False),
                                 ("inkling2","hybrid",False),("inkling2","dspark",False)):
            with self.assertRaisesRegex(ValueError,"draft-trim"):
                local.proposal_budget({},Path(local.MODELS[model]),"cpu",None,kind,7,None,True,block,True)
        lines=["llmcpu Q4_K AVX-VNNI","llmcpu draft cost window"]
        bench.evidence("cpu-trim",lines+["llmcpu MTP prefix 6 0","llmcpu MTP prefix 3 2"])
        for line in ("0 0","3 4","8 1","3 -1","3 2 junk"):
            with self.assertRaises(ValueError):
                bench.evidence("cpu-trim",lines+["llmcpu MTP prefix "+line])
        with self.assertRaises(ValueError):
            bench.evidence("cpu-budget",lines+["llmcpu MTP prefix 3 1"])
        with self.assertRaises(ValueError):
            bench.evidence("cpu-trim",lines)

    def test_long_drafts_keep_the_trained_block_limit(self):
        for i,key in enumerate(("qwen4","qwen38"),1):
            model=Path(local.MODELS[key])
            for kind in ("mtp","hybrid"):
                for n in range(8,16):
                    env={}
                    local.proposal_budget(env,model,"cpu",None,kind,n,None,True)
                    self.assertEqual(env,{"LLMCPU_DRAFT_BUDGET":str(i*100+n)})
                with self.assertRaisesRegex(ValueError,"1-15"):
                    local.draft_options(model,kind,16)
        ink=Path(local.MODELS["inkling2"])
        for kind in ("dspark","hybrid"):
            with self.assertRaisesRegex(ValueError,"draft-budget"):
                local.proposal_budget({},ink,"cpu",None,kind,8,None,True)
            with self.assertRaisesRegex(ValueError,"1-7"):
                local.draft_options(ink,kind,8)
        trace=["llmcpu Q4_K AVX-VNNI","llmcpu draft cost window","llmcpu MTP cost cap 15"]
        bench.evidence("cpu-budget-long",trace)
        with self.assertRaisesRegex(ValueError,"MTP cost cap"):
            bench.evidence("cpu-budget",trace)
        with self.assertRaisesRegex(ValueError,"MTP cost cap"):
            bench.evidence("cpu-budget-long",trace[:2])

    def test_paid_block_selection_only_for_greedy_inkling_drafts(self):
        ink=Path(local.MODELS["inkling2"])
        env={"LLMCPU_DRAFT_FAST":"1"}
        local.proposal_budget(env,ink,"cpu",None,"dspark",7,None,False,True)
        self.assertEqual(env,{"LLMCPU_DRAFT_BLOCK":"1","LLMCPU_DRAFT_BUDGET":"37"})
        local.proposal_budget(env,ink,"cpu",None,None,7,None,False)
        self.assertEqual(env,{})
        with self.assertRaises(ValueError):
            local.proposal_budget(env,Path(local.MODELS["qwen4"]),"cpu",None,"mtp",7,None,True,True)
        with self.assertRaises(ValueError):
            local.proposal_budget(env,ink,"cpu",None,"dspark",7,.5,True,True)
        base=["llmcpu Q4_K AVX-VNNI","llmcpu draft cost window"]
        good=base+["llmcpu block prefix 7 0","llmcpu block prefix 3 3"]
        bench.evidence("cpu-block",good)
        bench.evidence("cpu-block-adaptive",good+["llmcpu adaptive neural draft"])
        for bad in (base,good+["llmcpu block prefix 1 2"],good+["llmcpu block prefix 0 0"],
                    good+["llmcpu adaptive neural draft"]):
            with self.assertRaises(ValueError):
                bench.evidence("cpu-block",bad)
        with self.assertRaises(ValueError):
            bench.evidence("cpu-budget",good)

    def test_window_evidence_and_code_timing_require_real_dispatch(self):
        first = dict(finish="stop",text="Paris.",timings={},wall_s=1.,ttft_s=.25,visible_s=.5,
                     start_to_finish_s=4.,start_to_visible_s=3.5)
        trial = dict(wall_s=1.,ttft_s=.2,visible_s=.3,itl_median_ms=9.,itl_p95_ms=14.,
                     timings=dict(prompt_n=55,prompt_ms=150,predicted_n=96,predicted_per_second=110),
                     output_sha256="a"*64)
        cell = dict(case="code",input_tokens=55,output_tokens=96,input_sha256="b"*64,
                    trials=[trial],median=bench.summary([trial]))
        trace = ["llmcpu Q4_K AVX-VNNI","llmcpu draft cost window",
                 "llmcpu recent target logits AVX2","llmcpu recent MTP AVX2 4096 prefix, 1 per tile"]
        valid = dict(model=local.MODELS["qwen4"],engine="cpu-budget-recent",draft_budget=True,draft="mtp",
                     draft_tokens=7,projection=dict(recent=True,keep=4096),evidence=trace,
                     setup_s=1.,first_chat=first,cells=[cell])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"bench.json"
            def read(**changes):
                path.write_text(json.dumps(dict(valid,**changes)))
                return report_desktop.load_run(path)
            self.assertEqual(read()[1][("code",96)],cell)
            self.assertEqual(report_desktop.label(cell),"55 code → 96")
            trim=dict(engine="cpu-trim-recent",draft_trim=True,evidence=trace+["llmcpu MTP prefix 7 3"])
            read(**trim)
            forecast = dict(trim, engine="cpu-trim-span-long-recent",draft="hybrid",draft_tokens=15,
                            draft_span=511,evidence=trim["evidence"]+["llmcpu MTP cost cap 15","llmcpu sequence drafter"])
            read(**forecast)
            for bad in (dict(draft_tokens=7),dict(draft_span=15),dict(draft="mtp"),
                        dict(draft_trim=False),dict(model=local.MODELS["inkling2"])):
                with self.assertRaises(ValueError):
                    read(**dict(forecast,**bad))
            for bad in (dict(draft_trim=False), dict(draft_block=True), dict(draft_budget=False),
                        dict(draft="dspark",model=local.MODELS["inkling2"]),dict(evidence=trace)):
                with self.assertRaises(ValueError):
                    read(**dict(trim,**bad))
            read(engine="cpu-seven",draft_budget=False,evidence=trace[:1],projection=None)
            read(engine="cpu-budget",evidence=trace[:2],projection=None)
            read(engine="cpu-recent",draft_budget=False,draft_tokens=3,evidence=trace[:1]+trace[2:])
            spark=trace[:-1]+["llmcpu DSpark recent AVX2 4096 2304 201024",
                              "llmcpu DSpark recent AVX2 4096 256 200058"]
            ink=dict(model=local.MODELS["inkling2"],draft="dspark")
            read(**ink,evidence=spark)
            read(**ink,evidence=spark[:1]+spark[2:],engine="cpu-recent",draft_budget=False,draft_tokens=4)
            for name, headtrace, n in (("qwen4", trace, 3), ("qwen38", trace, 3), ("inkling2", spark, 4)):
                wide = dict(engine="cpu-hybrid-span-recent", model=local.MODELS[name], draft="hybrid",
                            draft_tokens=n, draft_span=511, draft_budget=False,
                            evidence=headtrace[:1]+headtrace[2:]+["llmcpu sequence drafter"])
                read(**wide)
                read(**dict(wide, engine="cpu-hybrid-span", projection=None,
                            evidence=[headtrace[0], "llmcpu sequence drafter"]))
                for bad in (dict(draft_span=31), dict(draft_span=None), dict(draft_tokens=511),
                            dict(draft_lookup_min=16), dict(draft_adaptive="odds"),
                            dict(evidence=wide["evidence"]+["llmcpu lookup minimum 16"]),
                            dict(evidence=wide["evidence"][:-1]), dict(draft="mtp"), dict(projection=None)):
                    with self.assertRaises(ValueError):
                        read(**dict(wide, **bad))
            for bad in (spark[:-1],spark[:-2]+spark[-1:],trace,spark+trace[-1:],
                        spark[:-1]+[spark[-1].replace("200058","201024")]):
                with self.assertRaises(ValueError):
                    read(**ink,evidence=bad)
            for i in range(len(trace)):
                with self.assertRaises(ValueError):
                    read(evidence=trace[:i]+trace[i+1:])
            for bad in (dict(draft_tokens=4),dict(projection=dict(recent=True,keep=128)),
                        dict(draft=None),dict(draft_budget=False),dict(engine="cpu-seven")):
                with self.assertRaises(ValueError):
                    read(**bad)

    def test_cutoff_only_for_sparse_expert_graphs(self):
        import check_lossless as checks
        trace = ["llmcpu Q4_K AVX-VNNI","llmcpu expert selection AVX2"]
        for n in ("qwen4","inkling2"):
            self.assertEqual(checks.modes(n,operators=["router"]), ["cpu","cpu-op-router"])
        with self.assertRaisesRegex(ValueError,"sparse model"):
            checks.modes("qwen38",operators=["router"])
        checks.layout_dispatch("cpu-op-router",trace)
        for kind, lines in (("cpu",trace),("cpu-op-router",trace[:1])):
            with self.assertRaisesRegex(ValueError,"selection"):
                checks.layout_dispatch(kind,lines)

    def test_candidate_partition_evidence_and_mode_isolation(self):
        self.assertEqual(bench_layouts.data_modes(dict(vocabulary=["fit","sign","axis-sign"])),
                         ["cpu","cpu-fit","cpu-sign","cpu-axis-sign"])
        for invalid in (["fit"],["fit","fit"],["fit","bad"]):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(dict(vocabulary=invalid))
        methods=bench_layouts.data_modes(dict(vocabulary="fit"))
        self.assertEqual(methods,["cpu","cpu-fit","cpu-fit-balanced"])
        for invalid in (dict(vocabulary="bad"),dict(vocabulary="fit",operators=["rms"])):
            with self.assertRaises(ValueError):
                bench_layouts.data_modes(invalid)
        trace=["llmcpu Q8_0 AVX-VNNI","llmcpu bounded greedy AVX-VNNI","llmcpu 3-bit screen AVX-VNNI",
               "llmcpu vocabulary subspace rank 8","llmcpu fitted vocabulary estimates",
               "llmcpu balanced vocabulary AVX2"]
        sparse=bench_layouts.data_modes(dict(model="qwen4",vocabulary="fit",prefetch=True))
        self.assertEqual(sparse,methods+["cpu-fit-prefetch"])
        with self.assertRaises(ValueError):
            bench_layouts.data_modes(dict(model="inkling2",vocabulary="fit",prefetch=True))
        with self.assertRaises(ValueError):
            bench_layouts.vocabulary_evidence("fit",sparse[-1],trace)
        bench_layouts.vocabulary_evidence("fit",sparse[-1],trace+["llmcpu sparse Q8_0 AVX-VNNI"])
        for engine,logs in zip(methods,[trace[:1],trace[:-1],trace]):
            bench_layouts.vocabulary_evidence("fit",engine,logs)
        for engine,logs in ((methods[1],trace),("cpu",trace),(methods[2],trace[:-1]),
                            (methods[2],trace+["llmcpu screen check 32 2 0 0 0 1"])):
            with self.assertRaises(ValueError):
                bench_layouts.vocabulary_evidence("fit",engine,logs)
        with patch.object(local,"runtime",return_value=Path("server")):
            for mode in (False,True,3,4):
                with self.assertRaisesRegex(ValueError,"screen-balance"):
                    with local.running(Path(local.MODELS["qwen4"]),"cpu",8,4096,screen_vocab=mode,screen_balance=True):
                        self.fail("This file has no projection bounds")

    def test_verification_counts_rejections_and_the_anchor(self):
        pair = "llmcpu paired vocabulary screen AVX-VNNI"
        windows = [pair,"llmcpu rollback window 3"]
        groups = [*windows,"llmcpu screen group 4","llmcpu screen verify 3 1 0 0",
                  "llmcpu screen group 2","llmcpu screen verify 1 1 0 0"]
        cases = [dict(outputs=7,drafted=4,accepted=2)]
        def check(lines=groups, real=None, width=3):
            return check_screen.paired_coverage([dict(evidence=lines,cases=cases),
                                                dict(evidence=windows if real is None else real)],width)
        self.assertEqual(check(),9)
        quad = "llmcpu four-column vocabulary screen AVX-VNNI"
        logs = [dict(evidence=[quad,*groups],cases=cases), dict(evidence=[quad,*windows])]
        self.assertEqual(check_screen.paired_coverage(logs,3,quad=True),9)
        with self.assertRaises(ValueError):
            check_screen.paired_coverage(logs,3)
        logs[1]["evidence"]=windows
        with self.assertRaises(ValueError):
            check_screen.paired_coverage(logs,3,quad=True)
        for kw in (dict(lines=groups[:-1]), dict(lines=groups[1:]), dict(real=[]),
                   dict(width=2),dict(real=groups),dict(lines=groups+["llmcpu screen group 1"])):
            with self.assertRaises(ValueError):
                check(**kw)
        cases[0]["accepted"] = 5
        with self.assertRaises(ValueError):
            check()
        lines = [pair,"llmcpu bounded greedy AVX-VNNI","llmcpu 3-bit screen AVX-VNNI",
                 "llmcpu vocabulary subspace rank 8"]
        bench.evidence("cpu-splice-subspace",lines)
        with self.assertRaisesRegex(ValueError,"paired"):
            bench.evidence("cpu-splice-subspace",lines[1:])

    def test_large_batches_cover_every_rejected_position_and_replay(self):
        pair="llmcpu paired vocabulary screen AVX-VNNI"
        base=[pair,"llmcpu four-column vocabulary screen AVX-VNNI","llmcpu rollback window 31",
              "llmcpu vocabulary cache block 16"]
        events=["llmcpu screen group 512","llmcpu screen verify 511 313 0 1",
                "llmcpu screen group 315","llmcpu screen verify 314 314 1 0"]
        logs=[dict(evidence=base+events,cases=[dict(outputs=360,drafted=511,accepted=313)]),
              dict(evidence=base)]
        self.assertEqual(check_screen.paired_coverage(logs,511,31,True),872)
        for width in (510,512):
            with self.assertRaises(ValueError):
                check_screen.paired_coverage(logs,width,31,True)
        logs[1]["evidence"]=base[:-1]
        with self.assertRaisesRegex(ValueError,"cache block"):
            check_screen.paired_coverage(logs,511,31,True)
        logs[1]["evidence"]=base
        logs[0]["evidence"][-1]="llmcpu screen verify 314 313 1 0"
        with self.assertRaises(ValueError):
            check_screen.paired_coverage(logs,511,31,True)

    def test_rollback_accounts_for_resampled_positions_exactly_once(self):
        mode = ["llmcpu paired vocabulary screen AVX-VNNI","llmcpu rollback window 1"]
        events = ["llmcpu screen group 4","llmcpu screen verify 3 1 0 1",
                  "llmcpu screen group 3","llmcpu screen verify 2 2 1 0"]
        def coverage(log=events, accepted=1, rollback=1):
            return check_screen.paired_coverage(
                [dict(evidence=mode+log,cases=[dict(outputs=6,drafted=3,accepted=accepted)]),
                 dict(evidence=mode)],3,rollback)
        self.assertEqual(coverage(),10)
        for bad in (dict(log=events[:2]),dict(log=events[::-1]),dict(accepted=0),dict(rollback=3),
                    dict(log=events[:3]+["llmcpu screen verify 2 1 1 0"]),
                    dict(log=events[:3]+["llmcpu screen verify 2 2 0 0"])):
            with self.assertRaises(ValueError):
                coverage(**bad)

    def test_neural_target_scan_requires_independent_dispatch(self):
        plain = ["llmcpu Q8_0 AVX-VNNI","llmcpu neural target greedy AVX2"]
        bounded = ["llmcpu bounded greedy AVX-VNNI","llmcpu 3-bit screen AVX-VNNI",
                   "llmcpu vocabulary subspace rank 8","llmcpu paired vocabulary screen AVX-VNNI"]
        bench.evidence("cpu-scan",plain)
        for engine in bench.TARGET_SCANS:
            lines = plain + (bounded if engine in bench.SCREENS else [])
            model = local.MODELS["inkling2" if engine.startswith("cpu-block") else "qwen4"]
            if engine in bench.PACKED:
                lines += ["llmcpu reversible FP32 2/2 matrices", "llmcpu reversible FP32 decode"]
                if engine.startswith("cpu-block"):
                    lines += ["llmcpu mapped Q8_0 palettes 1 matrices", "llmcpu exact Q8_0 palette decode",
                              "llmcpu joint Q8_0 palette decode"]
                else:
                    lines += ["llmcpu mapped dense BF16 1 matrices", "llmcpu BF16 high-byte lookup AVX2"]
            if engine in bench.SPANS:
                lines += ["llmcpu sequence drafter"]
            kernel = "four-column" if engine in bench.QUAD_SCREENS else "paired"
            if engine in bench.QUAD_SCREENS:
                lines = [s.replace("paired",kernel) for s in lines]
            if bench.SCREENS.get(engine) in ("fit","sign"):
                lines += ["llmcpu fitted vocabulary estimates"]
            if bench.SCREENS.get(engine)=="sign":
                lines += ["llmcpu residual sign screen AVX-VNNI"]
            if engine in bench.RECENT_SCREENS:
                lines += ["llmcpu recent target logits AVX2"]
                if engine.startswith("cpu-block"):
                    lines += ["llmcpu DSpark recent AVX2 4096 256 200058",
                              "llmcpu DSpark recent AVX2 4096 2304 201024","llmcpu block prefix 7 4"]
                else:
                    lines += ["llmcpu recent MTP AVX2 4096 prefix, 8 per tile"]
                if engine.startswith("cpu-trim"):
                    lines += ["llmcpu MTP prefix 4 3"]
                if bench.PROPOSALS[engine][1]:
                    lines += ["llmcpu draft cost window"]
                if (bench.PROPOSALS[engine][2] or 0)>7:
                    lines += ["llmcpu MTP cost cap 15"]
                with self.assertRaisesRegex(ValueError,"candidate history"):
                    bench.evidence(engine,lines,model)
                lines += ["llmcpu recent screened target AVX2"]
                if engine.endswith("-odds"):
                    lines+=["llmcpu adaptive neural draft"]
                if "-strict" in engine:
                    with self.assertRaisesRegex(ValueError,"lookup minimum"):
                        bench.evidence(engine,lines,model)
                    lines+=["llmcpu lookup minimum 16"]
                if engine.endswith("-odds"):
                    with self.assertRaisesRegex(ValueError,"draft odds"):
                        bench.evidence(engine,lines,model)
                    lines+=["llmcpu draft odds 0 0","llmcpu draft odds 1 127"]
                    for bad in ("0 1","1 128","2 1","1"):
                        with self.assertRaisesRegex(ValueError,"draft odds"):
                            bench.evidence(engine,lines+["llmcpu draft odds "+bad],model)
                if engine.endswith("-adaptive"):
                    with self.assertRaisesRegex(ValueError,"adaptive draft"):
                        bench.evidence(engine,lines,model)
                    lines += ["llmcpu adaptive neural draft"]
                if engine.endswith("-margin"):
                    lines+=["llmcpu adaptive neural draft","llmcpu target margin AVX2",
                            "llmcpu draft margin 1 5 1","llmcpu draft margin 0 0 0"]
                    for missing in lines[-3:]:
                        with self.assertRaisesRegex(ValueError,"margin"):
                            bench.evidence(engine,[s for s in lines if s!=missing],model)
                    for bad in ("1 64 0","0 3 0","1 0 3","0 0 1","1 2"):
                        with self.assertRaisesRegex(ValueError,"margin"):
                            bench.evidence(engine,lines+["llmcpu draft margin "+bad],model)
                with self.assertRaisesRegex(ValueError,"live shadow"):
                    bench.evidence(engine,lines+["llmcpu masked reference candidates"],model)
            bench.evidence(engine,lines,model)
            if engine in bench.PACKED:
                with self.assertRaisesRegex(ValueError,"weight layout"):
                    bench.evidence(engine,[l for l in lines if "reversible FP32 decode" not in l],model)
            with self.assertRaisesRegex(ValueError,"neural target"):
                bench.evidence(engine,lines[:1]+lines[2:],model)
            if engine in bench.SCREENS:
                with self.assertRaisesRegex(ValueError,kernel):
                    bench.evidence(engine,[l for l in lines if kernel not in l],model)

    def test_screen_verification_rejects_incompatible_requests(self):
        model = Path(local.MODELS["qwen4"])
        with patch.object(local,"runtime",return_value=Path("server")):
            for kind, mode in (("mtp","mixed"),("hybrid",4),("edit","mixed"),("suffix",4),
                               ("dspark","sign-mixed"),("splice","sign-mixed")):
                with self.assertRaisesRegex(ValueError,"uniform three-bit"):
                    with local.running(model,"cpu",8,4096,screen_vocab=mode,draft=kind):
                        self.fail("Unsupported proposal screen")
            with patch.object(local.prepare_screen,"verify",side_effect=RuntimeError("screen lookup")):
                with self.assertRaisesRegex(RuntimeError,"screen lookup"):
                    with local.running(model,"cpu",8,4096,screen_vocab="fit",draft="mtp",draft_recent=True):
                        self.fail("The screen must be checked before starting a server")
            for bad in ({"LLMCPU_STABLE":"0"},{"LLMCPU_SCREEN_BATCH":"0"},
                        {"LLMCPU_SCREEN_BATCH":"513"},{"LLMCPU_SCREEN_BATCH":"bad"}):
                with patch.dict(os.environ,bad), self.assertRaisesRegex(ValueError,"stable verification"):
                    with local.running(model,"cpu",8,4096,screen_vocab="subspace",draft="splice"):
                        self.fail("Unstable proposal screen")

    def test_screen_checks_must_cover_every_active_step(self):
        good = "llmcpu screen check 1000 8 0 0 0 1"
        fallback = "llmcpu screen check 1000 1000 0 0 0 0"
        stats = check_screen.coverage([good, fallback, good], 2)
        self.assertEqual((stats["kept"], stats["comparisons"]), (16, 2000))
        for bad in ([], [fallback], [good, good], [good[:-1]+"0"],
                    ["llmcpu screen check 1000 8 1 0 0 1"],
                    ["llmcpu screen check 1000 8 0 1 0 1"],
                    ["llmcpu screen check 1000 8 0 0 1 1"]):
            with self.assertRaises(ValueError):
                check_screen.coverage(bad, 1)

    def test_screen_requires_matching_output_bytes(self):
        with tempfile.TemporaryDirectory() as td, patch.object(cache, "STORE", Path(td)):
            src = Path(td) / "model.gguf"
            src.write_bytes(b"abc0123def")
            folder = screen.location(src)
            folder.mkdir(parents=True)
            path = folder / "screen.bin"
            with path.open("wb") as f:
                f.write(screen.HEADER.pack(screen.MAGIC, 1024, 256, 32, 8))
                f.truncate(screen.size(1024, 256))
            record = dict(shape=[1024, 256, 8], sources=cache.sources(src), file=cache.identity(path),
                          sha256=cache.sha256(path), head_sha256=hashlib.sha256(b"0123").hexdigest(),
                          region=[0, 3, 4])
            (folder / "manifest.json").write_text(json.dumps(record))
            self.assertEqual(screen.verify(src, full=True), path)
            stamp = path.stat()
            with path.open("rb+") as f:
                f.seek(-1, 2)
                f.write(b"x")
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            with self.assertRaises(ValueError):
                screen.verify(src, full=True)
            path.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                screen.verify(src)
            with self.assertRaises(ValueError):
                screen.hash_region(src, 5, 20)


class Projection(unittest.TestCase):
    def test_projection_never_modifies_the_main_or_external_head(self):
        env = {"LLMCPU_DRAFT_PROJECTION": "untrusted-old-path"}
        qwen = Path(local.MODELS["qwen4"])
        options = ["--spec-draft-model", "draft.gguf"]
        self.assertIsNone(local.projection_options(env, qwen, "cpu", None, None, [], None, None, None))
        self.assertNotIn("LLMCPU_DRAFT_PROJECTION", env)
        for backend, server, mode in (("cuda", None, "mtp"), ("stock", None, "mtp"),
                                      ("cpu", "custom", "mtp"), ("cpu", None, "edit"), ("cpu", None, None)):
            with self.assertRaises(ValueError):
                local.projection_options(env, qwen, backend, server, mode, options, 256, None, None)
        with patch.object(projection, "verify", return_value=Path("ready.bin")) as verify:
            settings = local.projection_options(env, qwen, "cpu", None, "hybrid", options, 256, 501, 64)
            verify.assert_called_once_with(Path("draft.gguf"), 256)
            self.assertEqual(settings, dict(rank=256, candidates=501, keep=64))
            self.assertEqual(env["LLMCPU_DRAFT_PROJECTION"], "ready.bin")
            for rank, n, keep in [(None, 501, 64), (256, -1, 64), (256, 513, 7)]:
                with self.assertRaises(ValueError):
                    local.projection_options(env, qwen, "cpu", None, "mtp", options, rank, n, keep)

    def test_q40_shadow_keeps_the_original_reference(self):
        kernel = "llmcpu Q4_0 AVX-VNNI"
        full = "llmcpu Q4_0 matrix AVX-VNNI"
        subset = "llmcpu Q4_0 shortlist AVX-VNNI"
        record = dict(name="qwen4", rank=-2, q40=True, shadow=True, evidence=[kernel,subset])
        bench_projection.check_q40(record)
        bench_projection.check_q40(dict(record,rank=256))
        bench_projection.check_q40(dict(record,rank=0,shadow=False,evidence=[kernel,full]))
        bench_projection.check_q40(dict(record,q40=False,evidence=[]))
        for changes in (dict(evidence=[kernel,full,subset]), dict(evidence=[kernel]), dict(name="inkling2"),
                        dict(q40=False), dict(rank=0), dict(rank=-1), dict(evidence=[subset])):
            with self.assertRaisesRegex(ValueError,"Q4_0"):
                bench_projection.check_q40(dict(record,**changes))

    def test_recent_projection_is_isolated_from_target_and_external_servers(self):
        q = Path(local.MODELS["qwen4"])
        ink = Path(local.MODELS["inkling2"])
        env = {"LLMCPU_MTP_VOCAB":"32768","LLMCPU_DRAFT_PROJECTION":"old"}
        settings = local.projection_options(env,q,"cpu",None,"mtp",[],None,None,None,True)
        self.assertEqual(settings,dict(recent=True,keep=4096))
        self.assertEqual(env,{"LLMCPU_DRAFT_RECENT":"4096"})
        for head in ("dspark","hybrid"):
            self.assertEqual(local.projection_options(env,ink,"cpu",None,head,[],None,None,None,True),settings)
            self.assertEqual(env,{"LLMCPU_DSPARK_RECENT":"1","LLMCPU_DRAFT_RECENT":"4096"})
        with self.assertRaises(ValueError):
            local.projection_options(env,ink,"cpu",None,"dspark",[],256,None,None)
        with self.assertRaises(ValueError):
            local.projection_options(env,ink,"cuda",None,"dspark",[],None,None,None,True)
        local.projection_options(env,q,"cpu",None,None,[],None,None,None)
        self.assertEqual(env,{})
        for model,server,draft,rank,n,keep in ((ink,None,"mtp",None,None,None),(q,None,None,None,None,None),
                (q,"other","mtp",None,None,None),(q,None,"hybrid",256,None,64),
                (q,None,"mtp",None,1,None),(q,None,"mtp",None,None,511)):
            with self.assertRaises(ValueError):
                local.projection_options(env,model,"cpu",server,draft,[],rank,n,keep,True)
        lines = ["llmcpu recent MTP AVX2 4096 prefix, 1 per tile","llmcpu recent target logits AVX2"]
        bench_projection.check_recent(dict(projection=settings,evidence=lines))
        for missing in (lines[:1],lines[1:],[]):
            with self.assertRaises(ValueError):
                bench_projection.check_recent(dict(projection=settings,evidence=missing))

    def test_projection_manifest_rejects_swapped_weights_and_truncation(self):
        with tempfile.TemporaryDirectory() as td, patch.object(cache, "STORE", Path(td)):
            source = Path(td) / "draft.gguf"
            source.write_bytes(b"source")
            folder = projection.location(source, 64)
            folder.mkdir(parents=True)
            path = folder / "projection.bin"
            shape = [1024, 128, 64, 2]
            with path.open("wb") as f:
                f.write(projection.HEADER.pack(projection.MAGIC, *shape))
                f.truncate(projection.size(*shape[:3]))
            meta = dict(shape=shape, sources=cache.sources(source), file=cache.identity(path),
                        sha256=cache.sha256(path), source_sha256=cache.sha256(source))
            (folder / "manifest.json").write_text(json.dumps(meta))
            self.assertEqual(projection.verify(source, 64, full=True), path)
            path.write_bytes(b"short")
            with self.assertRaises(ValueError):
                projection.verify(source, 64)
            source.write_bytes(b"changed source")
            with self.assertRaises(ValueError):
                projection.verify(source, 64)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "projection preparation requires NumPy")
    def test_projection_removes_only_a_common_shift_at_full_rank(self):
        import numpy as np
        rng = np.random.default_rng(41)
        w = rng.normal(size=(40, 32)).astype(np.float32)
        x = rng.normal(size=(32,)).astype(np.float32)
        exact = w @ x
        basis, energy = projection.principal_basis(w, 32)
        self.assertAlmostEqual(energy[-1], 1.0)
        y = w @ basis.T
        np.testing.assert_allclose(y @ (basis @ x), exact-exact.mean(), rtol=1e-4, atol=1e-5)
        packed = projection.pack_rows(y)
        accum = np.frombuffer(packed[:, -64:-32].tobytes(), dtype="<i4")
        values = packed[:, :-64].copy().view(np.int8).reshape(40, 32).astype(np.int32)
        np.testing.assert_array_equal(accum, -128*values.sum(axis=1))
        self.assertEqual(packed.nbytes, 40*(32+8))
        bad = y.copy()
        bad[1, 2] = float("nan")
        with self.assertRaises(ValueError):
            projection.pack_rows(bad)

    def test_compare_answer_templates_and_keep_cost_of_no_answer(self):
        rows = [dict(case=k, text=a, expected=a, finish="stop", passed=True, timings=dict(prompt_n=11,predicted_n=2),
                     ttft_s=0.1,visible_s=0.3,wall_s=0.4,elapsed_s=i+1.)
                for i,(k,_,a) in enumerate(examples(True))]
        run = dict(engine="cpu",model=local.MODELS["inkling2"],ctx=4096,steps=512,
                   extended=True,structured=False,answer_only=True,setup_s=0.5,
                   trials=rows,evidence=["llmcpu Q4_K AVX-VNNI"])
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            visible=folder/"inkling2-cpu-extended-answer-only.json"
            normal=folder/"inkling2-cpu-extended.json"
            visible.write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                report_quality.validate(run,"inkling2","cpu")
            run["answer_only"]=False
            rows[0].update(text="",passed=False,visible_s=None,finish="no_answer",
                           stream_finish="length",timings=dict(prompt_n=10,predicted_n=512))
            normal.write_text(json.dumps(run))
            report=report_quality.answer_report(folder,["cpu"])
            self.assertIn("| cpu | normal | 18 | 18 | 18 | 100.0 | 300.0 |",report)
            self.assertIn("| cpu | answer-only | 19 | 19 | 19 |",report)
            self.assertIn("| 18 | 1.00× |",report)
            self.assertIn("| fail | — | 0.400 | pass |",report)
            rows[0]["timings"]["predicted_n"]=18
            with self.assertRaises(ValueError):
                report_quality.validate(run,"inkling2","cpu")
            rows[0]["timings"]["predicted_n"]=run["steps"]
            run["ctx"]=8192
            normal.write_text(json.dumps(run))
            with self.assertRaises(ValueError):
                report_quality.answer_report(folder,["cpu"])

    def test_extended_checks_regrade_failed_answers_and_detect_reuse(self):
        rows = [dict(case=k, text=a, expected=a, finish="stop", passed=True, timings=dict(prompt_n=15, predicted_n=4),
                     ttft_s=0.12, visible_s=0.25, wall_s=0.5, elapsed_s=i+1.)
                for i, (k, _, a) in enumerate(examples(True))]
        run = dict(engine="cpu", model=local.MODELS["qwen4"], extended=True, structured=False, answer_only=False,
                   setup_s=0.3, trials=rows, evidence=["llmcpu Q4_K AVX-VNNI"])
        self.assertEqual(len(report_quality.validate(run, "qwen4", "cpu")), 19)
        rows[1]["text"] = "wrong"
        with self.assertRaises(ValueError):
            report_quality.validate(run, "qwen4", "cpu")
        rows[1]["passed"] = False
        rows[1]["timings"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            report_quality.validate(run, "qwen4", "cpu")


class Documents(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = self.folder / "example.gguf"
        self.model.write_bytes(b"weights")
        self.client = SimpleNamespace(binary=Path(__file__), settings={"ctx": 4096},
                                      prefix_dir=self.folder, json=self.route)
        self.saved = []

    def route(self, route, data):
        if route == "/apply-template":
            return dict(prompt="<user>" + data["messages"][0]["content"] + "</user>")
        if route == "/tokenize":
            return dict(tokens=list(data["content"].encode()))
        if route == "/completion":
            self.assertEqual(data["n_predict"], 0)
            self.assertFalse(data["cache_prompt"])
            self.current = bytes(data["prompt"])
            return dict(truncated=False, tokens_evaluated=len(self.current))
        path = self.folder / data["filename"]
        if route == "/slots/0?action=save":
            self.saved.append(self.current)
            path.write_bytes(self.current)
            return dict(n_saved=len(self.current), n_written=len(self.current))
        self.assertEqual(route, "/slots/0?action=restore")
        n = len(path.read_bytes())
        return dict(n_restored=n, n_read=n)

    def prepare(self, text="source text"):
        return local.prepare_document(self.client, self.model, text, display=False)

    def test_document_drafts_require_bundled_qwen4_extrapolation(self):
        for name, filename in local.MODELS.items():
            for backend in ("cpu", "cuda", "stock"):
                model = Path(filename)
                self.assertTrue(local.document_draft_supported(model, backend, None))
                for draft in (*local.LOOKUP_DRAFTS, *local.HEAD_DRAFTS):
                    with self.subTest(model=name, backend=backend, draft=draft):
                        self.assertEqual(local.document_draft_supported(model, backend, draft),
                                         name == "qwen4" and backend in ("cpu", "cuda") and draft == "extrapolate")

    def test_document_restores_only_matching_draft_settings(self):
        model = self.folder / local.MODELS["qwen4"]
        for shard in cache.shards(model):
            shard.touch()

        def restored(count, replay=31, backend="cpu"):
            with patch.dict(os.environ, {"LLMCPU_EDIT_REPLAY": str(replay)}), \
                    local.running(model, backend, 8, 4096, prefix_dir=self.folder,
                                  draft="extrapolate" if count else None, draft_tokens=count or 2) as client:
                client.json = self.route
                return local.prepare_document(client, model, "source text", display=False)["restored"]

        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(cache, "options", return_value=("mapped", [])), \
                patch.object(local.socket, "socket") as sock, \
                patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            self.assertFalse(restored(None))
            self.assertNotIn("--ctx-checkpoints", process.call_args.args[0])
            self.assertFalse(restored(511))
            command = process.call_args.args[0]
            self.assertIn("--cache-prompt", command)
            self.assertEqual(command[command.index("--ctx-checkpoints")+1], "0")
            self.assertEqual(command[command.index("--spec-ngram-simple-size-m")+1], "511")
            self.assertTrue(restored(511))
            self.assertFalse(restored(255))
            self.assertFalse(restored(255, replay=63))
            self.assertTrue(restored(255, replay=63))
            self.assertTrue(restored(None))
            with patch.object(local, "cuda_verifier", return_value=Path(__file__)):
                self.assertFalse(restored(511, backend="cuda"))
                command = process.call_args.args[0]
                self.assertEqual(command[command.index("--device")+1], "CUDA0")
                self.assertEqual(command[command.index("-ngl")+1], "all")
                self.assertTrue(restored(511, backend="cuda"))
                self.assertTrue(restored(511))

    def test_prefix_only_and_invalidation(self):
        self.assertFalse(self.prepare()["restored"])
        self.assertIn(b"source text", self.saved[0])
        self.assertNotIn(b"Antelope", self.saved[0])
        self.assertNotIn(b"Zebra", self.saved[0])
        self.assertTrue(self.prepare()["restored"])
        self.assertFalse(self.prepare("another document")["restored"])
        self.client.settings["ctx"] = 8192
        self.assertFalse(self.prepare()["restored"])
        self.client.settings["block_sum"] = "7"
        self.assertFalse(self.prepare()["restored"])
        self.assertTrue(self.prepare()["restored"])
        self.client.settings["block_sum"] = "0"
        self.assertFalse(self.prepare()["restored"])
        self.model.write_bytes(b"other weights")
        self.assertFalse(self.prepare()["restored"])

    def test_invalid_checkpoint_rejected_before_restore(self):
        self.prepare()
        path = next(self.folder.glob("*.bin"))
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, "verification failed"):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "checkpoint name"):
            prefix_cache.state_path(self.folder, {"sha256": "../example"})

    def test_document_included_only_in_first_turn(self):
        first = local.user_turn([], "question", "reference")
        second = local.user_turn(first, "followup", "reference")
        self.assertIn("reference", first[0]["content"])
        self.assertEqual(second[-1]["content"], "followup")

    def test_schema_has_no_external_references(self):
        path = self.folder / "schema.json"
        path.write_text(json.dumps({"type": "array", "items": {"$ref": "https://example.org/schema"}}))
        with self.assertRaises(ValueError):
            local.read_schema(path)
        path.write_text(json.dumps({"type": "array", "items": {"type": "integer"}}))
        schema = local.read_schema(path)
        request = local.chat_template(self.client, [], False, schema)
        self.assertEqual(request["response_format"]["schema"], schema)


class PairedRangeTests(unittest.TestCase):
    def fixture(self):
        m = bench_ranges
        cases = ["bins", "sensors"]
        rows = []
        for trial, case, pair in m.order(2, cases):
            prompt, expected = m.workload(case)
            for engine in pair:
                row = dict(trial=trial, case=case, engine=engine, passed=True, text=expected, finish="stop",
                           prompt_sha256=m.digest(prompt), wall_s=1 if engine=="cpu" else 2,
                           ttft_s=.2, visible_s=.2, chunk_gap_max_ms=50., output_chunks=3,
                           timings=dict(cache_n=0, prompt_n=123, predicted_n=877, predicted_per_second=900.))
                if engine=="cpu":
                    row.update(output_sha256="b"*64, verified_batches=[32,512])
                    row["timings"].update(draft_n=542,draft_n_accepted=500)
                rows.append(row)
        return dict(rounds=2, cases=cases, requests=rows, steps=1536, settings=m.check_lossless.kernel_env(m.PLAN),
                    model=local.MODELS["qwen4"], window=511, cuda_mtp=False,
                    evidence=dict(cpu=["llmcpu Q4_K AVX-VNNI","llmcpu sequence drafter"],
                                  cuda=["offloaded 41/41 layers to GPU"]))

    def test_held_out_cases_and_balanced_order(self):
        for case in bench_ranges.CASES:
            prompt, answer = bench_ranges.workload(case)
            self.assertNotIn(answer, prompt)
            self.assertTrue(bench_ranges.answer_matches(dict(text=answer,finish="stop"), answer))
            self.assertFalse(bench_ranges.answer_matches(dict(text=answer,finish="length"), answer))
        pairs = list(bench_ranges.order(4, bench_ranges.CASES))
        for case in bench_ranges.CASES:
            leading = [ab[0] for _, key, ab in pairs if case==key]
            self.assertEqual(leading.count("cpu"), 2)
            self.assertEqual(leading[0], leading[2])
            self.assertNotEqual(leading[0], leading[1])

    def test_multiline_records_require_a_native_trace_and_complete_lines(self):
        data = self.fixture()
        m = bench_ranges
        for key in m.RECORDS:
            prompt, answer = m.workload(key)
            self.assertFalse(m.answer_matches(dict(text=answer.rsplit("\n",1)[0], finish="stop"), answer))
        data["cases"][0]="functions"
        prompt, answer=m.workload("functions")
        for row in data["requests"]:
            if row["case"]=="bins":
                row.update(case="functions", text=answer, prompt_sha256=m.digest(prompt))
        with patch.object(m.check_lossless, "layout_dispatch"):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "Missing multiline forecast"):
                    m.validate(data)
                data["evidence"]["cpu"].append("llmcpu record span 2 3")
            self.assertIn("multiline set", m.render(data))

    def test_matched_cuda_requires_dispatch_and_both_token_traces(self):
        data = self.fixture()
        data["cuda_sequence"] = True
        gpu = [t for t in data["requests"] if t["engine"]=="cuda"]
        with patch.object(bench_ranges.check_lossless, "layout_dispatch"):
            with self.assertRaisesRegex(ValueError,"Mismatched CUDA"):
                bench_ranges.validate(data)
            data["evidence"]["cuda"].append("llmcpu sequence drafter")
            with self.assertRaisesRegex(ValueError,"Missing verification"):
                bench_ranges.validate(data)
            for t in gpu:
                t.update(output_sha256="b"*64,verified_batches=[128,256])
                t["timings"].update(draft_n=382,draft_n_accepted=382)
            text = bench_ranges.render(data)
            self.assertIn("Identical token IDs", text)
            self.assertIn("2.000× | 2/2 |", text)
            gpu[0]["output_sha256"]="a"*64
            self.assertIn("2.000× | 1/2 |", bench_ranges.render(data))
            for change in (dict(cuda_sequence=False),dict(cuda_mtp=True),dict(window=127)):
                with self.assertRaises(ValueError):
                    bench_ranges.validate(dict(data,**change))
            gpu[0]["output_sha256"] = None
            with self.assertRaisesRegex(ValueError,"cuda delivery"):
                bench_ranges.validate(data)

    def test_failed_answers_count_for_latency_only(self):
        data = self.fixture()
        with patch.object(bench_ranges.check_lossless, "layout_dispatch"):
            self.assertIn("2/2 | 2.000×", bench_ranges.render(data))
            data["requests"][0].update(passed=False,text="missing",wall_s=8)
            text = bench_ranges.render(data)
            self.assertIn("| bins | 1/2 | 2/2 | 1/2 | 1/1 | 2.000× |", text)
            self.assertIn("| 4.500 |", text)

    def test_reject_bad_pairing_and_evidence(self):
        with patch.object(bench_ranges.check_lossless, "layout_dispatch"):
            for bad in (dict(passed=False),dict(prompt_sha256="a"*64),dict(trial=3),dict(verified_batches=[513]),
                        dict(output_sha256=None),dict(chunk_gap_max_ms=1000),dict(wall_s=.1)):
                data=self.fixture()
                data["requests"][0].update(bad)
                with self.assertRaises(ValueError):
                    bench_ranges.render(data)
            for bad in (dict(cache_n=20),dict(prompt_n=13),dict(draft_n_accepted=600)):
                data=self.fixture()
                data["requests"][0]["timings"].update(bad)
                with self.assertRaises(ValueError):
                    bench_ranges.render(data)
            data=self.fixture()
            data["cuda_mtp"]=True
            with self.assertRaisesRegex(ValueError,"CUDA MTP"):
                bench_ranges.render(data)


if __name__ == "__main__":
    unittest.main()
