    def test_dense_partial_credit(self):
        # These include a short common tail, unequal total lengths, and a
        # differing ID within the next group. Both directions must agree.
        for a, b, common, expected in (
                (63, 63, 62, 0), (95, 96, 95, 0), (96, 96, 31, 0), (96, 96, 32, 32),
                (256, 256, 256, 192), (256, 257, 256, 0), (257, 257, 257, 256),
                (352, 512, 320, 288), (513, 512, 511, 256), (741, 742, 671, 640),
                (741, 742, 672, 672), (741, 742, 730, 672), (768, 768, 768, 704),
                (770, 769, 730, 512), (2048, 2048, 2048, 1984)):
            left = [1]*a
            right = [1]*common + [2]*(b-common)
            with self.subTest(a=a, b=b, common=common):
                self.assertEqual(bp.dense_partial_reusable(left, right), expected)
                self.assertEqual(bp.dense_partial_reusable(right, left), expected)

    def test_dense_partial_queue(self):
        client = Mock()
        items = [bp.Request(i, i, "question", 4) for i in (1, 2)]
        prompts = [[1]*741, [1]*730+[2]*12]
        for cached in (512, 640, 672, 688, 704):
            client.json.side_effect = [answer(741, 0), answer(742, cached)]
            with patch.object(bp, "prompt_ids", side_effect=prompts):
                rows = bp.prefix_queue(client, items, 2048, True, True, partial_prefix=True, dense_partial=True)
                self.assertEqual(next(rows)["id"], 1)
                if cached == 672:
                    self.assertEqual(next(rows)["id"], 2)
                else:
                    with self.assertRaisesRegex(RuntimeError, "line 2"):
                        next(rows)

    def test_dense_partial_marker(self):
        client = Mock()
        for alias in local.PREFIX_DENSE_WORKERS:
            model = Path(local.MODEL_FILES[alias])
            for tile in (None, 16, 32, 32.0, "32"):
                props, slots = pool(model)
                slots[0]["llmcpu_prefix_dense"] = alias
                if tile is not None:
                    slots[0]["llmcpu_prefix_partial"] = tile
                client.json.side_effect = [props, slots]
                if type(tile) is int and tile == 32:
                    bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)
                else:
                    with self.assertRaises(RuntimeError):
                        bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)
            props, slots = pool(model)
            slots[0]["llmcpu_prefix_partial"] = 32
            client.json.side_effect = [props, slots]
            with self.assertRaisesRegex(RuntimeError, "dense prefix"):
                bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)

    def test_dense_partial_command(self):
        for alias in local.PREFIX_DENSE_WORKERS:
            argv = ["batch_prompts.py", alias, "--reuse-prefix", "--partial-prefix"]
            with patch.object(sys, "argv", argv), patch.object(sys, "stdin", io.StringIO('{"prompt":"Hello"}\n')), \
                    patch.object(local, "resolve_model", return_value=Path(local.MODEL_FILES[alias])), \
                    patch.object(local, "running") as launch, patch.object(bp, "verify_pool") as verify, \
                    patch.object(bp, "prefix_queue", return_value=[]) as queue:
                bp.main()
                self.assertEqual(launch.call_args.args[2:], (3, 2048))
                options = launch.call_args.kwargs
                self.assertEqual((options["independent_slots"], options["weights"]), (1, "mapped"))
                self.assertEqual(options["independent_prefix"], alias)
                self.assertIs(options["independent_partial"], True)
                self.assertIs(options["tuned_ops"], False)
                self.assertIs(verify.call_args.kwargs["partial_prefix"], True)
                self.assertEqual(queue.call_args.args[4:6], (True, 1))
                self.assertEqual(queue.call_args.kwargs, {"partial_prefix": True, "dense_partial": True})
            for extra in (["--threads", "4"], ["--slots", "2"], ["--ctx", "4096"],
                          ["--weights", "repack"], ["--prefix-window", "8"], ["--tuned-ops"]):
                with self.subTest(alias=alias, extra=extra), patch.object(sys, "argv", argv+extra), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)

    def test_dense_partial_launch(self):
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, {"LLMCPU_PREFIX_PARTIAL":"other", "LLMCPU_KV512":"1",
                                        "LLMCPU_FA512":"1", "LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}, clear=True):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for alias in local.PREFIX_DENSE_WORKERS:
                model = Mock()
                model.name = local.MODEL_FILES[alias]
                model.stat.return_value.st_size = local.fetch_desktop.SINGLE_FILE_BYTES[alias]
                options = dict(model=model, backend="cpu", threads=3, ctx=2048, weights="mapped", one_shot=True,
                               independent_slots=1, independent_prefix=alias, independent_partial=True)
                with local.running(**options):
                    pass
                env = process.call_args.kwargs["env"]
                self.assertEqual((env["LLMCPU_PREFIX_DENSE"], env["LLMCPU_PREFIX_PARTIAL"]), (alias, alias))
                self.assertEqual((env["LLMCPU_MATRIX_ROWS"], env["LLMCPU_BATCH_MIN"]), ("0", "2"))
                self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                self.assertNotIn("LLMCPU_FA512", env)
                self.assertNotIn("LLMCPU_KV512", env)
                process.reset_mock()
                for bad in (dict(tuned_ops=True), dict(threads=2), dict(batch_min=3), dict(matrix_rows=16)):
                    with self.assertRaises(ValueError), local.running(**(options | bad)):
                        pass
                with patch.dict(os.environ, {"LLMCPU_VNNI":"1"}), self.assertRaises(ValueError), local.running(**options):
                    pass
                model.stat.return_value.st_size -= 1
                with self.assertRaises(ValueError), local.running(**options):
                    pass
                process.assert_not_called()
