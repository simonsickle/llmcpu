    def test_live_cli(self):
        name = "granite-moe"
        with patch.object(bp, "run", return_value=[]) as run:
            for platform, flags in (("win32", []), ("linux", ["tasks.jsonl"]),
                                    ("linux", ["--slots", "1"]), ("linux", ["--reuse-prefix"]),
                                    ("linux", ["--recompute-prefix"]), ("linux", ["--prefix-window", "4"])):
                with self.subTest(platform=platform, flags=flags), patch.object(sys, "platform", platform), \
                        patch.object(sys, "argv", ["batch_prompts.py", name, "--live", *flags]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)
            run.assert_not_called()
            with patch.object(sys, "platform", "linux"), \
                    patch.object(sys, "argv", ["batch_prompts.py", name, "--live"]):
                bp.main()
            args, source = run.call_args.args
            self.assertTrue(args.live)
            self.assertEqual((source, args.input, args.slots), (sys.stdin, "-", 4))


@unittest.skipUnless(sys.platform == "linux", "Linux pipe input")
class LivePipe(unittest.TestCase):
    @contextmanager
    def session(self, slots=4, worker=None):
        args = bp.argparse.Namespace(model="granite-moe", input="-", threads=3, slots=slots, steps=4,
                                     ctx=256, mask=None, weights="repack", raw=True, live=True)
        rows = Queue()
        r, w = os.pipe()
        with os.fdopen(r, "rb", buffering=0) as source, \
                patch.object(bp.local, "resolve_model", return_value=Path("model.gguf")), \
                patch.object(bp.local, "cpu_options", return_value=(3, None)), \
                patch.object(bp.local, "running"), patch.object(bp, "verify_pool"), \
                patch.object(bp, "complete", worker or (lambda client, item, *a: item)), \
                ThreadPoolExecutor(max_workers=1) as driver:
            def consume():
                for row in bp.run(args, source):
                    rows.put(row)

            done = driver.submit(consume)
            # On failure, close input before joining the test driver.
            with os.fdopen(w, "wb", buffering=0) as output:
                yield output, rows, done
            done.result(timeout=5)

    def test_open_bursts_partial_bytes_and_eof(self):
        for slots in (2, 4, 8):
            with self.subTest(slots=slots), self.session(slots) as (pipe, rows, done):
                city = "東京".encode("utf-8")
                pipe.write(b'\n{"prompt":"a"}\n \r\n{"prompt":"' + city[:1])
                self.assertEqual(rows.get(timeout=5), bp.Request(2, 2, "a", 4))
                pipe.write(city[1:] + b'","steps":1}\r\n')
                self.assertEqual(rows.get(timeout=5), bp.Request(4, 4, "東京", 1))
                for size in (1, 3, 2, 4, 8):
                    pipe.write(b'{"prompt":"b"}\n' * size)
                    self.assertEqual([rows.get(timeout=5).prompt for _ in range(size)], ["b"] * size)
                self.assertFalse(done.done())
                pipe.write(b'{"id":"last","prompt":"z"}')
            self.assertEqual(rows.get(timeout=5), bp.Request(23, "last", "z", 4))
            self.assertTrue(rows.empty())

    def test_refill_and_bounded_order(self):
        release, fourth = Event(), Event()

        def work(client, item, slot, ctx, raw):
            if item.line == 1:
                self.assertEqual(slot, 0)
                self.assertTrue(release.wait(5))
            elif item.line <= 4:
                self.assertEqual(slot, 1)
                if item.line == 4:
                    fourth.set()
            else:
                self.assertTrue(release.is_set())
            return item.line

        with self.session(2, work) as (pipe, rows, done):
            pipe.write(b'{"prompt":"Q"}\n' * 12)
            try:
                self.assertTrue(fourth.wait(5))
                self.assertTrue(rows.empty())
            finally:
                release.set()
            self.assertEqual([rows.get(timeout=5) for _ in range(12)], list(range(1, 13)))
            self.assertFalse(done.done())

    def test_error_with_open_input(self):
        def fail(client, item, slot, ctx, raw):
            raise RuntimeError("completion failed")

        with self.assertRaisesRegex(RuntimeError, "completion failed"), \
                self.session(worker=fail) as (pipe, rows, done):
            pipe.write(b'{"prompt":"A"}\n{"prompt":')
            done.result(timeout=5)

        with self.assertRaisesRegex(ValueError, "Line 4"), self.session() as (pipe, rows, done):
            pipe.write(b' \n{"prompt":"Q"}\n')
            self.assertEqual(rows.get(timeout=5).line, 2)
            pipe.write(b'\n{\n')
            done.result(timeout=5)

    def test_empty_and_invalid_inputs(self):
        with self.session() as (pipe, rows, done):
            pipe.write(b'\n \n')
        self.assertTrue(rows.empty())
        with self.assertRaises(UnicodeDecodeError), self.session() as (pipe, rows, done):
            pipe.write(b'{"prompt":"\xff"}\n')
            done.result(timeout=5)
        args = bp.argparse.Namespace(model="granite-moe", input="-", slots=4, threads=3, weights="repack",
                                     steps=4, ctx=256, live=True)
        with open(__file__, "rb") as f, self.assertRaisesRegex(ValueError, "pipe"):
            list(bp.run(args, f))
