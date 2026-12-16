"""Generate the optional GPT-OSS extension over the original mapped ring."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def change(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Missing unique anchor " + before)
    return text.replace(before, after)


def header(text):
    line = "bool prefix_oss_rewind(const llama_context * ctx, int cut, int total);"
    return change(text, line, line + "\nbool prefix_oss_extended(const llama_context * ctx, int cut, int total, int prior);")


def context(text):
    i = text.index("// A rewind of at most half a ring")
    j = text.index("    const auto * caches=", i)
    text = text[:i] + """// Check both stores in physical order. A valid rewind must leave at
// least 'keep' consecutive positions at the end of the retained ring.
static bool oss_rewind_layout(const llama_context * ctx, int cut, int total, int keep) {
    if (!ctx || cut<256 || cut%256 || total<=cut || total>2048 || total-cut>512-keep) return false;
""" + text[j:]
    text = change(text, "first>(size==512 ? cut-256 : 0)", "first>(size==512 ? cut-keep : 0)")
    end = "} // namespace llmcpu_slots"
    return change(text, end, """
// Half a ring from either 256 boundary cannot straddle physical cell
// zero. The surviving half prevents find_slot from resetting a nonzero head.
bool prefix_oss_rewind(const llama_context * ctx, int cut, int total) {
    return oss_rewind_layout(ctx,cut,total,256);
}

bool prefix_oss_extended(const llama_context * ctx, int cut, int total, int prior) {
    if (prior<=cut || prior>total || cut<256 || prior-cut>256) return false;
    // At a multiple of 512, seq_rm frees column zero and the next write
    // must start there. Only the 128-position attention window is needed.
    // Keeping the old prompt's final chunk outside the prefix ensures its
    // own reuse could not have started beyond this cut on an earlier turn.
    return oss_rewind_layout(ctx,cut,total,cut%512==0 ? 128 : 256);
}
""" + end)


def server(text):
    anchor = "    bool llmcpu_oss_reads = false;"
    text = change(text, anchor, anchor+"\n    bool llmcpu_extend_rewind = false;")
    anchor = "                    slot.llmcpu_oss_reads = slot.llmcpu_oss && layer_reads;"
    text = change(text, anchor, anchor+"""
                    slot.llmcpu_extend_rewind = slot.llmcpu_oss &&
                        llmcpu_slots::option("LLMCPU_PREFIX_REWIND","384");""")
    anchor = '        if (llmcpu_oss_reads) res["llmcpu_prefix_reads"] = "layer";'
    text = change(text, anchor, anchor + '\n        if (llmcpu_extend_rewind) res["llmcpu_prefix_rewind"] = "even-384";')
    return change(text, """                                    if (slot.llmcpu_oss && n_past > 0 &&
                                        !llmcpu_slots::prefix_oss_rewind(ctx_tgt, n_past, slot.prompt.n_tokens()))
                                        n_past = 0;""", """                                    if (slot.llmcpu_oss && n_past > 0) {
                                        const int total = slot.prompt.n_tokens();
                                        const bool safe = slot.llmcpu_extend_rewind
                                            ? llmcpu_slots::prefix_oss_extended(ctx_tgt, n_past, total, prior)
                                            : llmcpu_slots::prefix_oss_rewind(ctx_tgt, n_past, total);
                                        if (!safe) n_past = 0;
                                    }""")


def launcher(text):
    text = change(text, "            slot_gaps=False):", "            slot_gaps=False, extend_rewind=False):")
    anchor = "    if independent_alias is not None:\n        if (independent_alias not in DENSE_SLOT_WORKERS"
    text = change(text, anchor, '''    if type(extend_rewind) is not bool or extend_rewind and (
            independent_prefix != PREFIX_OSS or type(independent_slots) is not int or independent_slots != 1):
        raise ValueError("Extended rewind needs a single GPT-OSS prefix slot.")
''' + anchor)
    anchor = '                env["LLMCPU_PREFIX_OSS"] = independent_prefix'
    return change(text, anchor, anchor + '''
                if extend_rewind:
                    env["LLMCPU_PREFIX_REWIND"] = "384"''')


def client(text):
    text = change(text, "*, prefix=False, partial_prefix=False, oss_reads=False, slot_gaps=False):",
                  "*, prefix=False, partial_prefix=False,\n                oss_reads=False, slot_gaps=False, extend_rewind=False):")
    anchor = '    policy = "pool8" if slots == 8 else "exact"\n'
    text = change(text, anchor, '''    if extend_rewind:
        if (extend_rewind is not True or not prefix or slots != 1 or ctx != local.PREFIX_CTX or
                model.name != local.MODEL_FILES[local.PREFIX_OSS] or
                rows[0].get("llmcpu_prefix_rewind") != "even-384"):
            raise RuntimeError("Missing GPT-OSS rewind support. Rebuild the bundled server or omit --extend-rewind.")
    elif any("llmcpu_prefix_rewind" in s for s in rows):
        raise RuntimeError("Unexpected GPT-OSS rewind mode.")
''' + anchor)
    text = change(text, "                 read_graphs=None):", "                 read_graphs=None, extend_rewind=False):")
    text = change(text, '''    if ring_total is not None and not 1 <= ring_total - expected <= local.PREFIX_BLOCK:
        expected = 0''', '''    if ring_total is not None and expected:
        # Only a cut at ring column zero can discard more than half the
        # ring. An earlier reuse could not have passed this cut if the old
        # prompt has at most one remaining microbatch.
        limit = 384 if extend_rewind and expected % 512 == 0 else local.PREFIX_BLOCK
        if not (0 < len(previous) - expected <= local.PREFIX_BLOCK and
                len(previous) <= ring_total <= expected + limit):
            expected = 0''')
    text = change(text, '''def oss_prefix_queue(client, items, ctx, raw, reuse, *, answer_only=False, read_graphs=None):
    # A 512-cell ring can rewind one complete block without moving the
    # surviving attention window. The final sampled token never enters KV.''',
                  '''def oss_prefix_queue(client, items, ctx, raw, reuse, *, answer_only=False, read_graphs=None,
                     extend_rewind=False):
    # The final sampled token never enters KV.''')
    text = change(text, '        result = complete_ids(client, item, 0, ids, previous, ring_total=total, read_graphs=read_graphs, **options)',
                  '''        result = complete_ids(client, item, 0, ids, previous, ring_total=total,
                              read_graphs=read_graphs, extend_rewind=extend_rewind, **options)''')
    anchor = '    model = args.model\n    tuned = vars(args).get("tuned_ops", False)'
    text = change(text, anchor, anchor+'''
    extend = vars(args).get("extend_rewind", False)
    if type(extend) is not bool or extend and (
            mode != "reuse" or model != local.PREFIX_OSS or window not in (None, 1) or
            type(args.slots) is not int or args.slots != 1 or args.weights != "mapped" or
            type(args.ctx) is not int or args.ctx != local.PREFIX_CTX):
        return "--extend-rewind requires --reuse-prefix on one mapped GPT-OSS slot at 2048 positions."''')
    anchor = '    read_graphs = [] if tuned and args.model == local.PREFIX_OSS else None'
    text = change(text, anchor, anchor + '\n    rewind = {"extend_rewind": True} if vars(args).get("extend_rewind") else {}')
    text = change(text, '                       **gap_options) as client:', '                       **gap_options, **rewind) as client:')
    text = change(text, '                    **gap_options)\n', '                    **gap_options, **rewind)\n')
    text = change(text, '                                        answer_only=answer_only, read_graphs=read_graphs)',
                  '                                        answer_only=answer_only, read_graphs=read_graphs, **rewind)')
    text = change(text, 'If this exceeds 256, the new prompt is recomputed.',
                  'Without --extend-rewind a count above 256 triggers recomputation.')
    anchor = '    p.add_argument("--answer-only", action="store_true",'
    return change(text, anchor, '''    p.add_argument("--extend-rewind", action="store_true",
                   help="With --reuse-prefix on GPT-OSS, allow up to 384 committed tokens after a shared "
                        "multiple of 512. At most 256 can belong to the previous prompt.")
''' + anchor)


def tests(text):
    anchor = "    def test_launcher(self):"
    text = change(text, anchor, CASES + anchor)
    text = change(text, 'patch.dict(os.environ, LLMCPU_PREFIX_OSS="wrong", LLAMA_ARG_SWA_FULL="1", LLMCPU_SLOT_OSS="1"):',
                  '''patch.dict(os.environ, LLMCPU_PREFIX_OSS="wrong", LLAMA_ARG_SWA_FULL="1", LLMCPU_SLOT_OSS="1",
                           LLMCPU_PREFIX_REWIND="384"):''')
    text = change(text, '            for bad in (dict(threads=17), dict(threads=True), dict(model=Path("other.gguf")),',
                  '''            for bad in (dict(extend_rewind=1), dict(extend_rewind=True, independent_prefix=None),
                        dict(extend_rewind=True, independent_prefix="granite-moe", model=Path(local.MODEL_FILES["granite-moe"])),
                        dict(threads=17), dict(threads=True), dict(model=Path("other.gguf")),''')
    anchor = '            for alias in (ALIAS, "granite-moe"):'
    text = change(text, anchor, '''            with local.running(**options, extend_rewind=True):
                pass
            self.assertEqual(process.call_args.kwargs["env"]["LLMCPU_PREFIX_REWIND"], "384")
''' + anchor)
    return change(text, '                self.assertNotIn("LLMCPU_SLOT_OSS", env)',
                  '''                self.assertNotIn("LLMCPU_PREFIX_REWIND", env)
                self.assertNotIn("LLMCPU_SLOT_OSS", env)''')


def render(source):
    edits = {"scripts/batch_prompts.py": client, "scripts/local.py": launcher,
             "src/desktop/prefix_blocks.cmake": server, "src/desktop/prefix_oss.inc": context,
             "src/desktop/slots.hpp": header, "tests/test_prefix_oss.py": tests}
    parts = []
    for path, edit in sorted(edits.items()):
        old = (source / path).read_text()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(parts).encode()


CASES = r'''    def test_extended_rewind(self):
        for cut in range(256, 1792, 256):
            for tail, predicted in ((255, 2), (255, 3), (256, 129), (256, 130), (257, 1)):
                for extend in (False, True):
                    previous = [1]*(cut + tail)
                    total = len(previous) + predicted - 1
                    expected = cut if total <= cut+256 or (
                        extend and cut % 512 == 0 and total <= cut+384 and tail <= 256) else 0
                    item = bp.Request(2, 2, "text", 4)
                    client = Mock()
                    for wrong in (False, True):
                        cached = (0 if expected else cut) if wrong else expected
                        client.json.return_value = reply(cut+1, 1, cached)
                        def send():
                            return bp.complete_ids(client, item, 0, [1]*(cut+1), previous,
                                                   ring_total=total, extend_rewind=extend)
                        if wrong:
                            with self.assertRaisesRegex(RuntimeError, "line 2"):
                                send()
                        else:
                            self.assertEqual(send()["id"], 2)

    def test_extended_rewind_markers(self):
        client = Mock()
        for marker in (None, True, 384, "384", "even-384", "even-385"):
            for extend in (False, True):
                answers = pool(MODEL, ALIAS)
                answers[1][0]["llmcpu_prefix_rewind"] = marker
                client.json.side_effect = answers
                if extend and marker == "even-384":
                    bp.verify_pool(client, 1, 2048, MODEL, prefix=True, extend_rewind=True)
                else:
                    with self.assertRaisesRegex(RuntimeError, "rewind"):
                        bp.verify_pool(client, 1, 2048, MODEL, prefix=True, extend_rewind=extend)
        client.json.side_effect = pool(MODEL, ALIAS)
        with self.assertRaisesRegex(RuntimeError, "rewind"):
            bp.verify_pool(client, 1, 2048, MODEL, prefix=True, extend_rewind=True)

    def test_extended_rewind_command(self):
        base = ["batch_prompts.py", ALIAS, "--extend-rewind"]
        with patch.object(local, "resolve_model", return_value=MODEL), \
                patch.object(local, "cpu_options", return_value=(3, None)), patch.object(local, "running") as launch:
            for name, mode in ((ALIAS, "--recompute-prefix"), ("granite-moe", "--reuse-prefix")):
                with patch.object(sys, "argv", [base[0], name, base[2], mode]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                    bp.main()
            launch.assert_not_called()
            client = Mock()
            launch.return_value.__enter__.return_value = client
            answers = pool(MODEL, ALIAS)
            answers[1][0]["llmcpu_prefix_rewind"] = "even-384"
            # 257 committed positions after 512, then a repeat and an
            # odd boundary. Returning to 512 from 769 requires a reset.
            rows = [(767,3,0), (513,1,512), (769,1,512), (769,1,768), (513,1,0)]
            for size, n, hit in rows:
                answers.extend([dict(tokens=[1]*size), reply(size, n, hit)])
            client.json.side_effect = answers
            with patch.object(sys, "argv", [*base, "--reuse-prefix", "--raw", "--steps", "4"]), \
                    patch.object(sys, "stdin", io.StringIO('{"prompt":"test"}\n'*len(rows))), \
                    patch.object(sys, "stdout", io.StringIO()) as out:
                bp.main()
            self.assertIs(launch.call_args.kwargs["extend_rewind"], True)
            self.assertEqual([json.loads(row)["generated_tokens"] for row in out.getvalue().splitlines()],
                             [n for _, n, _ in rows])

'''


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    patch = render(args.source)
    with args.out.open("xb") as out:
        out.write(patch)
