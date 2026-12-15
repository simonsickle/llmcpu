"""Model-free archive mutations and independent checks of physical row ownership."""
from collections import Counter
import gzip
import json
import unittest

import native as n
from trees import apply


class NativeTests(unittest.TestCase):
    def test_window_addresses(self):
        # Eight independently labelled physical streams, with 256 distinct cells each.
        physical = tuple((i,j) for i in range(8) for j in range(256))
        adjacent = 0
        progressions = Counter()
        sparse = 0
        high = 0
        for mask in range(1,256):
            ids = [i for i in range(8) if mask & (1<<i)]
            count = 1+sum(b-a != 1 for a,b in zip(ids,ids[1:]))
            adjacent += count
            sparse += count > 1
            slab = physical[256*ids[0]:256*(ids[-1]+1)]
            if count > 1:
                high = max(high, 4*256*len(ids))
                for slot in ids:
                    offset = (slot-ids[0])*256
                    self.assertEqual(slab[offset:offset+256], physical[256*slot:256*(slot+1)])
            # At the first change of step, restart the window at the next unused slot.
            windows = []
            for slot in ids:
                if not windows or len(windows[-1]) > 1 and slot-windows[-1][-1] != windows[-1][-1]-windows[-1][-2]:
                    windows.append([])
                windows[-1].append(slot)
            progressions[len(windows)] += 1
            for run in windows:
                step = run[1]-run[0] if len(run)>1 else 1
                for i,slot in enumerate(run):
                    begin = 256*run[0]+256*i*step
                    self.assertEqual(physical[begin:begin+256], physical[256*slot:256*(slot+1)])
        self.assertEqual((adjacent,sparse,high), (576,219,7168))
        self.assertEqual(progressions, {1:65,2:166,3:24})

    def test_mismatched_log(self):
        base = n.HERE/"gapsafe62"
        meta = json.loads((base/"build.json").read_bytes())
        original = json.loads(gzip.decompress((base/"logs.json.gz").read_bytes()))
        n.check_logs(meta,original)
        changes = {"base":meta["tree"]+"\n", "tree":meta["base"]+"\n",
                   "binaries.sha256":meta["binary"]+"  build/gaprows62/llama-server\n",
                   "gapped-marker.log":"LLMCPU_SLOT_GAPS\nllmcpu gaps stride %d%s\n",
                   "gapped-bad.log":"", "compile.log":"", "version.log":"",
                   "driver.log":original["driver.log"].replace(" complete", " failed")}
        for key,value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                # Even after recomputing a single digest the semantic checks must fail.
                adjusted = meta | {"logs":meta["logs"] | {key:n.digest(value.encode())}}
                n.check_logs(adjusted,original | {key:value})

    def test_graph_binding_and_patch(self):
        def patch(tag):
            return gzip.decompress((n.HERE/tag/"release.patch.gz").read_bytes())
        old, new = patch("gaprows62"), patch("gapsafe62")
        self.assertIn(b"llmcpu_slots::gap_rows()",old)
        self.assertNotIn(b"llmcpu_slots::gap_rows()",new)
        self.assertIn(b"execution_scope live_graph(this,ubatch);",new)
        self.assertEqual(new.count(b"llmcpu_slots::gap_rows(ubatch.data.get())"),3)
        self.assertEqual(new.count(b"llmcpu_slots::gap_rows(ubatch->data.get())"),1)
        self.assertEqual(new.count(b"llmcpu_slots::gap_rows(params.ubatch.data.get())"),1)
        key = "src/desktop/gap_plan.hpp"
        head = b"diff --git a/"+key.encode()
        piece = new[new.index(head):].split(b"diff --git a/",2)[1]
        part = b"diff --git a/"+piece
        pin = json.loads((n.HERE/"gapsafe62/build.json").read_bytes())["after"][key]
        meta = {"before":{key:None},"after":{key:pin}}
        apply(meta,part,{})
        for bad in (part.replace(b"owner==data",b"owner!=data"), part.replace(b"+1,46",b"+1,44")):
            with self.assertRaises(ValueError):
                apply(meta,bad,{})
        with self.assertRaises(ValueError):
            apply(meta,part,{key:b"stale\n"})


if __name__ == "__main__":
    unittest.main()
