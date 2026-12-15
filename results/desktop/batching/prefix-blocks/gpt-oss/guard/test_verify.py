"""Evidence mutations and pure arithmetic checks. No model, network or local build."""
from copy import deepcopy
import unittest
from verify import HERE, CONTROL, archive, expected, manifest, transcript


class GuardEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = manifest()
        cls.output = (HERE/"raw/run.txt").read_bytes()
        cls.receipt = (HERE/"raw/metadata.txt").read_bytes()

    def test_frozen(self):
        source = archive(self.m)
        self.assertEqual(source["cpp_sha256"],"e6f862c8728360adff81ec4591e8a2f9aff23fa6174d2ed7ae67546a574c329f")
        totals = transcript(self.m,self.output,self.receipt)
        self.assertEqual((totals["hits"],totals["misses"],totals["requests"]),(45,40,85))
        self.assertEqual((totals["writes"],totals["columns"]),(86636,415991))

    def test_each_total(self):
        for key,value in expected().items():
            with self.subTest(changed=key):
                bad = self.output.replace(f"{key}={value}".encode(),f"{key}={value+1}".encode())
                self.assertNotEqual(bad,self.output)
                with self.assertRaisesRegex(ValueError,"controls or transition"):
                    transcript(self.m,bad,self.receipt.replace(self.output,bad))

    def test_drop_control(self):
        bad = self.output.replace((CONTROL+"\n").encode(),b"")
        with self.assertRaises(ValueError):
            transcript(self.m,bad,self.receipt.replace(self.output,bad))

    def test_receipt(self):
        for old, new in ((b"state.cpp: OK",b"state.cpp: FAILED"),
                         (self.m["executable"].encode(),b"0"*64)):
            with self.assertRaisesRegex(ValueError,"receipt"):
                transcript(self.m,self.output,self.receipt.replace(old,new))

    def test_changed_fragments(self):
        for name in self.m["inputs"]:
            copy = deepcopy(self.m)
            copy["inputs"][name] = "0"*64
            with self.subTest(name=name), self.assertRaises(ValueError):
                archive(copy)
        copy = deepcopy(self.m)
        copy["patch_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            archive(copy)
        copy = deepcopy(self.m)
        copy["after"]["src/desktop/prefix_oss.inc"] = "0"*64
        with self.assertRaises(ValueError):
            archive(copy)

    def test_followup_coverage(self):
        # An earlier hit at old_cut left at least its preceding block. An
        # accepted next cut cannot go backwards by even one complete block.
        for old_cut in range(256,1793,256):
            for new_cut in range(256,1793,256):
                for tail in (1,2,127,128,255,256):
                    total = new_cut+tail
                    if total <= old_cut:
                        continue
                    self.assertGreaterEqual(new_cut,old_cut)
                    latest_first = max(old_cut-256,total-512)
                    self.assertLessEqual(latest_first,new_cut-256)

    def test_wrap_on_257th_token(self):
        cut=768
        for tail in (255,256,257):
            total=cut+tail
            old=(total-1)%512+1
            first_freed=min(p%512 for p in range(cut,total))
            self.assertEqual(min(old,first_freed),256 if tail<=256 else 0)

    def test_no_stale_cursor_getter(self):
        # find_slot() before the rewind cannot distinguish these two heads.
        for old in (0,512):
            self.assertEqual(old%512,0)
        self.assertNotEqual(min(0,256),min(512,256))


if __name__=="__main__":
    unittest.main()
