"""CPU-only format tests. They never run a checker, read a model, or invent a route result."""
import io
import unittest

import audit
import capture


def event_fixture():
    rows = []
    for step in range(3):
        for layer in range(24):
            tokens = 32 if not step and layer<23 else 1
            counts = [tokens if i in (0,1,2,31) else 0 for i in range(32)]
            for op in ("gud" if layer%2 else "ugd"):
                rows.append(audit.line(len(rows),layer,op,counts,tokens))
    return "".join(rows).encode()


class TestAudit(unittest.TestCase):
    def test_sources(self):
        a,b = audit.source(32)
        c,d = audit.source(64)
        self.assertEqual((len(b),len(d)),(32,63))
        self.assertEqual(a["decode_ids"],c["decode_ids"][:32])
        self.assertEqual([top for top,_ in d],c["decode_ids"][1:])
        self.assertEqual(b,d[:32])
        with self.assertRaises(ValueError):
            audit.source(63)

    def test_stream(self):
        raw = event_fixture()
        data = audit.decode_events(raw,2)
        self.assertEqual(data["masks"],[["80000007"]*24]*2)
        self.assertEqual(data["order"],["ug"*12]*3)
        self.assertEqual(sum(data["prefill"][22]),128)
        self.assertEqual(sum(data["prefill"][23]),4)
        self.assertEqual(audit.digest_events(data["prefill"],data["masks"],data["order"]),audit.sha(raw))
        data["masks"][1][4] = "8000000b"
        self.assertNotEqual(audit.digest_events(data["prefill"],data["masks"],data["order"]),audit.sha(raw))
        for wrong in ("80000003","180000007","0x80000007","8000000B","0000001"):
            data["masks"][1][4] = wrong
            with self.assertRaises(ValueError):
                audit.digest_events(data["prefill"],data["masks"],data["order"])

    def test_bad_events(self):
        src = event_fixture().splitlines(keepends=True)
        for row,before,after in [(0,b"blk.0.",b"blk.1."),(1,b"_gate_",b"_up_"),
                                 (2,b" 4 32 ",b" 1 32 "),(3,b" 1 32 ",b" 1 1 "),
                                 (74,b"01010100",b"01010001"), (75,b"01010100",b"02010000")]:
            bad = src.copy()
            bad[row] = bad[row].replace(before,after,1)
            self.assertNotEqual(bad,src)
            with self.assertRaises(ValueError):
                audit.decode_events(b"".join(bad),2)
        with self.assertRaises(ValueError):
            audit.decode_events(b"".join(src[:-1]),2)

    def test_overlap(self):
        # Intersections with 0xf have sizes 0,1,2,3,4. Check both pair enumerations.
        t = [[f"{mask:08x}"]*24 for mask in (15,240,15,225,15,195,15,135,15,15)]
        result = audit.overlaps(t)
        self.assertEqual(result["aligned"]["histogram"],[24]*5)
        self.assertEqual(result["aligned"]["shared"],240)
        self.assertEqual(result["aligned"]["union"],720)
        self.assertEqual(result["neighbors"]["histogram"],[48,48,48,48,24])

    def test_markers(self):
        lines = [audit.MAPPED, "llmcpu replay 32 64",audit.RAW,audit.Q8]
        audit.markers("observed",64,lines)
        for bad in [lines[1:],lines+[audit.UPSTREAM],lines+[audit.RAW],
                    lines+["llmcpu MXFP4_pack AVX2"], lines+["llmcpu replay warm 32 64"]]:
            with self.assertRaises(ValueError):
                audit.markers("observed",64,bad)
        with self.assertRaises(ValueError):
            audit.markers("upstream",64,lines)

    def test_scores(self):
        history = {"steps":1,"decode_ids":[4],"prefix_ids":list(range(32))}
        packet = audit.packed(history["prefix_ids"]+[0x4c435055,audit.WIDTH,1])
        scores = bytes(audit.WIDTH*4)
        stream = packet+audit.packed([4,0])+scores
        result = capture.read_scores(io.BytesIO(stream),history)
        self.assertEqual(result["rows"],[[0,audit.sha(scores)]])
        for bad in (stream+b"\x00",stream[:-1],packet+audit.packed([5,0])+scores):
            with self.assertRaises(ValueError):
                capture.read_scores(io.BytesIO(bad),history)


if __name__=="__main__":
    unittest.main()
