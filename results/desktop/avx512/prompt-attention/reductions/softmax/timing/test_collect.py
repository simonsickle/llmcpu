"""Run without a model, native build or measurements."""
import json
import unittest
import collect


def fixture():
    lines = ["tail_period,round,first,rows,avx2_ns,avx512_ns"]
    for period in (0,1,8,64):
        for n,first in enumerate(["avx2","avx512","avx512","avx2"]*2):
            a,b = (262144,131072) if first=="avx2" else (131072,262144)
            lines.append(f"{period},{n},{first},65536,{a},{b}")
    return ("\n".join(lines)+"\n").encode()


class Timings(unittest.TestCase):
    def test_ratios_and_orders(self):
        result = json.loads(collect.render(fixture(),{})["metadata.json"])
        self.assertEqual(result["rows_per_path"],2097152)
        self.assertEqual(set(result["results"]),{"0","1","8","64"})
        for row in result["results"].values():
            self.assertEqual(row,dict(pairs=8,wins=4,ties=0,avx2_ns_per_row=3,avx512_ns_per_row=3,
                                      paired=1.25,avx2_first=2,avx512_first=.5,combined=1))

    def test_framing(self):
        raw = fixture()
        for changed in (raw[:-1], raw+b"\n", raw.replace(b"\n",b"\r\n"), raw.split(b"\n",1)[1],
                        raw.replace(b"avx2_ns,avx512_ns",b"avx512_ns,avx2_ns")):
            with self.assertRaises(ValueError):
                collect.parse(changed)

    def test_schedule(self):
        raw = fixture()
        for field,value in ((0,"64"),(1,"1"),(2,"avx512"),(3,"4096"),(4,"0"),(5,"-1"),
                            (4,"0001"),(5,str(2**63)),(4,"0.5")):
            lines = raw.decode().splitlines()
            row = lines[1].split(",")
            row[field] = value
            lines[1] = ",".join(row)
            with self.subTest(field=field,value=value), self.assertRaises(ValueError):
                collect.parse(("\n".join(lines)+"\n").encode())

    def test_ties(self):
        raw = fixture().replace(b"262144",b"131072")
        result = json.loads(collect.render(raw,{})["metadata.json"])["results"]["8"]
        self.assertEqual((result["wins"],result["ties"],result["paired"]),(0,8,1))


if __name__=="__main__":
    unittest.main()
