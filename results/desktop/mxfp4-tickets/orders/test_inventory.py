"""Offline checks for descriptor order, projection roles, type IDs and directory offsets."""
from copy import deepcopy
import json
import unittest

from inventory import HERE,reconstruct,unpack,SIZE


class TestInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((HERE/"inventory.json").read_bytes())

    def test_rebuild(self):
        fields = reconstruct(self.doc["classes"])
        self.assertEqual(fields,{k:self.doc[k] for k in fields})
        self.assertEqual(fields["routers"],[f"blk.{i}.ffn_gate_inp.weight" for i in range(24)])
        self.assertEqual(fields["by_type"],dict(F32=289,Q8_0=98,MXFP4=72))

    def test_roles(self):
        for source,value in (("ffn_gate_inp.weight","ffn_gate_exps.bias"),
                             ("ffn_gate_exps.bias","ffn_gate_exps.weight"),
                             ("ffn_gate_inp.weight","different.weight")):
            rows = deepcopy(self.doc["classes"])
            row, = (r for r in rows if r[0].endswith(source))
            row[0] = row[0].replace(source,value)
            with self.assertRaises(ValueError):
                reconstruct(rows)

    def test_descriptor_change(self):
        for field,value in ((1,"F32"),(2,[2880,201056]),(3,24)):
            rows = deepcopy(self.doc["classes"])
            rows[0][field]=value
            with self.assertRaises(ValueError):
                reconstruct(rows)
        rows = deepcopy(self.doc["classes"])
        rows[4],rows[5] = rows[5],rows[4]
        with self.assertRaises(ValueError):
            reconstruct(rows)

    def test_invalid_directory(self):
        for data in (b"",bytes(SIZE),bytes(SIZE+1)):
            with self.assertRaises(ValueError):
                unpack(data)


if __name__=="__main__":
    unittest.main()
