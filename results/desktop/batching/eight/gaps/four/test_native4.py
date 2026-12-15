"""Check the archived build and deliberately inconsistent receipts."""
import gzip
import json
import unittest

import native4 as n
from opportunity import inspect


class Check(unittest.TestCase):
    def test_ledger(self):
        meta = n.check()
        logs = json.loads(gzip.decompress((n.HERE/"logs.json.gz").read_bytes()))
        mutations = {
            "base":meta["tree"]+"\n", "tree":meta["base"]+"\n",
            "binaries.sha256":meta["binary"]+"  build/gapsafe62/llama-server\n",
            "gapped-marker.log":"LLMCPU_SLOT_GAPS\nllmcpu gaps stride %d%s\n",
            "gapped-bad.log":"", "sync.log":"", "compile.log":"", "version.log":"",
            "driver.log":logs["driver.log"].replace(" complete"," failed"),
        }
        for key,value in mutations.items():
            # Exercise the semantic checks even after the per-file hash is updated.
            tweaked = meta | {"logs":meta["logs"] | {key:n.digest(value.encode())}}
            with self.subTest(key=key), self.assertRaises(ValueError):
                n.receipts(tweaked,logs | {key:value})

    def test_historical_counts(self):
        self.assertEqual(inspect("queue-q3"), (73,49,1,7))
        self.assertEqual(inspect("queue-granite"), (71,50,1,4))
        self.assertEqual(inspect("natural-q3"), (63,41,4,2))
        self.assertEqual(inspect("natural-granite"), (58,35,2,5))


if __name__=="__main__":
    unittest.main()
