"""Model-free regression tests for matching histories and duplicate references."""
import unittest

import compare as c


def sample(ids,vectors,prompt_n=3,stop="limit",text="x"):
    return "chat",list(range(prompt_n)),dict(tokens=ids,stop=stop,text_sha256=text),vectors


class Checks(unittest.TestCase):
    def test_first_changed_decision_counts(self):
        a=sample([1,2,3,4],["a","b","c","d"])
        b=sample([1,7,3,4],["a","x","y","z"])
        r=c.request(a,b)
        self.assertEqual((r["rows"],r["changed_positions"]),(2,[3]))
        self.assertEqual((r["first_id_step"],r["ids"],r["decision_hashes"]),(1,[2,7],["b","x"]))

    def test_equal_answers_can_have_different_rows(self):
        a=sample([4,5],["a","b"],256)
        b=sample([4,5],["c","d"],256)
        r=c.request(a,b)
        self.assertFalse(r["changed"])
        self.assertEqual(r["changed_positions"],[255,256])
        self.assertEqual((r["late"],r["late_changed"]),(1,1))

    def test_length_and_stop(self):
        a=sample([4,5],["a","b"])
        b=sample([4],["a"],stop="eos")
        r=c.request(a,b)
        self.assertTrue(r["changed"])
        self.assertEqual((r["rows"],r["ids"],r["decision_hashes"]),(1,[5,None],[]))
        self.assertTrue(c.request(a,sample([4,5],["a","b"],stop="eos"))["changed"])
        self.assertTrue(c.request(a,sample([4,5],["a","b"],text="y"))["changed"])

    def test_invalid(self):
        a=sample([1],["a"])
        with self.assertRaises(ValueError): c.request(a,sample([1],["a"],4))
        with self.assertRaises(ValueError): c.request(a,sample([1],[]))
        with self.assertRaises(ValueError): c.compare({"a":a},{"b":a})


if __name__=="__main__":
    unittest.main()
