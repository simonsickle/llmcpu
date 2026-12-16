"""Exercise first divergence, prefix identity and later recovery."""
import unittest
import compare as c


def sample():
    header = dict(tokens=[12, 20, 7])
    scores = [c.r.sha(str(i).encode()) for i in range(17)]
    rows = [dict(prefix=3) for _ in range(6)]
    rows[2]["top"] = list(range(17))
    rows[4]["scores"] = scores
    return dict(headers=dict(plain=header), records=rows)


class Histories(unittest.TestCase):
    def test_all_equal(self):
        row = c.compare(sample(), sample(), 3)
        self.assertEqual((row["compared"], row["continuation_equal"], row["first_difference"]), (17, 16, None))

    def test_prompt_drift(self):
        old, new = sample(), sample()
        new["headers"]["plain"]["tokens"][2] += 1
        with self.assertRaisesRegex(ValueError, "Different input prefix"):
            c.compare(old, new, 3)

    def test_diverging_history(self):
        old, new = sample(), sample()
        for step in (0, 3, 16):
            with self.subTest(step=step):
                new = sample()
                new["records"][2]["top"][step] = 99
                new["records"][4]["scores"][step] = "e"*64
                row = c.compare(old, new, 3)
                self.assertEqual(row["compared"], step+1)
                self.assertEqual(row["first_difference"]["step"], step)
                self.assertEqual(row["first_difference"]["position"], 2+step)
                self.assertEqual(row["continuation_equal"], max(0, step-1))

    def test_winner_inconsistent_with_hash(self):
        old, new = sample(), sample()
        new["records"][2]["top"][3] = 99
        with self.assertRaisesRegex(ValueError, "Same FP32 row"):
            c.compare(old, new, 3)

    def test_same_winner_different_hash(self):
        old, new = sample(), sample()
        new["records"][4]["scores"][1] = "f"*64
        row = c.compare(old, new, 3)
        self.assertEqual((row["compared"], row["continuation_equal"], row["first_difference"]), (17, 15, None))


if __name__ == "__main__":
    unittest.main()
