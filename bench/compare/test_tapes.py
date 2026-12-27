import unittest
import tapes


def encode(messages, tools):
    return [ord(c) for m in messages for c in m["content"] + "|"]


class TapesTest(unittest.TestCase):
    def test_frozen_chain(self):
        code = "fn test() { /* interesting code */ }\n"*8000
        for n in [131072, 262144]:
            text, turns = tapes.long_tape(code, n, encode)
            self.assertEqual(len(turns), 5)
            self.assertIn("fn test", text)
            ids = [encode(t["body"]["messages"],None) for t in turns]
            self.assertTrue(.82*n <= len(ids[0]) <= .88*n)
            self.assertLess(len(ids[-1]), n)
            for i,t in enumerate(turns):
                self.assertEqual(len(ids[i]),t["canonical_tokens"])
                if i:
                    self.assertEqual(ids[i][:len(ids[i-1])],ids[i-1])
                    self.assertLessEqual(abs(len(ids[i])-len(ids[i-1])-tapes.DELTAS[i-1]),4)
            self.assertTrue(all(x in text for x in tapes.tags(n)))
            self.assertFalse(any(x in turns[-1]["body"]["messages"][-1]["content"] for x in tapes.tags(n)))

    def test_rejects_too_little_source(self):
        with self.assertRaises(ValueError):
            tapes.long_tape("short",131072,encode)
