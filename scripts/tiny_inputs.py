"""Regenerate the TinyLlama calibration and chat IDs with llama2.c's BPE rules."""
from pathlib import Path
import struct


class TinyTokenizer:
    def __init__(self, filename):
        self.data, self.scores = [], []
        with open(filename, 'rb') as f:
            f.read(4)
            for _ in range(32000):
                score, n = struct.unpack('<fi', f.read(8))
                self.data.append(f.read(n))
                self.scores.append(score)
        self.lookup = {x:i for i,x in enumerate(self.data)}

    def encode(self, text):
        ids = [1]
        for c in ' '+text if text else '':
            b = c.encode('utf-8')
            if b in self.lookup:
                ids.append(self.lookup[b])
            else:
                ids.extend(3 + v for v in b)
        while True:
            best, index, token = -1e10, None, None
            for i, (a,b) in enumerate(zip(ids, ids[1:])):
                v = self.lookup.get(self.data[a] + self.data[b])
                if v is not None and self.scores[v] > best:
                    best, index, token = self.scores[v], i, v
            if index is None:
                return ids
            ids[index:index+2] = [token]

    def decode(self, ids):
        return b''.join(bytes([i-3]) if 3 <= i < 259 else self.data[i]
                        for i in ids if i > 2).decode('utf-8', errors='replace')


if __name__ == "__main__":
    t = TinyTokenizer('models/tokenizer.bin')
    folder = Path('tests/tiny')
    folder.mkdir(exist_ok=True)
    for name in ('prompts', 'validation', 'dev'):
        with (folder / f'{name}.ids').open('w') as f:
            for line in Path('tests/qwen', name+'.txt').read_text().splitlines():
                ids = t.encode(line)
                if name in ('dev', 'prompts'):
                    # Explicit EOS separates the user and assistant turns.
                    ids = t.encode('<|user|>\n'+line) + [2] + t.encode('\n<|assistant|>\n')[2:]
                print(*ids, file=f)
