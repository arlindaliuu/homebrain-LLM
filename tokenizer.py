"""
Byte-level BPE tokenizer, written from scratch (the same idea GPT-2/GPT-4 use).

How it works:
  1. Text is split into "words" with a regex, so merges never cross word
     boundaries (e.g. "dog" and "." stay separate pieces).
  2. Each word becomes its UTF-8 bytes. Any text can be encoded, and the
     base vocabulary is the 256 possible byte values.
  3. Training repeatedly finds the most frequent adjacent pair of tokens and
     merges it into a new token, until the vocabulary reaches the target size.
  4. Encoding replays those merges in the order they were learned.
"""
import codecs
import json
import re
from collections import Counter, defaultdict

# Contractions | letter runs | digit runs | punctuation runs | whitespace.
# Every character matches exactly one branch, so no text is ever dropped.
SPLIT_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)

EOT = "<|endoftext|>"  # marks the boundary between documents


def _merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=None, special_tokens=(EOT,)):
        self.merges = {}  # (id_a, id_b) -> new_id, in the order they were learned
        self.special_names = list(special_tokens)
        self._build(merges or [])

    # ------------------------------------------------------------------ setup
    def _build(self, merge_list):
        self.merges = {tuple(p): 256 + i for i, p in enumerate(merge_list)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in self.merges.items():
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        first_special = 256 + len(self.merges)
        self.special = {s: first_special + i for i, s in enumerate(self.special_names)}
        self.special_inv = {i: s for s, i in self.special.items()}
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in self.special) + ")")
            if self.special else None
        )
        self._cache = {}

    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(self.special)

    def _chunks(self, text):
        """Yield (is_special, piece), splitting out special tokens like <|endoftext|>."""
        if not self._special_re:
            yield False, text
            return
        for piece in self._special_re.split(text):
            if piece:
                yield piece in self.special, piece

    # --------------------------------------------------------------- training
    def train(self, text, vocab_size, verbose=True):
        num_merges = vocab_size - 256 - len(self.special_names)
        assert num_merges >= 0, "vocab_size must be at least 256 + number of special tokens"

        # Count each distinct word once; BPE then works on (word, count) pairs,
        # which is much faster than working on the raw text.
        word_counts = Counter()
        for is_special, piece in self._chunks(text):
            if not is_special:
                word_counts.update(SPLIT_PATTERN.findall(piece))
        words = [list(w.encode("utf-8")) for w in word_counts]
        counts = list(word_counts.values())

        # How often each adjacent pair occurs, and which words contain it.
        pair_counts = defaultdict(int)
        where = defaultdict(set)
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += counts[i]
                where[p].add(i)

        merge_list = []
        for m in range(num_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2:
                break  # nothing left worth merging
            new_id = 256 + m
            merge_list.append(best)
            # Only the words containing `best` change: update their pair stats.
            for i in list(where[best]):
                w, c = words[i], counts[i]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= c
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    where[p].discard(i)
                w = _merge(w, best, new_id)
                words[i] = w
                for p in zip(w, w[1:]):
                    pair_counts[p] += c
                    where[p].add(i)
            where.pop(best, None)
            if verbose and (m + 1) % 250 == 0:
                print(f"  merge {m + 1}/{num_merges}")

        self._build(merge_list)
        if verbose:
            print(f"  learned {len(merge_list)} merges -> vocab size {self.vocab_size}")
        return self

    # --------------------------------------------------------------- encoding
    def _encode_word(self, word):
        ids = self._cache.get(word)
        if ids is not None:
            return ids
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available in this word.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        self._cache[word] = ids
        return ids

    def encode(self, text):
        out = []
        for is_special, piece in self._chunks(text):
            if is_special:
                out.append(self.special[piece])
            else:
                for word in SPLIT_PATTERN.findall(piece):
                    out.extend(self._encode_word(word))
        return out

    def token_bytes(self, idx):
        if idx in self.special_inv:
            return self.special_inv[idx].encode("utf-8")
        return self.vocab[idx]

    def decode(self, ids):
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def stream_decoder(self):
        """Returns a function that turns token ids into text one at a time.

        A single token can end in the middle of a multi-byte character (e.g. an
        emoji), so bytes are held back until the character is complete."""
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        return lambda idx: dec.decode(self.token_bytes(idx))

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        merges = sorted(self.merges.items(), key=lambda kv: kv[1])
        return {"merges": [list(p) for p, _ in merges], "special_tokens": self.special_names}

    @classmethod
    def from_dict(cls, d):
        return cls(merges=d["merges"], special_tokens=d["special_tokens"])

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
