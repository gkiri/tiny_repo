"""One alphabet for three crafts: exactly 4,096 token ids (SPEC section 2).

    ids 0-7      eight special tokens: <pad> <scene> <draw> <tune> <end> and three spares
    ids 8-103    newline, then the 95 printable ASCII characters in code order (space is 9, "~" is 103)
    ids 104-4095 3,992 merges, learned from the training stories only

Stories are cut into small units first, and merges never cross a unit. Every capital letter, every digit and every
comma is a unit of its own, so they are never merged with anything: a capital A is the same token in a story, a tune and
a drawing. Doodles and tunes skip the merges entirely: one character is one token, with the same ids.

    python3 alphabet.py      # a tiny demo: learn merges from one sentence and print the tokens
"""
import heapq
import json
import re
from collections import Counter, defaultdict

SPECIALS = ["<pad>", "<scene>", "<draw>", "<tune>", "<end>", "<spare5>", "<spare6>", "<spare7>"]
PAD, SCENE, DRAW, TUNE, END = 0, 1, 2, 3, 4
CHARS = "\n" + "".join(chr(code) for code in range(32, 127))     # ids 8 to 103
FIRST_MERGE_ID = len(SPECIALS) + len(CHARS)                       # 104
VOCAB_SIZE = 4096
N_MERGES = VOCAB_SIZE - FIRST_MERGE_ID                            # 3,992
CHAR_ID = {c: len(SPECIALS) + i for i, c in enumerate(CHARS)}

# The splitting rule, one alternative per line. A unit is the first alternative that matches.
UNIT = re.compile(
    r" ?[a-z']+"              # a lowercase word with an optional leading space: " sat", "en", " don't"
    r"|[A-Z0-9,]"             # a capital, a digit or a comma: always alone
    r"| ?[^A-Za-z0-9,\s]+"    # any other run of punctuation, with an optional leading space: ".", ' "', "!?"
    r"|\n+"                   # a run of newlines (a paragraph break can become one token)
    r"| "                     # a space that is followed by none of the above (before a capital, digit or comma)
)


def split_units(text):
    """Cut text into the units merges may not cross. Raises ValueError on a character outside the alphabet."""
    bad = set(text) - CHAR_ID.keys()
    if bad:
        raise ValueError(f"characters outside the alphabet: {sorted(bad)!r}")
    return UNIT.findall(text)


def count_units(texts):
    """A table of unit counts, the only thing the merge learner needs."""
    counts = Counter()
    for text in texts:
        counts.update(split_units(text))
    return counts


def learn_merges(unit_counts, n_merges=N_MERGES, say=None):
    """Byte-pair merges: again and again, join the most frequent neighbouring pair into one new token.

    Ties go to the pair that sorts first, so the same counts always give the same merges. A pair whose joined
    string is already a token is skipped, so every one of the 4,096 tokens is a different string.
    Pair counts are updated only for the units that contain the chosen pair, which keeps 100k units fast.
    """
    for unit in unit_counts:
        if UNIT.fullmatch(unit) is None:
            raise ValueError(f"not a unit of the splitting rule: {unit!r}")
    words = [list(unit) for unit in unit_counts if len(unit) > 1]       # one-character units can never merge
    counts = [unit_counts[unit] for unit in unit_counts if len(unit) > 1]
    pair_count = Counter()
    where = defaultdict(set)                                            # pair -> numbers of the units holding it
    for i, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_count[pair] += counts[i]
            where[pair].add(i)
    heap = [(-c, a, b) for (a, b), c in pair_count.items()]
    heapq.heapify(heap)
    known = set(CHARS)
    banned = set()                                                      # pairs whose joined string is already a token
    merges = []
    while len(merges) < n_merges and heap:
        negative, a, b = heapq.heappop(heap)
        if (a, b) in banned or pair_count.get((a, b), 0) != -negative:
            continue                                                    # skipped, or an old entry whose count has changed
        if a + b in known:
            banned.add((a, b))
            continue
        merges.append((a, b))
        known.add(a + b)
        changed = set()
        for i in list(where[(a, b)]):
            word, c = words[i], counts[i]
            for pair in zip(word, word[1:]):                            # take the unit's old pairs away ...
                pair_count[pair] -= c
                where[pair].discard(i)
                changed.add(pair)
            words[i] = word = merge_pair(word, a, b)
            for pair in zip(word, word[1:]):                            # ... and put its new pairs back
                pair_count[pair] += c
                where[pair].add(i)
                changed.add(pair)
        for pair in changed:
            if pair_count[pair] > 0 and pair not in banned:
                heapq.heappush(heap, (-pair_count[pair], *pair))
        if say and len(merges) % 500 == 0:
            say(f"  {len(merges):,} merges, latest {a + b!r}")
    return merges


def merge_pair(symbols, a, b):
    """Join every neighbouring (a, b) in a list of symbols, left to right."""
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class Alphabet:
    """The 4,096 tokens and the merges, with encode and decode."""

    def __init__(self, merges):
        if len(merges) > N_MERGES:
            raise ValueError(f"at most {N_MERGES} merges")
        self.merges = [tuple(m) for m in merges]
        self.tokens = SPECIALS + list(CHARS) + [a + b for a, b in self.merges]
        self.id = {t: i for i, t in enumerate(self.tokens) if i >= len(SPECIALS)}
        if len(self.id) != len(self.tokens) - len(SPECIALS):
            raise ValueError("two tokens have the same string")
        self.rank = {pair: r for r, pair in enumerate(self.merges)}
        self.cache = {}

    def encode_unit(self, unit):
        """Apply the merges in the order they were learned (lowest rank first) until none applies."""
        ids = self.cache.get(unit)
        if ids is None:
            symbols = list(unit)
            while len(symbols) > 1:
                pairs = [(self.rank.get(p, N_MERGES), p) for p in zip(symbols, symbols[1:])]
                best_rank, best = min(pairs)
                if best_rank == N_MERGES:
                    break
                symbols = merge_pair(symbols, *best)
            ids = self.cache[unit] = [self.id[s] for s in symbols]
        return ids

    def encode_scene(self, text):
        """Story text -> token ids (no special tokens)."""
        return [i for unit in split_units(text) for i in self.encode_unit(unit)]

    def decode(self, ids):
        """Token ids -> the exact text. Special tokens come back as their names, such as <draw>."""
        return "".join(self.tokens[i] for i in ids)

    def save(self, folder):
        """vocab.json lists the 4,096 token strings in id order; merges.txt holds one JSON pair per line."""
        with open(f"{folder}/merges.txt", "w") as f:
            for a, b in self.merges:
                f.write(json.dumps([a, b]) + "\n")
        vocab = {"size": len(self.tokens), "specials": SPECIALS, "first_merge_id": FIRST_MERGE_ID,
                 "split_rule": UNIT.pattern, "tokens": self.tokens}
        with open(f"{folder}/vocab.json", "w") as f:
            json.dump(vocab, f, indent=0)

    @classmethod
    def load(cls, folder):
        with open(f"{folder}/merges.txt") as f:
            return cls([tuple(json.loads(line)) for line in f if line.strip()])


def encode_chars(text):
    """Doodles and tunes: one character, one token."""
    try:
        return [CHAR_ID[c] for c in text]
    except KeyError as e:
        raise ValueError(f"character outside the alphabet: {e.args[0]!r}") from None


if __name__ == "__main__":
    counts = count_units(["Ben sat. Ben sat on a mat, and Ben sat again."] * 3)
    abc = Alphabet(learn_merges(counts, n_merges=12))
    ids = abc.encode_scene(" Ben sat.")
    print("units :", split_units(" Ben sat."))
    print("tokens:", [abc.tokens[i] for i in ids], ids)
    print("tune  :", encode_chars("K:D\nA2B|"))
