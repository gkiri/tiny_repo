"""words.py - the instruction, word by word (module 6, "Tie the words to a badge and a tray").

The robot reads one short sentence: "put the coral star in the striped tray". We cut it at the spaces and give
every word a number. No sub-words, no tokenizer to train: 25 words cover everything the bench can be asked, plus
<pad> for the empty slots and <unk> for any word we never taught. A sentence becomes 16 numbers, the 16 word
tokens of the trunk (SPEC section 6); ours never use more than 11.

Templates (SPEC sections 3 and 9), numbered as in TEMPLATES:
    0-2  the exam's familiar sentences: put the C S in the P tray / move the C S to the P tray /
         drop the C S into the P tray
    3-5  held out, exam check 4 only: in the P tray put the C S / into the P tray drop the C S /
         to the P tray move the C S. Made only of words training has seen, so check 4 tests word order.
    6    the empty sentence: the exam's blank-instruction probe
    7-9  added to training by ruling 4: the C S goes in the P tray / the P tray gets the C S /
         find the P tray and put the C S in it

Two lists, on purpose:
  - TRAIN_TEMPLATES (0, 1, 2) is the exam's recipe. The exam's familiar checks, the validation layouts and the
    release scenes draw from it, and they must not change: the exam file was hashed before any data existed.
  - TRAIN_DATA_TEMPLATES (0, 1, 2, 7, 8, 9) is what the model learns from: the training demonstrations and pointing
    scenes, and the validation frames that demo_batch and pointing_batch draw, all six equally often.
Why (ruling 4, after job p1): with only 0-2, every colour word sat at position 2 and every shape word at position 3,
and the trunks pointed 38.5 points worse on the held-out sentences. With all six, the colour word sits at positions
1, 2, 5 and 7, and never at 6, where the held-out sentences put it (nor the shape word at 7).

New words go at the end of VOCAB, so no word's number moved. The spec's "at most 16 words" is read as the sentence
length (the 16 word slots); the vocabulary has 27 entries with <pad> and <unk>.
"""
from .bench import COLOURS, SHAPES, TRAYS

PAD, UNK = 0, 1
VOCAB = (("<pad>", "<unk>", "put", "move", "drop", "the", "in", "to", "into", "tray") + COLOURS + SHAPES + TRAYS
         + ("goes", "gets", "find", "and", "it"))
INDEX = {w: i for i, w in enumerate(VOCAB)}
MAX_WORDS = 16

TEMPLATES = (
    "put the {c} {s} in the {p} tray",
    "move the {c} {s} to the {p} tray",
    "drop the {c} {s} into the {p} tray",
    "in the {p} tray put the {c} {s}",
    "into the {p} tray drop the {c} {s}",
    "to the {p} tray move the {c} {s}",
    "",
    "the {c} {s} goes in the {p} tray",
    "the {p} tray gets the {c} {s}",
    "find the {p} tray and put the {c} {s} in it",
)
TRAIN_TEMPLATES = (0, 1, 2)                # the exam's recipe, validation layouts, release scenes: never changes
HELD_OUT_TEMPLATES = (3, 4, 5)             # exam check 4 only
BLANK = 6
TRAIN_DATA_TEMPLATES = (0, 1, 2, 7, 8, 9)  # the training data and the validation frames (ruling 4)


def sentence(kind, tray, template):
    """The words for "this kind of badge into this tray", in one of the templates."""
    return TEMPLATES[template].format(c=COLOURS[kind // len(SHAPES)], s=SHAPES[kind % len(SHAPES)], p=TRAYS[tray])


def encode(text):
    """A sentence as MAX_WORDS numbers: one per word, then <pad> to the end."""
    ids = [INDEX.get(w, UNK) for w in text.lower().split()]
    if len(ids) > MAX_WORDS:
        raise ValueError(f"more than {MAX_WORDS} words: {text!r}")
    return ids + [PAD] * (MAX_WORDS - len(ids))


def decode(ids):
    return " ".join(VOCAB[i] for i in ids if i != PAD)
