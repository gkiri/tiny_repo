"""Tunes: clean IrishMAN's ABC, move a tune to another key exactly, name its family, and check its bars (SPEC 2, 3).

A tune document is   <tune>M:6/8 newline K:D newline body <end>   where the body is one line of ABC with L:1/8.

    python3 tunes.py TUNES.json [N]      # clean N tunes, print one, and report how many pass the bar check
"""
import re
from fractions import Fraction

LETTERS = "CDEFGAB"
FIFTHS = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}        # sharps in the major key of each letter
MODES = {"": 0, "maj": 0, "ion": 0, "mix": -1, "dor": -2, "m": -3, "min": -3, "aeo": -3, "phr": -4, "lyd": 1, "loc": -5}
KEY = re.compile(r"([A-G])([b#]?)([A-Za-z]*)")
MAX_DOC = 512                                                             # tokens: <tune> + text + <end>

# ---- cleaning --------------------------------------------------------------------------------------------------

FIELD = re.compile(r"([A-Za-z]):(.*)")
BARLINE = re.compile(r"\[\||::|:*\|+\]?:*(?:\[?\d+(?:[,-]\d+)*)?|\[\d+(?:[,-]\d+)*")   # | || |] [| |: :| :: |1 :|2 [2


def parse_key(value):
    """'Ador' -> ('A', '', 'dor'); None for 'none', bagpipe keys or anything with extra words."""
    m = KEY.fullmatch(value.strip())
    if not m or m.group(3).lower() not in MODES:
        return None
    return m.group(1), m.group(2), m.group(3)


def sharps(key):
    """Sharps (positive) or flats (negative) in a key signature: ('A', '', 'dor') -> 2."""
    letter, accidental, mode = key
    return FIFTHS[letter] + {"#": 7, "b": -7, "": 0}[accidental] + MODES[mode.lower()]


def parse_metre(value):
    """'6/8' -> Fraction(6, 8); 'C' -> 4/4; 'C|' -> 2/2; None for 'none' and odd metres such as 32/44."""
    value = value.strip()
    if value in ("C", "C|"):
        return Fraction(4, 4) if value == "C" else Fraction(2, 2)
    m = re.fullmatch(r"(\d+)/(\d+)", value)
    if not m or int(m.group(2)) not in (2, 4, 8, 16) or not 1 <= int(m.group(1)) <= 16:
        return None
    return Fraction(int(m.group(1)), int(m.group(2)))


def clean(abc):
    """IrishMAN's ABC -> (metre text, key text, body), or (None, reason).

    Keep only tunes with L:1/8 and one key and one metre throughout. Drop the X:, L: and Q: lines and the quoted chord
    names, join the body into one line, and drop the spaces beside bar lines."""
    fields, body = {}, []
    for line in abc.split("\n"):
        line = line.split("%")[0].rstrip()                                # comments
        m = FIELD.fullmatch(line.strip())
        if m and not body:
            fields.setdefault(m.group(1), []).append(m.group(2).strip())
        elif m:
            return None, "field inside the body"
        elif line.strip():
            body.append(line.strip().rstrip("\\"))
    if set(fields) - set("XLMKQ"):
        return None, "other header field"
    if any(len(fields.get(f, [])) != 1 for f in "LMK"):
        return None, "missing or repeated L, M or K"
    if fields["L"][0] != "1/8":
        return None, "unit length is not 1/8"
    if parse_metre(fields["M"][0]) is None:
        return None, "metre"
    if parse_key(fields["K"][0]) is None:
        return None, "key"
    text = " ".join(body)
    text = re.sub(r'"[^"]*"', "", text)                                   # quoted chord names
    if '"' in text:
        return None, "unmatched quote"
    if re.search(r"\[[A-Za-z]:", text):
        return None, "inline field"
    text = re.sub(r"\s*(" + BARLINE.pattern + r")\s*", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if any(not " " <= c <= "~" for c in text):
        return None, "unknown character"
    if not text:
        return None, "empty"
    return (fields["M"][0], fields["K"][0], text), None


def document(metre, key, body):
    """The text between <tune> and <end>."""
    return f"M:{metre}\nK:{key}\n{body}"


def fits(metre, key, body):
    return len(document(metre, key, body)) + 2 <= MAX_DOC


# ---- notes, transposition and families ---------------------------------------------------------------------------

NOTE = re.compile(r"(![^!]*!|\+[^+]*\+)|([A-Ga-g])([,']*)")   # a decoration (left alone) or a note letter and its octave


def has_accidentals(body):
    return bool(re.search(r"[\^_=]", re.sub(r"![^!]*!|\+[^+]*\+", "", body)))


def step_number(letter, octave_marks):
    """A note's place on the white keys: C (middle C) is 0, D is 1, c is 7, C, is -7, c' is 14."""
    n = LETTERS.index(letter.upper()) + (7 if letter.islower() else 0)
    return n + 7 * octave_marks.count("'") - 7 * octave_marks.count(",")


def write_note(n):
    octave, letter = divmod(n, 7)
    if octave <= 0:
        return LETTERS[letter] + "," * -octave
    return LETTERS[letter].lower() + "'" * (octave - 1)


def transpose(body, steps):
    """Shift every note letter by the same number of steps (exact only together with the matching key change)."""
    def move(m):
        if m.group(1):
            return m.group(1)
        return write_note(step_number(m.group(2), m.group(3)) + steps)
    return NOTE.sub(move, body)


def transposed_key(key, steps, accidental):
    """The key whose tonic is `steps` letters away, with the given accidental ('', '#' or 'b'), in the same mode."""
    letter, _, mode = key
    return LETTERS[(LETTERS.index(letter) + steps) % 7], accidental, mode


def key_text(key):
    return "".join(key)


def transpositions(key_value, max_signature=4):
    """Every (steps, new key text) in the same mode, -3 to +3 letters, with at most 4 sharps or flats, not the original.

    Only for tunes without written accidentals: then each note keeps its place in the scale, so the move is exact."""
    key = parse_key(key_value)
    out = []
    for steps in range(-3, 4):
        for accidental in ("", "#", "b"):
            new = transposed_key(key, steps, accidental)
            if abs(sharps(new)) <= max_signature and key_text(new) != key_value:
                out.append((steps, key_text(new)))
    return out


def melody(body):
    """The step numbers of the tune's notes, leaving out grace notes and all but the first note of each chord."""
    body = re.sub(r"\{[^}]*\}", "", body)
    body = re.sub(r"\[([\^_=]*[A-Ga-g][^\]\[|]*)\]", lambda m: _first_note(m.group(1)), body)
    return [step_number(m.group(2), m.group(3)) for m in NOTE.finditer(body) if not m.group(1)]


def _first_note(chord):
    m = re.search(r"[\^_=]*([A-Ga-g][,']*)", chord)
    return m.group(1) if m else ""


def family(body):
    """The tune's family key: its first 16 melodic steps, which no change of key alters."""
    notes = melody(body)[:17]
    return ",".join(str(b - a) for a, b in zip(notes, notes[1:]))


# ---- the bar checker --------------------------------------------------------------------------------------------

TUPLET = re.compile(r"\((\d)(?::(\d*))?(?::(\d*))?")
NOTE_LEN = re.compile(r"(\^{1,2}|_{1,2}|=)?([A-Ga-gzx])([,']*)(\d*)(/*)(\d*)")
DECORATION_LETTERS = set(".~THLMOPSuvy`\\-") | {")"}


def length(digits, slashes, below):
    """ABC note length in units of L: '' -> 1, '2' -> 2, '/' -> 1/2, '//' -> 1/4, '3/2' -> 3/2, '/4' -> 1/4."""
    n = Fraction(int(digits) if digits else 1)
    if not slashes:
        return n
    if below:
        return n / int(below) / 2 ** (len(slashes) - 1)
    return n / 2 ** len(slashes)


def bars(metre_value, body):
    """Cut the body into bars and add up each bar's note lengths in units of L (1/8).

    Returns a list of (length, left bar line, right bar line, full-bar rests), or raises ValueError for ABC it cannot read.
    Handles fractions, broken rhythm (> and <), triplets and other tuplets, chords, rests, grace notes, ties, slurs,
    decorations, repeats and first and second endings."""
    metre = parse_metre(metre_value)
    compound = metre.numerator % 3 == 0 and metre.numerator > 3
    out, total, left, rests, i = [], Fraction(0), "start", 0, 0
    tuplet = None                                                         # [ratio, notes left]
    last = None                                                           # length of the last note or chord in the bar
    broken = None                                                         # multiplier waiting for the next note

    def add(value):
        nonlocal total, last, tuplet, broken
        if tuplet:
            value *= tuplet[0]
            tuplet[1] -= 1
            if tuplet[1] == 0:
                tuplet = None
        if broken is not None:
            value *= broken
            broken = None
        total += value
        last = value

    while i < len(body):
        c = body[i]
        bar = BARLINE.match(body, i) if c in "|:[" else None
        if bar and (c != "[" or body[i + 1:i + 2] == "|" or body[i + 1:i + 2].isdigit()):
            if broken is not None:
                raise ValueError("broken rhythm across a bar line")
            out.append((total, left, bar.group(0), rests))
            total, left, rests, last = Fraction(0), bar.group(0), 0, None
            i = bar.end()
        elif c == " " or c in DECORATION_LETTERS:
            i += 1
        elif c in "!+\"":
            j = body.find(c, i + 1)
            if j < 0:
                raise ValueError(f"unclosed {c}")
            i = j + 1
        elif c == "{":
            j = body.find("}", i)
            if j < 0:
                raise ValueError("unclosed grace notes")
            i = j + 1                                                     # grace notes take no time
        elif c == "(":
            m = TUPLET.match(body, i)
            if m:
                p = int(m.group(1))
                q = int(m.group(2)) if m.group(2) else {2: 3, 3: 2, 4: 3, 6: 2, 8: 3}.get(p, 3 if compound else 2)
                r = int(m.group(3)) if m.group(3) else p
                tuplet = [Fraction(q, p), r]
                i = m.end()
            else:
                i += 1                                                    # a slur
        elif c in "<>":
            j = i
            while j < len(body) and body[j] == c:
                j += 1
            if last is None:
                raise ValueError("broken rhythm with nothing before it")
            half = Fraction(1, 2 ** (j - i))
            longer, shorter = 2 - half, half
            mine, theirs = (longer, shorter) if c == ">" else (shorter, longer)
            total += last * (mine - 1)
            broken = theirs
            i = j
        elif c == "[":
            j = body.find("]", i)
            if j < 0:
                raise ValueError("unclosed chord")
            inside = [m for m in NOTE_LEN.finditer(body, i + 1, j)]
            if not inside:
                raise ValueError("empty chord")
            first = length(*inside[0].group(4, 5, 6))
            m = re.compile(r"(\d*)(/*)(\d*)").match(body, j + 1)
            add(first * length(*m.groups()))
            i = m.end()
        elif c == "Z":
            m = re.compile(r"Z(\d*)").match(body, i)
            rests += int(m.group(1) or 1)
            i = m.end()
        else:
            m = NOTE_LEN.match(body, i)
            if not m:
                raise ValueError(f"cannot read {body[i:i + 8]!r}")
            add(length(*m.group(4, 5, 6)))
            i = m.end()
    out.append((total, left, "end", rests))
    return [b for b in out if b[0] or b[3]]                               # empty stretches between bar lines are not bars


def check_bars(metre_value, body):
    """Which inner bars add up to the metre. An inner bar has a plain | on both sides: the first and last bar, and bars
    beside repeats, double bars and endings, may be short on purpose (a pick-up and its partner) and are not judged.

    Returns {"ok": every inner bar adds up and there is at least one, "inner": n, "good": n, "bad": [bar numbers]}."""
    try:
        found = bars(metre_value, body)
    except ValueError as e:
        return {"ok": False, "inner": 0, "good": 0, "bad": [], "error": str(e)}
    full = parse_metre(metre_value) * 8                                   # a bar in units of L = 1/8
    inner = [(n, b) for n, b in enumerate(found) if b[1] == "|" and b[2] == "|" and 0 < n < len(found) - 1]
    bad = [n for n, (total, _, _, rests) in inner if total != full and not (rests and total == 0)]
    return {"ok": bool(inner) and not bad, "inner": len(inner), "good": len(inner) - len(bad), "bad": bad}


if __name__ == "__main__":
    import collections
    import json
    import sys
    rows = json.load(open(sys.argv[1]))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else len(rows)
    why, kept, passed = collections.Counter(), 0, 0
    for row in rows[:n]:
        tune, reason = clean(row["abc notation"])
        if tune is None:
            why[reason] += 1
            continue
        kept += 1
        passed += check_bars(tune[0], tune[2])["ok"]
        if kept == 1:
            print(document(*tune), "\n", family(tune[2]))
    print(f"{n} tunes, kept {kept}, pass the bar check {passed} ({passed / max(1, kept):.1%})", why.most_common())
