"""The automatic parts of "a show works end to end" (SPEC section 5), decided by these three rules only:

  1. the scene ends on its guest   the scene reached <draw>, and the last word before it is one of the 24 guests
                                   (singular, any case): that guest is the one the drawing is read against
  2. the drawing parses            the drawing reached <end>, and what lies between <draw> and <end> is a drawing
                                   string as the data defines it: strokes of letter pairs split by commas, 8 to 160
                                   characters (doodles.py: from_string, MIN_LENGTH, MAX_LENGTH)
  3. the tune parses with full bars  the tune reached <end>; it reads as M: line, K: line, body (score.py's layout);
                                   the metre and key parse (tunes.py); and every inner bar adds up to the metre, with at
                                   least one inner bar (tunes.check_bars)
A show works end to end when all three hold and the readers say its picture shows the guest the scene ends on.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import doodles  # noqa: E402  (the data lane's, unchanged)
import tunes  # noqa: E402

GUESTS = ["tree", "sun", "star", "door", "book", "flower", "bird", "key", "fish", "house", "rainbow", "cloud", "moon",
          "mountain", "owl", "hat", "rabbit", "cat", "butterfly", "cake", "crown", "snowman", "clock", "bridge"]


def drawing_string(text):
    """The drawing as the model wrote it: everything before <end> (or all of it, if it never ended), tags removed."""
    body = (text or "").split("<end>")[0]
    return re.sub(r"<[a-z0-9]+>", "", body)


def scene_ends_on_guest(scene_text):
    if "<draw>" not in (scene_text or ""):
        return False, None
    scene = scene_text.split("<draw>")[0].replace("<scene>", "")
    m = re.search(r"([A-Za-z]+)[^A-Za-z]*$", scene)
    word = m.group(1).lower() if m else None
    return word in GUESTS, word


def drawing_parses(text):
    """text: what follows <draw> (a swap's drawing) or a whole scene document (a show)."""
    if "<draw>" in (text or ""):
        text = text.split("<draw>", 1)[1]
    if "<end>" not in (text or ""):
        return False
    s = drawing_string(text)
    return doodles.MIN_LENGTH <= len(s) <= doodles.MAX_LENGTH and doodles.is_doodle(s)


def tune_parses(tune_text):
    """(True/False, detail)."""
    t = tune_text or ""
    if not t.endswith("<end>"):
        return False, "never reached <end>"
    m = re.match(r"(?:<tune>)?M:([^\n]+)\nK:([^\n]+)\n(.*)", t.replace("<end>", ""), re.S)
    if not m:
        return False, "not M: line, K: line, body"
    metre, key, body = (g.strip() for g in m.groups())
    if tunes.parse_metre(metre) is None or tunes.parse_key(key) is None:
        return False, f"metre {metre!r} or key {key!r} does not parse"
    try:
        c = tunes.check_bars(metre, body)
    except Exception as e:                                       # noqa: BLE001 (any failure to read is a failure)
        return False, f"cannot read the body: {type(e).__name__}: {e}"
    if not c["ok"]:
        return False, c.get("error") or f"{c['inner'] - c['good']} of {c['inner']} inner bars are not full"
    return True, f"{c['inner']} inner bars, all full"


def show(scene_text, tune_text):
    ends, word = scene_ends_on_guest(scene_text)
    draws = drawing_parses(scene_text) if "<draw>" in (scene_text or "") else False
    plays, why = tune_parses(tune_text)
    return {"scene_ends_on_guest": ends, "last_word": word, "drawing_parses": draws, "tune_parses_full_bars": plays,
            "tune_detail": why, "auto_ok": bool(ends and draws and plays)}
