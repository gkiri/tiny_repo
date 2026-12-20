"""Scenes: cut a SimpleStories story right after a sentence that ends on a guest you could draw (SPEC section 3).

    "...Mia pushed the old gate open. Behind it, in the tall grass, sat a dragon."   -> guest: dragon

The rule, in order:
1. Normalise: curly quotes and dashes become ASCII; a story with any other non-ASCII character, or with stray markup
   ("---", "***", "**bold**", a "Story 3" heading), is dropped.
2. Cut the story into sentences.
3. A candidate is a sentence whose last word is a guest, written in lowercase and singular ("stars" and "Star" do not count).
4. Reject a candidate when the sentence is negated ("There was no cat.") or a question ("Where is the key?"), when the
   quotation marks before the cut are unmatched, when the guest has no article or owner in front of it (so it is not a
   verb: "They went to fish."), when it ends a fixed phrase on the reject list ("in the sun", "behind the door", "a piece
   of cake"), when the guest is only what something is compared to ("bright as the sun", "wings like a butterfly"), or
   when it is a figure of speech with nothing to draw ("all the colors of the rainbow", "curiosity was a bridge").
5. Take the latest candidate whose scene has at least 3 sentences and 30 words and whose whole document fits 512 tokens.

    python3 scenes.py STORIES.parquet [N]    # print N random cuts to read by eye
"""
import re

# The candidate guests (SPEC section 3.1): one constant for the whole build. The pilot judge drops two (DROPPED).
CANDIDATES = ["tree", "sun", "star", "door", "book", "flower", "bird", "key", "fish", "house", "castle", "rainbow",
              "cloud", "moon", "mountain", "owl", "hat", "rabbit", "cat", "butterfly", "cake", "crown", "snowman",
              "clock", "dragon", "bridge"]
DROPPED = ["dragon", "castle"]                           # the pilot judge's two lowest (records/pilot_judge.json)
GUESTS = [g for g in CANDIDATES if g not in DROPPED]

MIN_SENTENCES, MIN_WORDS = 3, 30
DOC_TOKENS = 512
MAX_DOODLE = 160                                         # the longest doodle string we keep (doodles.py)
MAX_SCENE_TOKENS = DOC_TOKENS - 3 - MAX_DOODLE           # <scene> text <draw> doodle <end>: any doodle still fits
# data.py allows longer scenes, per guest: room is left for at least a quarter of that guest's training doodles, and
# each scene is paired with a doodle short enough for its own document to fit.

ASCII = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
})


OTHER = re.compile(r"[^\n -~]")                         # anything but a newline and printable ASCII
# Stray markup from the story generator: a line with no letter or digit ("---", "***"), bold text, a "Story 3" heading.
MARKUP = re.compile(r"(?m)^[^A-Za-z0-9\n]+$|\*\*|^(Story|Title)\b[^.!?\n]*$")


def normalise(story):
    """ASCII quotes and dashes, tidy spaces and paragraph breaks. None if another non-ASCII character is left."""
    text = story.translate(ASCII).replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    if OTHER.search(text):
        return None
    text = re.sub(r" +", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return None if MARKUP.search(text) else text


# ---- sentences --------------------------------------------------------------------------------------------------

END_MARK = re.compile(r"[.!?]+[\"')\]]*")
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "mt", "capt"}


def sentence_ends(text):
    """Character offsets where sentences end: after . ! or ? (and any closing quote), when the next word starts a
    new sentence (a capital, a digit, a quotation mark or a new line) or the text ends. "Mr." does not end one."""
    ends = []
    for m in END_MARK.finditer(text):
        after = text[m.end():m.end() + 2]
        if after and not after[0].isspace():
            continue                                          # "3.5", "...and" : not an end
        nxt = after[1:2] if after[:1] == " " else after[:1]
        if after[:1] == " " and not (nxt.isupper() or nxt.isdigit() or nxt in "\"'("):
            continue                                          # '"Look!" she said.' : the sentence goes on
        word = re.search(r"[A-Za-z]+$", text[max(0, m.start() - 8):m.start()])    # the word just before "."
        if m.group(0) == "." and word and word.group(0).lower() in ABBREVIATIONS:
            continue
        ends.append(m.end())
    if not ends or ends[-1] != len(text):
        ends.append(len(text))
    return ends


WORD = re.compile(r"[A-Za-z0-9']+")
LAST_WORD = re.compile(r"([A-Za-z]+(?:'[A-Za-z]+)?)[^A-Za-z]*$")
NEGATION = re.compile(r"\b(no|not|never|nobody|nothing|none|neither|nor|without|cannot)\b|n't\b", re.I)

# The guest needs an article, "one", or an owner in front of it, at most four words back, with nothing but describing
# words between: "a star", "the tall old oak tree", "Mia's hat", "her little red hat".
DETERMINERS = {"a", "an", "the", "this", "that", "one", "my", "your", "his", "her", "its", "our", "their",
               "another", "each", "every", "same"}
# Words that end the search: if one comes first, the guest is not the head of a noun phrase ("went to fish").
STOPS = {"to", "of", "for", "with", "and", "or", "but", "in", "on", "at", "by", "from", "into", "onto", "as", "than",
         "which", "who", "was", "were", "is", "are", "be", "been", "being", "had", "has", "have", "did", "do", "does",
         "will", "would", "could", "should", "can", "may", "might", "must", "he", "she", "they", "we", "i", "you", "it",
         "him", "them", "us", "me", "there", "then", "when", "where", "up", "down", "out", "off", "over", "like",
         "saw", "see", "found", "find", "made", "make", "got", "get", "went", "go", "became", "felt", "seemed",
         "some", "many", "few", "several", "all", "two", "three", "four", "five", "more", "lots", "plenty", "any"}

# Fixed phrases on the reject list, matched against the end of the sentence (lowercase, words only, the guest last).
# A guest here is a place, a body part in an idiom, a figure of speech or a person, not a thing that arrives.
OWNER = r"(the|her|his|my|your|their|our|its|\w+'s)"
FIXED = [
    r"\b(in|into|under|beneath|below|above|beyond|across|of|from|against|toward|towards|through|out) the (\w+ ){0,2}sun",
    rf"\b(behind|through|out|outside|inside|under|toward|towards|to|from|by|near|beside|past) {OWNER} ([\w']+ ){{0,2}}door",
    r"\bnext door", r"\bdoor to door", r"\bother fish",
    rf"\b(in|into|to|at|around|inside|outside|from|through|throughout|toward|towards|near|by|past|over|across|"
    rf"out of) {OWNER} ([\w']+ ){{0,2}}house",
    rf"\b(left|leave|leaves|leaving) {OWNER} ([\w']+ ){{0,2}}house", r"\bon the house",
    r"\b(i am|i'm|you are|you're|he is|he was|she is|she was|we are|we were|they are|they were|you were|be|become|became|becoming) (a|the|my|your|our) (\w+ )?star",
    r"\bguiding star", r"\b(rock|movie|film|pop|sea|tv) star",
    r"\b(is|was|were|are|be|been|became|become) the key",
    r"\bunder a cloud",
    r"\bpiece of cake", r"\bicing on the cake",
    r"\bwrong tree",
    r"\bdrop of a hat",
    r"\bkilled the cat",
    r"\bby the book", r"\bopen book", r"\bin my book",
    r"\bover the moon", r"\bblue moon", r"\b(every|each|next|last) (full |new )?moon",
    r"\bagainst the clock", r"\baround the clock", r"\bbeat the clock",
]
FIXED_END = re.compile(r"(?:" + "|".join(FIXED) + r")$")

# Comparisons: the guest is only what something is compared to, so there is nothing to draw ("as bright as the sun",
# "brighter than the sun", "wings like a butterfly", "like swimming in a rainbow", "as if she were a bird"). Matched on
# the end of the sentence in lowercase, with no punctuation between the comparison word and the guest, so "Just like
# that, she found a key." stays. After "as" and "than" only an article and describing words may come before the guest,
# so "She smiled as they crossed the bridge." stays. "I would like a cake" is a wish, not a comparison.
_DET = r"(?:a|an|the|any|all|every|this|that|my|your|his|her|its|our|their|[a-z]+'s)"
_SMALL = r"(?:" + "|".join(sorted(STOPS | DETERMINERS)) + r")"
_DESCRIBING = rf"(?!{_SMALL}\b)[a-z][a-z'-]*"                # a word that is not an article, pronoun, verb helper...
_NOT_A_WISH = "".join(rf"(?<!\b{w} )" for w in ("i", "you", "we", "they", "would", "to", "do", "did", "i'd", "we'd",
                                                "you'd", "they'd", "really", "also"))
COMPARISON = re.compile(
    rf"(?:\b{_NOT_A_WISH}like|\bas if|\bas though)(?: [a-z'-]+){{1,5}}$"       # like ... / as if ...
    rf"|\b(?:as|than)(?: {_DET})?(?: {_DESCRIBING}){{0,3}} [a-z]+$"            # as a cloud / than the sun
    rf"|\bshape of {_DET}(?: {_DESCRIBING}){{0,2}} [a-z]+$")                   # in the shape of a star

# Figures of speech with no thing in the scene: the colours of the rainbow, a part someone pretends to play, and a guest
# that an abstract idea "is" ("Curiosity was a bridge.", "Their friendship is a bridge."). Rare ones are left to the readers.
_ABSTRACT = (r"(?:[a-z]+(?:ness|ship|ity|tion|sion|ment|hood|dom)|hope|love|music|laughter|joy|courage|life|faith|"
             r"trust|knowledge|wisdom|imagination|curiosity|learning|teamwork|art|truth)")
FIGURE = re.compile(
    rf"\b(?:colou?rs?|shades?|hues?) of (?:a|the) rainbow$|\bend of every rainbow$"
    rf"|\bpretend(?:s|ed|ing)? to be {_DET}(?: {_DESCRIBING}){{0,2}} [a-z]+$"
    rf"|\b{_ABSTRACT} (?:is|was|became|becomes|is like|was like|felt like|seemed like) {_DET}(?: {_DESCRIBING}){{0,2}} [a-z]+$")


def sentence_tail(sentence):
    """The sentence in lowercase without its closing punctuation, at most its last 120 characters."""
    return re.sub(r"[^a-z']+$", "", sentence[-160:].lower())[-120:]


def words_before(sentence, n):
    """The last n words of a sentence, lowercase, as one string (punctuation removed, apostrophes kept)."""
    return " ".join(w.lower() for w in WORD.findall(sentence)[-n:])


def has_determiner(sentence):
    """True when the last word is the head of a noun phrase that starts with an article or an owner."""
    tokens = re.findall(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']", sentence)
    while tokens and not re.fullmatch(r"[A-Za-z0-9']+", tokens[-1]):
        tokens.pop()                                          # closing punctuation after the guest
    looked = 0
    for t in reversed(tokens[:-1]):
        if t in (",", "-"):
            continue                                          # "a big, shiny star"
        if not re.fullmatch(r"[A-Za-z0-9']+", t):
            return False                                      # a quote, colon or dash ends the phrase
        w = t.lower()
        if w in DETERMINERS or (w.endswith("'s") and t[0].isupper()):
            return True                                       # "a", "her", "Mia's"
        if w in STOPS:
            return False
        looked += 1
        if looked == 4:
            return False
    return False


def candidates(text, guests=GUESTS):
    """Every sentence that ends on a guest, in story order, each with its reject reason (None if acceptable)."""
    guests = set(guests)
    out, start, n_words = [], 0, 0
    for number, end in enumerate(sentence_ends(text), 1):
        sentence = text[start:end]
        n_words += len(WORD.findall(sentence))
        m = LAST_WORD.search(sentence)
        guest = m.group(1) if m else None
        if guest in guests:
            before = text[:start] + sentence[:m.start(1)]
            first = not re.search(rf"\b{guest}(s|es)?\b", before, re.I)
            out.append({"end": end, "guest": guest, "sentences": number, "words": n_words,
                        "first_mention": first, "reject": reject_reason(text[:end], sentence)})
        start = end
    return out


def reject_reason(scene, sentence):
    """None if the cut is acceptable, otherwise a short reason."""
    if NEGATION.search(sentence):
        return "negated"
    if sentence.rstrip("\"')] ").endswith("?"):
        return "question"
    if scene.count('"') % 2:
        return "open quote"
    if FIXED_END.search(words_before(sentence, 8)):
        return "fixed phrase"
    tail = sentence_tail(sentence)
    if COMPARISON.search(tail):
        return "comparison"
    if FIGURE.search(tail):
        return "figure of speech"
    if not has_determiner(sentence):
        return "no article"
    return None


def cut(text, count_tokens, guests=GUESTS, max_tokens=MAX_SCENE_TOKENS):
    """The latest acceptable cut, as a dict with "scene", or None. count_tokens(scene) gives a scene's length;
    max_tokens is one number or a number for each guest."""
    for c in reversed(candidates(text, guests)):
        if c["reject"] or c["sentences"] < MIN_SENTENCES or c["words"] < MIN_WORDS:
            continue
        scene = text[:c["end"]]
        n = count_tokens(scene)
        if n <= (max_tokens[c["guest"]] if isinstance(max_tokens, dict) else max_tokens):
            return {**c, "scene": scene, "tokens": n}
    return None


if __name__ == "__main__":
    import random
    import sys
    import pyarrow.parquet as pq
    path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
    stories = [s for b in pq.ParquetFile(path).iter_batches(columns=["story"]) for s in b.column(0).to_pylist()]
    random.Random(0).shuffle(stories)
    shown = 0
    for story in stories:
        text = normalise(story)
        c = text and cut(text, lambda s: len(s) // 4)
        if c:
            tail = c["scene"][-220:].replace("\n", " / ")
            print(f"[{c['guest']}{' first' if c['first_mention'] else ''}] ...{tail}\n")
            shown += 1
            if shown == n:
                break
