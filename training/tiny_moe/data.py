"""The data build (SPEC section 3): from three open datasets to the packed rows the models train on.

    1 download   SimpleStories (train and test parquet), IrishMAN (train and validation json), Quick, Draw! (one file a guest)
    2 stories    normalise, remove exact duplicates, split by a hash of the story, count units on training stories
    3 merges     learn the 3,992 merges from the training stories' unit counts (alphabet.py)
    4 doodles    keep recognised drawings of 8 to 160 characters, split by key_id (doodles.py)
    5 tunes      clean, split by family, find the exact transpositions (tunes.py)
    6 cuts       cut every story after its latest acceptable guest sentence that fits (scenes.py), leaving room for
                 at least a quarter of the guest's training doodles
    7 pair       balance the guests within the exposure limits; pair each scene with a doodle that fits; tune copies
    8 pack       pack whole documents into rows of 512, shuffle once, write the .npy files
    9 extras     probe_pack.json, 500 held-out examples of each craft, meta.json with every count and sha256

Each stage writes its results into OUT and a note in OUT/stages/, so a second run picks up where the first stopped.
Everything random comes from one seed. Splits come from sha256 hashes and do not depend on the seed.

    python3 data.py --out DIR            # the full build: about 1 hour on 4 CPUs, 32 GB, no GPU
    python3 data.py --out DIR --smoke    # the same path on a few thousand stories and a few hundred drawings a guest
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import alphabet  # noqa: E402
import doodles  # noqa: E402
import scenes  # noqa: E402
import tunes  # noqa: E402

STORIES = {"repo": "SimpleStories/SimpleStories", "revision": "e63b8adc3b1a1bdc7cac5b500d150b71346b0628",
           "files": ["data/test-00000-of-00001.parquet"] + [f"data/train-0000{i}-of-00007.parquet" for i in range(7)]}
TUNES = {"repo": "sander-wood/irishman", "revision": "30902e69ca45266207f8466e0d04e4bc742c5604",
         "files": ["train.json", "validation.json"]}
HUB = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}"
QUICKDRAW = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"

ROW = 512
SCENE, DRAW, TUNE = 1, 2, 3                                   # the craft numbers in {split}.craft.npy
SPLITS = ("train", "val", "test")
SCENE_EXPOSURE, TUNE_EXPOSURE = 3, 3
ALONE_EVERY = 10                                              # one doodle in ten appears alone

T0 = time.time()
LAST_SAY = [time.time()]
STAGE = ["start"]                                             # what the build is doing now, for the heartbeat


def say(*parts):
    LAST_SAY[0] = time.time()
    print(f"[{time.time() - T0:7.0f}s]", *parts, flush=True)


def heartbeat():
    """Print at least once a minute, even inside a long step (started once)."""
    def beat():
        while True:
            time.sleep(15)
            if time.time() - LAST_SAY[0] > 55:
                say(f"  ... still working on {STAGE[0]}")
    if not any(t.name == "heartbeat" for t in threading.enumerate()):
        threading.Thread(target=beat, daemon=True, name="heartbeat").start()


# ---- small helpers -------------------------------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bucket(key):
    """A number from 0 to 999 fixed by the key's sha256: the same key always lands in the same split."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1000


def split_of(key):
    """1% validation, 1% test, the rest training."""
    b = bucket(key)
    return "val" if b < 10 else "test" if b < 20 else "train"


def doodle_split_of(key_id):
    """Doodles also keep 5% apart for the drawing judge, which must never see a drawing the model trains on."""
    b = bucket(key_id)
    return "val" if b < 10 else "test" if b < 20 else "judge" if b < 70 else "train"


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or os.environ.get("MOE_COMMIT", "unknown")
    except Exception:
        return os.environ.get("MOE_COMMIT", "unknown")


def open_url(url, tries=5):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tiny-moe-data"}),
                                          timeout=120)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def fetch(url, path, max_lines=None):
    """Download url to path (atomically); with max_lines, stream only the first lines and stop."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with open_url(url) as response, open(part, "wb") as out:
        if max_lines is None:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        else:
            for _ in range(max_lines):
                line = response.readline()
                if not line:
                    break
                out.write(line)
    part.replace(path)
    return path


def fetch_quickdraw_head(name, folder, lines):
    """The first `lines` lines of one Quick, Draw! file (the pilot judge needs no more)."""
    return fetch(QUICKDRAW.format(name), Path(folder) / f"{name}.head{lines}.ndjson", lines)


def write_jsonl(path, rows):
    with gzip.open(path, "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def quantiles(values):
    if len(values) == 0:
        return {}
    v = np.sort(np.asarray(values))
    return {f"p{q}": int(v[min(len(v) - 1, int(q / 100 * len(v)))]) for q in (5, 50, 90, 95, 99)} | {"max": int(v[-1]),
                                                                                                     "mean": round(float(v.mean()), 1)}


class Build:
    """One build in one folder. Each stage method reads what the earlier stages wrote."""

    def __init__(self, args):
        self.a = args
        self.out = Path(args.out)
        self.cache = Path(args.cache)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "stages").mkdir(exist_ok=True)
        self.guests = list(scenes.GUESTS)

    def rng(self, stage):
        return np.random.default_rng([self.a.seed, stage])

    def run(self, name, fn):
        note = self.out / "stages" / f"{name}.json"
        if note.exists():
            say(f"{name}: done before, skipped")
            return json.loads(note.read_text())
        STAGE[0] = name
        started = time.time()
        say(f"{name}: start")
        result = fn()
        result["seconds"] = round(time.time() - started)
        note.write_text(json.dumps(result, indent=1) + "\n")
        say(f"{name}: done in {result['seconds']}s")
        return result

    # ---- 1 download ------------------------------------------------------------------------------------------------
    def download(self):
        files = {}
        story_files = STORIES["files"][:1] if self.a.smoke else STORIES["files"]
        for f in story_files:
            path = fetch(HUB.format(**STORIES, file=f), self.cache / "simplestories" / Path(f).name)
            files[f"stories/{f}"] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        for f in TUNES["files"]:
            path = fetch(HUB.format(**TUNES, file=f), self.cache / "irishman" / f)
            files[f"tunes/{f}"] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        for g in self.guests:
            name = g                                          # every guest is a Quick, Draw! category of that name
            lines = self.a.smoke_drawings if self.a.smoke else None
            path = fetch(QUICKDRAW.format(name), self.quickdraw_path(g), lines)
            files[f"doodles/{name}"] = {"sha256": sha256(path), "bytes": path.stat().st_size, "lines": lines}
            say(f"  downloaded {name}")
        return {"files": files}

    def story_paths(self):
        files = STORIES["files"][:1] if self.a.smoke else STORIES["files"]
        return [self.cache / "simplestories" / Path(f).name for f in files]

    def quickdraw_path(self, g):
        head = f".head{self.a.smoke_drawings}" if self.a.smoke else ""      # a smoke run reads only the first lines
        return self.cache / "quickdraw" / f"{g}{head}.ndjson"

    # ---- 2 stories ------------------------------------------------------------------------------------------------
    def stories(self):
        import pyarrow.parquet as pq
        seen, units = set(), collections.Counter()
        count = collections.Counter()
        outs = {s: gzip.open(self.out / f"stories_{s}.jsonl.gz", "wt") for s in SPLITS}
        for path in self.story_paths():
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["story"]):
                for story in batch.column(0).to_pylist():
                    if self.a.smoke and count["read"] >= self.a.smoke_stories:
                        break
                    count["read"] += 1
                    text = scenes.normalise(story or "")
                    if not text:
                        count["dropped: non-ASCII, stray markup or empty"] += 1
                        continue
                    digest = hashlib.sha256(text.encode()).digest()
                    if digest in seen:
                        count["dropped: exact duplicate"] += 1
                        continue
                    seen.add(digest)
                    split = split_of(text)
                    count[f"stories {split}"] += 1
                    if split == "train":
                        units.update(alphabet.split_units(text))
                    found = scenes.candidates(text, self.guests)
                    for c in found:
                        count[f"candidates {split}: {c['reject'] or 'accepted'}"] += 1
                    usable = [c for c in found if not c["reject"]
                              and c["sentences"] >= scenes.MIN_SENTENCES and c["words"] >= scenes.MIN_WORDS]
                    if usable:
                        count[f"with a candidate {split}"] += 1
                        outs[split].write(json.dumps({"id": digest.hex()[:16], "text": text}) + "\n")
                if count["read"] % 100_000 < 4096:
                    say(f"  {count['read']:,} stories read, {len(units):,} distinct units")
        for f in outs.values():
            f.close()
        (self.out / "units_train.json").write_text(json.dumps(units.most_common()))
        return {"counts": dict(count), "distinct_units": len(units), "units": sum(units.values())}

    # ---- 3 merges --------------------------------------------------------------------------------------------------
    def merges(self):
        units = collections.Counter(dict(json.loads((self.out / "units_train.json").read_text())))
        merges = alphabet.learn_merges(units, say=say)
        abc = alphabet.Alphabet(merges)
        abc.save(self.out)
        return {"merges": len(merges), "vocab": len(abc.tokens)}

    # ---- 4 cuts ----------------------------------------------------------------------------------------------------
    def scene_limits(self):
        """The longest scene for each guest: 512 - 3 - the length that a quarter of its training doodles fit within."""
        limits = {}
        for g in self.guests:
            lengths = sorted(len(r) for r in (self.out / "doodles" / f"train.{g}.txt").read_text().split("\n") if r)
            room = lengths[len(lengths) // 4] if lengths else scenes.MAX_DOODLE
            limits[g] = scenes.DOC_TOKENS - 3 - room
        return limits

    def cuts(self):
        abc = alphabet.Alphabet.load(self.out)
        limits = self.scene_limits()
        stats = {"scene_limits": limits}
        for split in SPLITS:
            tokens, offsets, guests, first = [], [0], [], []
            rows = []
            count = collections.Counter()
            for story in read_jsonl(self.out / f"stories_{split}.jsonl.gz"):
                ids_of = {}

                def count_tokens(scene):
                    ids_of[scene] = abc.encode_scene(scene)
                    return len(ids_of[scene])
                cands = [c for c in scenes.candidates(story["text"], self.guests) if not c["reject"]
                         and c["sentences"] >= scenes.MIN_SENTENCES and c["words"] >= scenes.MIN_WORDS]
                c = scenes.cut(story["text"], count_tokens, self.guests, limits)
                count["stories with a candidate"] += 1
                if c is None:
                    count["no candidate fits"] += 1
                    continue
                count["cut"] += 1
                count["latest candidate fits"] += c["end"] == cands[-1]["end"]
                count["fits any doodle (160)"] += c["tokens"] <= scenes.MAX_SCENE_TOKENS
                ids = ids_of[c["scene"]]
                tokens.append(np.asarray(ids, dtype=np.uint16))
                offsets.append(offsets[-1] + len(ids))
                guests.append(self.guests.index(c["guest"]))
                first.append(c["first_mention"])
                rows.append({"id": story["id"], "guest": c["guest"], "first_mention": c["first_mention"],
                             "sentences": c["sentences"], "words": c["words"], "tokens": len(ids), "scene": c["scene"]})
            np.save(self.out / f"scenes_{split}.tokens.npy", np.concatenate(tokens) if tokens else np.zeros(0, np.uint16))
            np.save(self.out / f"scenes_{split}.offsets.npy", np.asarray(offsets, dtype=np.int64))
            np.save(self.out / f"scenes_{split}.guest.npy", np.asarray(guests, dtype=np.int16))
            np.save(self.out / f"scenes_{split}.first.npy", np.asarray(first, dtype=bool))
            write_jsonl(self.out / f"scenes_{split}.jsonl.gz", rows)
            lengths = np.diff(offsets)
            stats[split] = {**count, "per_guest": {g: int((np.asarray(guests) == i).sum()) for i, g in enumerate(self.guests)},
                            "first_mention": int(np.sum(first)), "scene_tokens": quantiles(lengths),
                            "scene_words": quantiles([r["words"] for r in rows])}
            say(f"  {split}: {count['cut']:,} scenes")
        return stats

    # ---- 5 doodles -------------------------------------------------------------------------------------------------
    def doodles(self):
        folder = self.out / "doodles"
        folder.mkdir(exist_ok=True)
        stats = {}
        for g in self.guests:
            parts = {s: [] for s in ("train", "val", "test", "judge")}
            count = collections.Counter()
            with open(self.quickdraw_path(g)) as f:
                for line in f:
                    record = json.loads(line)
                    count["drawings"] += 1
                    if not record.get("recognized"):
                        continue
                    count["recognised"] += 1
                    text = doodles.to_string(record["drawing"])
                    if not doodles.MIN_LENGTH <= len(text) <= doodles.MAX_LENGTH:
                        continue
                    parts[doodle_split_of(record["key_id"])].append(text)
            for s, rows in parts.items():
                (folder / f"{s}.{g}.txt").write_text("\n".join(rows) + "\n")
                count[s] = len(rows)
            count["kept"] = sum(len(r) for r in parts.values())
            lengths = [len(t) for t in parts["train"]]
            stats[g] = {**count, "length": quantiles(lengths)}
            say(f"  {g}: {count['kept']:,} doodles kept of {count['drawings']:,}")
        return stats

    # ---- 6 tunes ---------------------------------------------------------------------------------------------------
    def tunes(self):
        why, rows, families = collections.Counter(), {s: [] for s in SPLITS}, {s: set() for s in SPLITS}
        read = 0
        for f in TUNES["files"]:
            data = json.loads((self.cache / "irishman" / f).read_text())
            if self.a.smoke:
                data = data[: self.a.smoke_tunes]
            for row in data:
                read += 1
                tune, reason = tunes.clean(row["abc notation"])
                if tune is None:
                    why[reason] += 1
                    continue
                metre, key, body = tune
                fam = tunes.family(body)
                split = split_of("family " + fam)
                families[split].add(fam)
                if not tunes.fits(metre, key, body):
                    why["longer than 512 tokens"] += 1
                    continue
                rows[split].append({"metre": metre, "key": key, "body": body, "family": fam,
                                    "transposable": not tunes.has_accidentals(body)})
        stats = {"read": read, "dropped": dict(why), "families": {s: len(v) for s, v in families.items()}}
        for split in SPLITS:
            write_jsonl(self.out / f"tunes_{split}.jsonl.gz", rows[split])
            lengths = [len(tunes.document(r["metre"], r["key"], r["body"])) + 2 for r in rows[split]]
            checks = [tunes.check_bars(r["metre"], r["body"]) for r in rows[split]] if split != "train" else []
            stats[split] = {"tunes": len(rows[split]), "transposable": sum(r["transposable"] for r in rows[split]),
                            "doc_tokens": quantiles(lengths)}
            if checks:
                stats[split]["bar_check_pass"] = round(sum(c["ok"] for c in checks) / max(1, len(checks)), 4)
                inner = sum(c["inner"] for c in checks)
                stats[split]["inner_bars_good"] = round(sum(c["good"] for c in checks) / max(1, inner), 4)
        cleaned = sum(len(r) for r in rows.values()) + why["longer than 512 tokens"]
        stats["kept_share_of_read"] = round(sum(len(r) for r in rows.values()) / max(1, read), 4)
        stats["fit_share_of_cleaned"] = round(1 - why["longer than 512 tokens"] / max(1, cleaned), 4)
        say(f"  tunes: {sum(len(r) for r in rows.values()):,} kept of {read:,}")
        return stats

    # ---- 7 pair ----------------------------------------------------------------------------------------------------
    def load_doodles(self, split):
        return {g: [r for r in (self.out / "doodles" / f"{split}.{g}.txt").read_text().split("\n") if r]
                for g in self.guests}

    def pair(self):
        stats = {}
        for split in SPLITS:
            stats[split] = self.pair_split(split)
        return stats

    def pair_split(self, split):
        """Choose every document of a split as (kind, a, b): kind 0 scene+doodle, 1 doodle alone, 2 tune."""
        rng = self.rng(7 + SPLITS.index(split))
        guest_of = np.load(self.out / f"scenes_{split}.guest.npy")
        offsets = np.load(self.out / f"scenes_{split}.offsets.npy")
        scene_len = np.diff(offsets)
        drawings = self.load_doodles(split)
        tune_rows = list(read_jsonl(self.out / f"tunes_{split}.jsonl.gz"))
        train = split == "train"

        # Tunes: every tune once; in training, transposed copies (or repeats) up to 3 times, at most tune_cap tokens.
        tune_docs = [(i, tunes.document(r["metre"], r["key"], r["body"])) for i, r in enumerate(tune_rows)]
        size = lambda doc: len(doc[1]) + 2                    # <tune> text <end>
        skipped = 0
        if train:
            cap = self.a.tune_cap
            tune_docs = [tune_docs[i] for i in rng.permutation(len(tune_docs))]
            total = sum(map(size, tune_docs))
            if total > cap:                                   # more tunes than room: a random subset, each once
                keep = np.cumsum([size(d) for d in tune_docs]) <= cap
                tune_docs = [d for d, k in zip(tune_docs, keep) if k]
                total = sum(map(size, tune_docs))
            moved, repeats = [], []
            for i, r in enumerate(tune_rows):
                if r["transposable"]:
                    options = tunes.transpositions(r["key"])
                    picks = rng.choice(len(options), size=min(TUNE_EXPOSURE - 1, len(options)), replace=False)
                    for n, p in enumerate(picks):
                        steps, key = options[p]
                        text = tunes.document(r["metre"], key, tunes.transpose(r["body"], steps))
                        if len(text) + 2 <= ROW:              # octave marks can make a moved copy longer
                            moved.append((n, i, text))
                        else:
                            skipped += 1
                else:
                    text = tunes.document(r["metre"], r["key"], r["body"])
                    repeats += [(n, i, text) for n in range(TUNE_EXPOSURE - 1)]
            extra = []
            for pool in (moved, repeats):                     # transposed copies first, then plain repeats
                for n in range(TUNE_EXPOSURE - 1):            # second appearances before third ones
                    part = [d[1:] for d in pool if d[0] == n]
                    extra += [part[j] for j in rng.permutation(len(part))]
            if total < cap and len(tune_docs) == len(tune_rows):
                for d in extra:
                    if total + size(d) > cap:
                        break
                    tune_docs.append(d)
                    total += size(d)

        # Scenes and doodles: n_g scene documents per guest, balanced as far as the exposure limits allow.
        n_scenes = {g: int((guest_of == k).sum()) for k, g in enumerate(self.guests)}
        if train:
            room = self.a.tokens - sum(map(size, tune_docs))
            mean_scene = {g: float(scene_len[guest_of == k].mean()) if n_scenes[g] else 0.0 for k, g in enumerate(self.guests)}
            mean_draw = {g: float(np.mean([len(s) for s in drawings[g]])) if drawings[g] else 0.0 for g in self.guests}
            limit = {g: min(SCENE_EXPOSURE * n_scenes[g], len(drawings[g]) * (ALONE_EVERY - 1) // ALONE_EVERY)
                     for g in self.guests}

            def tokens_for(t):                                # the stream's scene and doodle tokens if each guest has t
                total = 0.0
                for g in self.guests:
                    n = min(t, limit[g])
                    total += n * (mean_scene[g] + mean_draw[g] + 3) + (n / (ALONE_EVERY - 1)) * (mean_draw[g] + 2)
                return total
            lo, hi = 0, max(limit.values())
            while lo < hi:                                    # the largest equal share that fits the room
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if tokens_for(mid) <= room else (lo, mid - 1)
            target = {g: min(lo, limit[g]) for g in self.guests}
        else:
            target = {g: min(n_scenes[g], len(drawings[g]) * (ALONE_EVERY - 1) // ALONE_EVERY) for g in self.guests}

        docs = []                                             # (kind, a, b) with kind 0 scene, 1 alone, 2 tune
        doodle_bank, exposure = [], collections.Counter()
        per_guest = {}
        for k, g in enumerate(self.guests):
            mine = np.flatnonzero(guest_of == k)
            n = target[g]
            uses = []                                         # whole shuffled passes, then part of one more
            while len(uses) < n:
                uses += list(mine[rng.permutation(len(mine))][: n - len(uses)])
            rooms = [ROW - 3 - int(scene_len[s]) for s in uses]
            chosen, left = pair_doodles(rooms, [len(d) for d in drawings[g]], rng)
            kept = 0
            for s, j in zip(uses, chosen):
                if j < 0:
                    continue                                  # no doodle short enough was left (rare)
                docs.append((0, int(s), len(doodle_bank)))
                doodle_bank.append(drawings[g][j])
                exposure[int(s)] += 1
                kept += 1
            alone = left[: kept // (ALONE_EVERY - 1)]
            for j in alone:
                docs.append((1, 0, len(doodle_bank)))
                doodle_bank.append(drawings[g][j])
            per_guest[g] = {"scenes": int(len(mine)), "scene_docs": kept, "alone_docs": len(alone),
                            "doodles": len(drawings[g]), "unpaired": n - kept}
        exposure = collections.Counter(exposure.values())
        tune_bank = []
        for i, text in tune_docs:
            docs.append((2, len(tune_bank), 0))
            tune_bank.append(text)
        tune_exposure = collections.Counter(collections.Counter(d[0] for d in tune_docs).values())
        (self.out / f"pairs_{split}.json").write_text(json.dumps({"docs": docs, "doodles": doodle_bank, "tunes": tune_bank}))
        return {"docs": {"scene": sum(d[0] == 0 for d in docs), "alone": sum(d[0] == 1 for d in docs),
                         "tune": sum(d[0] == 2 for d in docs)},
                "per_guest": per_guest, "equal_share": int(lo) if train else None,
                "scene_exposure": {str(k): v for k, v in sorted(exposure.items())},
                "tune_exposure": {str(k): v for k, v in sorted(tune_exposure.items())},
                "tune_tokens": sum(map(size, tune_docs)), "tune_copies_too_long": skipped,
                "tune_copies_transposed": sum(1 for i, text in tune_docs
                                              if text != tunes.document(tune_rows[i]["metre"], tune_rows[i]["key"], tune_rows[i]["body"]))}

    # ---- 8 pack ----------------------------------------------------------------------------------------------------
    def pack(self):
        stats = {}
        for split in SPLITS:
            stats[split] = self.pack_split(split)
        return stats

    def pack_split(self, split):
        rng = self.rng(20 + SPLITS.index(split))
        pairs = json.loads((self.out / f"pairs_{split}.json").read_text())
        docs, bank_d, bank_t = pairs["docs"], pairs["doodles"], pairs["tunes"]
        scene_tokens = np.load(self.out / f"scenes_{split}.tokens.npy")
        offsets = np.load(self.out / f"scenes_{split}.offsets.npy")

        def build(doc):
            """One document's token ids and crafts."""
            kind, a, b = doc
            if kind == 0:
                text = scene_tokens[offsets[a]:offsets[a + 1]]
                draw = alphabet.encode_chars(bank_d[b])
                ids = np.concatenate([[alphabet.SCENE], text, [alphabet.DRAW], draw, [alphabet.END]])
                craft = np.full(len(ids), DRAW, np.uint8)
                craft[:len(text) + 1] = SCENE
            elif kind == 1:
                ids = np.asarray([alphabet.DRAW] + alphabet.encode_chars(bank_d[b]) + [alphabet.END])
                craft = np.full(len(ids), DRAW, np.uint8)
            else:
                ids = np.asarray([alphabet.TUNE] + alphabet.encode_chars(bank_t[a]) + [alphabet.END])
                craft = np.full(len(ids), TUNE, np.uint8)
            return ids.astype(np.uint16), craft

        def length(doc):
            kind, a, b = doc
            if kind == 0:
                return int(offsets[a + 1] - offsets[a]) + len(bank_d[b]) + 3
            return len(bank_d[b]) + 2 if kind == 1 else len(bank_t[a]) + 2
        lengths = np.array([length(d) for d in docs], dtype=np.int64)
        if len(lengths) and lengths.max() > ROW:
            raise ValueError("a document is longer than a row")
        rows = pack_rows(lengths)
        rows = [rows[i] for i in rng.permutation(len(rows))]
        for r in rows:
            rng.shuffle(r)
        n = len(rows)
        arrays = {name: np.lib.format.open_memmap(self.out / f"{split}.{name}.npy", mode="w+", dtype=dtype, shape=(n, ROW))
                  for name, dtype in (("tokens", np.uint16), ("doc", np.uint8), ("craft", np.uint8))}
        for i, r in enumerate(rows):
            at = 0
            for number, d in enumerate(r, 1):
                ids, craft = build(docs[d])
                arrays["tokens"][i, at:at + len(ids)] = ids
                arrays["doc"][i, at:at + len(ids)] = number
                arrays["craft"][i, at:at + len(ids)] = craft
                at += len(ids)
            if i and i % 200_000 == 0:
                say(f"  {split}: {i:,} of {n:,} rows written")
        for a in arrays.values():
            a.flush()
        craft = arrays["craft"]
        counts = np.bincount(np.asarray(craft).ravel(), minlength=4) if n else np.zeros(4, int)
        kinds = np.array([d[0] for d in docs])
        return {"rows": n, "documents": len(docs), "real_tokens": int(counts[1:].sum()),
                "padding_share": round(float(counts[0] / max(1, n * ROW)), 5),
                "tokens_by_craft": {"scene": int(counts[1]), "draw": int(counts[2]), "tune": int(counts[3])},
                "lengths": {k: quantiles(lengths[kinds == i]) for i, k in enumerate(("scene_doc", "alone_doc", "tune_doc"))},
                "max_documents_in_a_row": max((len(r) for r in rows), default=0)}

    # ---- 9 extras --------------------------------------------------------------------------------------------------
    def extras(self):
        rng = self.rng(30)
        val = list(read_jsonl(self.out / "scenes_val.jsonl.gz"))
        probe = []
        for g in self.guests:
            mine = [r for r in val if r["guest"] == g]
            probe += [mine[i] for i in sorted(rng.choice(len(mine), size=min(10, len(mine)), replace=False))]
        (self.out / "probe_pack.json").write_text(json.dumps(
            {"what": "random validation cuts, 10 a guest, for the two readers (SPEC section 5, Scenes)",
             "accept_if": "setup, event, natural stopping point and a guest you could draw", "cuts": probe}, indent=1))
        test_scenes = list(read_jsonl(self.out / "scenes_test.jsonl.gz"))
        picks = rng.choice(len(test_scenes), size=min(500, len(test_scenes)), replace=False)
        write_plain(self.out / "heldout_scenes.jsonl", [{k: test_scenes[i][k] for k in ("guest", "first_mention", "scene")}
                                                        for i in sorted(picks)])
        test_doodles = [{"guest": g, "doodle": s} for g, rows in self.load_doodles("test").items() for s in rows]
        picks = rng.choice(len(test_doodles), size=min(500, len(test_doodles)), replace=False)
        write_plain(self.out / "heldout_doodles.jsonl", [test_doodles[i] for i in sorted(picks)])
        test_tunes = list(read_jsonl(self.out / "tunes_test.jsonl.gz"))
        picks = rng.choice(len(test_tunes), size=min(500, len(test_tunes)), replace=False)
        write_plain(self.out / "heldout_tunes.jsonl", [{"tune": tunes.document(test_tunes[i]["metre"], test_tunes[i]["key"],
                                                                                test_tunes[i]["body"])} for i in sorted(picks)])
        return {"probe_cuts": len(probe), "heldout": {"scenes": len(test_scenes), "doodles": len(test_doodles),
                                                       "tunes": len(test_tunes)}}

    def meta(self, results):
        files = {}
        for path in sorted(self.out.rglob("*")):
            if path.is_file() and path.name != "meta.json" and "stages" not in path.parts:
                files[str(path.relative_to(self.out))] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        meta = {"spec": "docs/track1/tiny-moe/SPEC.md v1 (sections 2, 3)", "commit": git_commit(), "seed": self.a.seed,
                "smoke": self.a.smoke, "guests": self.guests, "candidates": scenes.CANDIDATES, "dropped": scenes.DROPPED,
                "sources": {"scenes": STORIES, "tunes": TUNES, "doodles": {"url": QUICKDRAW, "licence": "CC BY 4.0"}},
                "stream_target_tokens": self.a.tokens, "tune_cap_tokens": self.a.tune_cap,
                "rules": {"max_scene_tokens": scenes.MAX_SCENE_TOKENS, "min_sentences": scenes.MIN_SENTENCES,
                          "min_words": scenes.MIN_WORDS, "doodle_chars": [doodles.MIN_LENGTH, doodles.MAX_LENGTH],
                          "scene_exposure": SCENE_EXPOSURE, "tune_exposure": TUNE_EXPOSURE, "alone_every": ALONE_EVERY,
                          "splits": "sha256 bucket of 1000: <10 val, <20 test; doodles also <70 judge"},
                "stages": results, "files": files,
                "environment": environment(),
                "seconds": round(time.time() - T0)}
        (self.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        return meta


def environment():
    """Library versions and the machine, for every record."""
    import pyarrow
    import PIL
    env = {"python": platform.python_version(), "numpy": np.__version__, "pyarrow": pyarrow.__version__,
           "pillow": PIL.__version__, "platform": platform.platform(), "cpus": os.cpu_count(),
           "card": "Kaggle CPU session" if os.path.isdir("/kaggle/working") else "local CPU"}
    try:
        import torch
        env["torch"] = torch.__version__
    except ImportError:
        pass
    return env


def write_plain(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def pair_doodles(rooms, lengths, rng):
    """Give each scene use a different doodle that fits its room; return (doodle per use, the doodles left over).

    Uses with the least room choose first, each at random among the doodles that fit and are still free, so a long
    scene gets a short enough drawing and every other scene gets any drawing. -1 means nothing fitted."""
    by_length = np.argsort(np.asarray(lengths), kind="stable")
    free, j = [], 0
    chosen = np.full(len(rooms), -1, dtype=np.int64)
    for u in np.argsort(np.asarray(rooms), kind="stable"):
        while j < len(by_length) and lengths[by_length[j]] <= rooms[u]:
            free.append(int(by_length[j]))                    # this doodle now fits every later (roomier) use
            j += 1
        if free:
            k = int(rng.integers(len(free)))
            chosen[u] = free[k]
            free[k] = free[-1]
            free.pop()
    left = free + [int(d) for d in by_length[j:]]
    return chosen, [left[i] for i in rng.permutation(len(left))]


def pack_rows(lengths, row=ROW):
    """Best fit, longest first: put each document into the fullest row that still has room for it.

    Returns a list of rows, each a list of document numbers. Documents are never split."""
    rows, by_free = [], [[] for _ in range(row + 1)]          # by_free[f]: rows with exactly f places free
    for d in np.argsort(-lengths, kind="stable"):
        need = int(lengths[d])
        f = next((f for f in range(need, row) if by_free[f]), None)
        if f is None:
            rows.append([int(d)])
            r, left = len(rows) - 1, row - need
        else:
            r = by_free[f].pop()
            rows[r].append(int(d))
            left = f - need
        by_free[left].append(r)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default="/tmp/moe-download")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tokens", type=float, default=400e6, help="the training stream's size in real tokens")
    p.add_argument("--tune-cap", type=float, default=90e6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-stories", type=int, default=5000)
    p.add_argument("--smoke-drawings", type=int, default=400, help="lines read per Quick, Draw! file")
    p.add_argument("--smoke-tunes", type=int, default=1500, help="rows read per IrishMAN file")
    a = p.parse_args(argv)
    if a.smoke and a.tokens == 400e6:
        a.tokens, a.tune_cap = 1.2e6, 0.27e6
    a.tokens, a.tune_cap = int(a.tokens), int(a.tune_cap)
    b = Build(a)
    heartbeat()
    results = {}
    for name in ("download", "stories", "merges", "doodles", "tunes", "cuts", "pair", "pack", "extras"):
        results[name] = b.run(name, getattr(b, name))
    meta = b.meta(results)
    say(f"build done: {meta['stages']['pack']['train']['rows']:,} training rows")
    return meta


if __name__ == "__main__":
    main()
