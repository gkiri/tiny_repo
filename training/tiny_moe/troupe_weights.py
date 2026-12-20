"""Troupe's trained weights for the course's notebooks: where they are and, in Google Colab, the download.

The file is not in git (86 MB). It is one asset of a release of the course's public labs repository,
gkiri/tiny_repo, and weights-release.json beside this file names it: its release, name, size, sha256 (a
fingerprint of its bytes) and URL. Every notebook's Setup calls find_weights(ROOT, COLAB):
  - the weights are the file TINY_MOE_WEIGHTS names, if you set it, else the repository's own copy (the
    record's saveAs, training/tiny_moe/weights/troupe-final.pt, outside git);
  - in Google Colab, when that file is not there yet, it is downloaded once from the release and kept only
    if its sha256 is the recorded one. If the download fails (no network, or no such release yet), the Setup
    says so in one sentence and goes on with Troupe's untrained start, as it does without weights elsewhere;
  - outside Colab nothing is downloaded.
The tests: content/courses/tiny-moe/notebooks/test_setup_weights.py.
"""
import hashlib
import http.client
import json
import os
import shutil
import urllib.request

RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights-release.json")


def sha256(path):
    """The file's sha256, read 1 MB at a time (the weights are 86 MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        piece = f.read(1 << 20)
        while piece:
            digest.update(piece)
            piece = f.read(1 << 20)
    return digest.hexdigest()


def fetch(url, path, sha):
    """Downloads url to path and keeps the file only if its sha256 is `sha`. True if path now holds those bytes; else it
    says why in one sentence, leaves nothing at path and returns False."""
    part = path + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as answer, open(part, "wb") as out:
            shutil.copyfileobj(answer, out)
    except (OSError, ValueError, http.client.HTTPException):   # no network, no such release yet, a cut-off download
        if os.path.exists(part):
            os.remove(part)
        print("Troupe's trained weights could not be fetched from the course's labs repository.")
        return False
    if sha256(part) != sha:
        os.remove(part)
        print("The fetched file is not Troupe's trained weights (its sha256 differs), so it was deleted.")
        return False
    os.replace(part, path)
    return True


def find_weights(root, colab):
    """Where Troupe's trained weights are: TINY_MOE_WEIGHTS if you set it, else the repository's own copy below
    `root`. In Google Colab (`colab`) a missing file is downloaded there first. The path comes back even when no
    file is there: the Setup then uses Troupe's untrained start."""
    record = json.load(open(RECORD, encoding="utf8"))
    path = os.environ.get("TINY_MOE_WEIGHTS") or os.path.join(root, *record["saveAs"].split("/"))
    if colab and not os.path.exists(path):
        print("Fetching Troupe's trained weights from the course's labs repository, once for this Colab session.")
        fetch(record["url"], path, record["sha256"])
    return path
