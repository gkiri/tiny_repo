"""vlamodel.py - the trained Tiny VLA in the notebooks (lanes H and N): find a run's weights, prove they are the ones
the run recorded, load them.

The weights the notebooks use, each with the record that holds its sha256:
  flow_seed<k>      job p3, stage 3: trunk and flow head trained together, seeds 0, 1, 2 (SPEC ruling 7)
                    docs/track1/tiny-vla/runs/p3/SHA256SUMS, "stage3/flow_seed<k>/weights.pt"
  squared_seed<k>   job p4, stage 3: trunk and squared-error head trained together, seeds 0, 1, 2 (ruling 8)
                    docs/track1/tiny-vla/runs/p4/SHA256SUMS, "stage3/squared_seed<k>/weights.pt"
  stage2            job p3, stage 2: trunk seed 0 frozen, the four heads trained on it, one seed (ruling 7)
                    docs/track1/tiny-vla/runs/p3/SHA256SUMS, "stage2/weights.pt"
  trunk_seed0       job p2, the pointing trunk (the same bytes as trunks/small_seed0.pt)
                    docs/track1/tiny-vla/runs/p2/SHA256SUMS, "trunks/small_seed0/weights.pt"
A file is used only if its sha256 matches. Where it is looked for, in order:
  1. $TINY_VLA_WEIGHTS: a folder holding <name>.pt (or <name>/weights.pt);
  2. the weights folder beside the labs' root (weights_dir()): where a download puts its file;
  3. training/tiny_vla/jobs/p4/inputs/<name>.pt (trunks/small_seed0.pt for trunk_seed0), where the course keeps its copies;
  4. the run's own output folder, if $TINY_VLA_RUN_P3 or $TINY_VLA_RUN_P4 names one (read only).
If none has it, the file is downloaded from the labs' release tiny-vla-weights-v1 (or $TINY_VLA_WEIGHTS_URL, a base
address ending in /) into the weights folder, and its sha256 is checked before anything uses it.
"""
import hashlib
import json
import os
import re
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
RUNS = os.path.join(ROOT, "docs", "track1", "tiny-vla", "runs")
SUMS = os.path.join(RUNS, "p3", "SHA256SUMS")
# The run output folders on the course's rented server: optional, each named by its own environment variable
RUN_OUTPUT = {job: os.environ[f"TINY_VLA_RUN_{job.upper()}"] for job in ("p3", "p4") if os.environ.get(f"TINY_VLA_RUN_{job.upper()}")}
RELEASE_URL = os.environ.get("TINY_VLA_WEIGHTS_URL") or "https://github.com/gkiri/tiny_repo/releases/download/tiny-vla-weights-v1/"
if not RELEASE_URL.endswith("/"):
    RELEASE_URL += "/"


def where(name):
    """(job, the path inside the job's output) of a named set of weights."""
    if name == "stage2":
        return "p3", "stage2/weights.pt"
    if name == "trunk_seed0":
        return "p2", "trunks/small_seed0/weights.pt"
    match = re.fullmatch(r"(flow|squared)_seed([012])", name)
    if not match:
        raise KeyError(f"no recorded weights called {name!r}")
    return ("p3" if match[1] == "flow" else "p4"), f"stage3/{name}/weights.pt"


def recorded(name):
    """The sha256 the run recorded for these weights."""
    job, inside = where(name)
    for line in open(os.path.join(RUNS, job, "SHA256SUMS"), encoding="utf8"):
        digest, path = line.split()
        if path == inside:
            return digest
    raise KeyError(inside)


def recorded_sha256(seed):
    """The sha256 the run recorded for the final flow weights of this seed."""
    return recorded(f"flow_seed{seed}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def published(path, want):
    """The sha256 this file should have in the copy you are using. A record names a file by the sha256 it had when
    the course made it. In the public labs copy, the staging changes a few files' bytes (it drops a machine's home
    folder from a path, or replaces a rented server's folder name), so the file's own sha256 changes. The labs'
    MANIFEST.json, at the labs' root, keeps both: source_sha256 (the record's) and sha256 (the file as published).
    So: with no MANIFEST.json at the root (the course's own repository), return want. With one, return the published
    sha256 if the file's entry says its source_sha256 is want; otherwise return want, so a file that was changed by
    hand, or is not the record's, still fails the check."""
    manifest = os.path.join(ROOT, "MANIFEST.json")
    if not os.path.exists(manifest):
        return want
    with open(manifest, encoding="utf8") as f:
        entry = json.load(f)["files"].get(os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/"))
    if entry and entry.get("source_sha256") == want:
        return entry["sha256"]
    return want


def weights_dir():
    """The weights folder beside the labs' root: where a download puts its file."""
    return os.path.join(os.path.dirname(ROOT), "weights")


def path_of(name):
    """The file of these weights, checked against the run's record. Found on this computer, or else downloaded (fetch)."""
    job, inside = where(name)
    want = recorded(name)
    folder = os.environ.get("TINY_VLA_WEIGHTS", "")
    candidates = [os.path.join(folder, f"{name}.pt"), os.path.join(folder, name, "weights.pt")] if folder else []
    candidates += [os.path.join(weights_dir(), f"{name}.pt"),
                   os.path.join(ROOT, "training", "tiny_vla", "jobs", "p4", "inputs", f"{name}.pt")]
    if name == "trunk_seed0":
        candidates.append(os.path.join(ROOT, "training", "tiny_vla", "jobs", "p4", "inputs", "trunks", "small_seed0.pt"))
    if job in RUN_OUTPUT:
        candidates.append(os.path.join(RUN_OUTPUT[job], inside))
    for path in candidates:
        if os.path.exists(path):
            if sha256(path) != want:
                raise SystemExit(f"{path} is not the recorded file (sha256 should start {want[:12]})")
            if os.path.dirname(path) == weights_dir() and not os.environ.get("TINY_VLA_WEIGHTS"):
                os.environ["TINY_VLA_WEIGHTS"] = weights_dir()     # kept from an earlier download: the notebook's own
            return path                                            # lookups read this folder, as after a fresh one
    return fetch(name, want)


def fetch(name, want):
    """Download the file from the release into the weights folder, then check its sha256. A download that fails, or is
    not the recorded file, stops the notebook (a bad download is removed)."""
    folder = weights_dir()
    path, url = os.path.join(folder, f"{name}.pt"), RELEASE_URL + f"{name}.pt"
    os.makedirs(folder, exist_ok=True)
    print(f"downloading {name}.pt from the labs' release into {folder} (once; then it is kept)")
    try:
        urllib.request.urlretrieve(url, path + ".part")
    except Exception as err:      # no network, or the release has no such file
        if os.path.exists(path + ".part"):
            os.remove(path + ".part")
        raise SystemExit(f"This notebook needs {name}.pt (the course's trained weights, sha256 {want[:12]}...). It is not "
                         f"on this computer, and its download from {url} failed ({err}). Put the file in a folder and set "
                         "TINY_VLA_WEIGHTS to that folder, or connect to the internet and run Setup again.")
    os.replace(path + ".part", path)
    if sha256(path) != want:
        os.remove(path)
        raise SystemExit(f"{url} gave a file whose sha256 is not the recorded one (sha256 should start {want[:12]}); "
                         "the bad download was removed")
    os.environ["TINY_VLA_WEIGHTS"] = folder     # the notebook's own lookups read this folder from now on
    return path


def ensure(names):
    """Setup's step: each named file is on disk and checked (path_of), downloaded first when it is not there."""
    return [path_of(name) for name in names]


def weights_path(seed):
    """The final flow weights of this seed (kept for the notebooks written first)."""
    return path_of(f"flow_seed{seed}")


def policy(name, head=None):
    """A trained policy on the CPU, ready to plan, and its sha256. head: which of stage 2's four heads (l1, squared,
    tokens, flow); a stage 3 file holds one head, named in its name."""
    from training.tiny_vla.exam_run import load_policy
    head = head or name.split("_")[0]
    return load_policy(path_of(name), head, "cpu"), recorded(name)


def final_policy(seed=0):
    """The trained flow policy (trunk and flow head) of this seed, on the CPU, ready to plan; and its sha256."""
    return policy(f"flow_seed{seed}")
