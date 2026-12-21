"""fetch.py - step 0: download the published files at their pins and prove that what arrived is what was pinned
(CAPSTONE-21-DESIGN.md decision 1). The only step that talks to the Hub; it sends no token.

    TINY_VLA_EXAM=closed python training/tiny_vla/capstone/fetch.py        -> <area>/reports/pins_check.json

It refuses (exit 1) if: the installed lerobot is not the pinned code (version and the vla_utils.py fingerprint film 17
pinned); the Hub's main branch of the backbone has moved past its pin (smolvla_base's saved processor names the
backbone without a revision, so its tokenizer is read from main); or a downloaded weights file's sha256 differs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CAPSTONE_FETCH"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402  (sets the Hub cache and the no-token rule before huggingface_hub is imported)


def installed_lerobot():
    import importlib.metadata as md
    import json
    import lerobot
    dist = md.distribution("lerobot")
    direct = dist.read_text("direct_url.json")
    src = Path(lerobot.__file__).resolve().parent
    info = {"version": dist.version, "direct_url": json.loads(direct) if direct else None,
            "vla_utils_sha256": kit.sha256_file(src / "policies" / "common" / "vla_utils.py")}
    commit = ((info["direct_url"] or {}).get("vcs_info") or {}).get("commit_id")
    url = (info["direct_url"] or {}).get("url", "")
    if commit is None and url.startswith("file://"):           # the local install: a checkout at the pin
        import subprocess
        commit = subprocess.run(["git", "-C", url[7:], "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip() or None
    info["commit"] = commit
    return info


def main():
    from huggingface_hub import HfApi, snapshot_download
    problems = []
    lr = installed_lerobot()
    pin = kit.PINS["lerobot"]
    if lr["version"] != pin["version"] or lr["vla_utils_sha256"] != pin["vla_utils_sha256"] or lr["commit"] != pin["commit"]:
        problems.append(f"lerobot installed {lr['version']} at {lr['commit']} (vla_utils {lr['vla_utils_sha256'][:12]}), "
                        f"pinned {pin['version']} at {pin['commit']}")
    api = HfApi(token=False)
    report = {"lerobot": lr, "hub": {}}
    for which in ("policy", "vlm"):
        p = kit.PINS[which]
        main_sha = api.model_info(p["repo"], token=False).sha
        patterns = p.get("allow_patterns") or p.get("files")
        if which == "vlm":
            # the saved processor reads the tokenizer from main: main must be the pin, and must be in the cache
            if main_sha != p["revision"]:
                problems.append(f"{p['repo']}: the Hub's main is {main_sha}, pinned {p['revision']}")
            folder = Path(snapshot_download(p["repo"], revision="main", allow_patterns=patterns, token=False))
        else:
            folder = Path(snapshot_download(p["repo"], revision=p["revision"], allow_patterns=patterns, token=False))
        weights = folder / "model.safetensors"
        got = kit.sha256_file(weights)
        if got != p["model_safetensors_sha256"] or weights.stat().st_size != p["model_safetensors_bytes"]:
            problems.append(f"{p['repo']}: model.safetensors sha256 {got}, pinned {p['model_safetensors_sha256']}")
        report["hub"][which] = {"repo": p["repo"], "pinned_revision": p["revision"], "main_today": main_sha,
                                "folder": str(folder), "model_safetensors_sha256": got,
                                "model_safetensors_bytes": weights.stat().st_size,
                                "files": sorted(str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file())}
    report["problems"] = problems
    out = kit.write_json(kit.AREA / "reports" / "pins_check.json", report)
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"FAIL: the pins do not hold ({out})")
    print(f"pins hold: lerobot {lr['version']} at {lr['commit'][:8]}, smolvla_base {kit.PINS['policy']['revision'][:8]}, "
          f"backbone {kit.PINS['vlm']['revision'][:8]}; weights sha256 equal ({out})")


if __name__ == "__main__":
    main()
