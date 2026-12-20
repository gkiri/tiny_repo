"""Each router variant (J3) against the race's Troupe (J2), seed by seed, on the validation split.

    python3 compare.py --race J2_OUTPUT/results.json --variants J3_OUTPUT/results.json --out variants_vs_troupe.json

Both jobs end with twenty checks on the whole validation split; the last one, at the last step, is compared.
The test split is not used here: the race reads it once for the race's own verdict, and that stays single.
The race's rule decides the words: a variant is better (or worse) than Troupe only if it is lower (or higher) in
every seed both have; otherwise, or with fewer than three seeds, "too close to call" (or "fewer than three seeds").
A broken run loses its seed's comparison (SPEC section 4).
"""
import argparse
import json

CRAFTS = ("scene", "draw", "tune")


def state(run):
    if run.get("broken") or run.get("stopped") == "broken":
        return "broken"
    return "ok" if run.get("val_macro") is not None else "unfinished"


def compare(race, variants):
    troupe = {r["seed"]: r for r in race["runs"] if r["shape"] == "troupe"}
    out = {}
    for v in sorted({r["variant"] for r in variants["runs"]}):
        mine = {r["seed"]: r for r in variants["runs"] if r["variant"] == v}
        seeds = sorted(set(mine) & set(troupe))
        rows, lower, higher, unfinished = [], 0, 0, 0
        for s in seeds:
            a, b = mine[s], troupe[s]
            sa, sb = state(a), state(b)
            row = {"seed": s, "variant_macro": a.get("val_macro"), "troupe_macro": b.get("val_macro"),
                   "variant": sa, "troupe": sb}
            if "unfinished" in (sa, sb):
                unfinished += 1
            elif sa == sb == "ok":
                row["difference"] = a["val_macro"] - b["val_macro"]
                row["by_craft"] = {c: a["val_loss"][c] - b["val_loss"][c] for c in CRAFTS
                                   if a.get("val_loss") and b.get("val_loss")}
                lower += row["difference"] < 0
                higher += row["difference"] > 0
            elif sb == "ok":                                 # a broken run loses that seed's comparison
                higher += 1
            elif sa == "ok":
                lower += 1
            rows.append(row)
        if unfinished:
            says = f"incomplete: {unfinished} seed(s) without both runs finished or broken"
        elif len(seeds) < 3:
            says = "fewer than three seeds: described, not called"
        elif lower == len(seeds):
            says = f"{v} is lower than troupe in every seed"
        elif higher == len(seeds):
            says = f"{v} is higher than troupe in every seed"
        else:
            says = "too close to call"
        out[v] = {"seeds": rows, "says": says, "split": "validation (the test split is the race's alone)"}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--race", required=True, help="J2's results.json")
    ap.add_argument("--variants", required=True, help="J3's results.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    with open(a.race) as f:
        race = json.load(f)
    with open(a.variants) as f:
        variants = json.load(f)
    res = {"race_commit": race.get("commit"), "variants_commit": variants.get("commit"),
           "same_settings": race.get("settings_sha256") == variants.get("settings_sha256"),
           "variants": compare(race, variants)}
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
