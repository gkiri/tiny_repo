"""From a scene's ground truth to training examples: the yes-or-no questions a vision-language model is trained on.

A synthetic scene is drawn from known settings, and the instance-ID pass counts each thing's pixels, so the ground truth
of a picture is known exactly. Two rules turn it into question-and-answer examples:
  - "is <thing> here?" is answered from the thing's pixels, and from the room's light;
  - "is the lamp on?" and "is the lamp off?" are asked as a pair, and the answer comes from the scene's settings.
A rule asks nothing when the picture shows too little to answer; the examples then skip that question.

    from training.tiny_vlm.examples import ground_truth, make_examples
    gt = ground_truth(scene, visible_things)     # the scene record, and the renderer's list of things
    make_examples(gt)                            # {("exist", "cat"): "yes. i see the cat.", ...}

test_examples.py checks every function against the stored examples.
"""
from __future__ import annotations

THINGS = ("jade", "watering_can", "cake", "ball", "cat", "bird")   # "bird" is a pigeon or a robin
BIRD_KINDS = ("pigeon", "robin")
MIN_PIXELS, MIN_BRIGHTNESS, ASK_PIXELS = 120, 0.035, 400
# A thing with fewer pixels, or darker than MIN_BRIGHTNESS, is a glimpse; a listed thing has neither.
# "yes" needs a listed thing with ASK_PIXELS pixels. Else a dark room gives "too dark"; a faint trace (a glimpse, or a
# listed thing under ASK_PIXELS) gives no question at all; only a thing with no trace at all gives "no".

YES = {"jade": "yes. i see the jade.", "watering_can": "yes. i see the watering can.",
       "cake": "yes. i see a piece of cake.", "ball": "yes. i see a ball.", "cat": "yes. i see the cat.",
       "bird": "yes. a bird sits outside."}
NO = {"jade": "no. i do not see the jade.", "watering_can": "no. i do not see the watering can.",
      "cake": "no. i do not see any cake.", "ball": "no. i do not see a ball.", "cat": "no. i do not see the cat.",
      "bird": "no. i do not see a bird."}
TOO_DARK = "it is too dark. i cannot tell."
LAMP_ON, LAMP_OFF = "the lamp glows warm.", "the lamp is off."


def ground_truth(record: dict, counts: list[dict]) -> dict:
    """The ground truth of one picture: {"settings", "covered", "visible", "glimpses"}.

    `record` is the scene (its settings under "world", and "cover": the camera is covered). `counts` is the renderer's list
    of things, each with kind, key, pixels and luma. A covered camera, a thing of kind "cover" and a thing with no pixel are
    skipped. A thing under MIN_PIXELS pixels, or under MIN_BRIGHTNESS brightness, is a glimpse; the rest are listed.
    The settings are copied as they are.
    """
    covered = record["cover"]
    visible, glimpses = [], []
    for o in counts:
        if covered or o["kind"] == "cover" or o["pixels"] <= 0:
            continue
        if o["pixels"] < MIN_PIXELS or o["luma"] < MIN_BRIGHTNESS:
            glimpses.append({"kind": o["kind"], "key": o["key"], "pixels": o["pixels"], "luma": o["luma"]})
        else:
            visible.append({"kind": o["kind"], "key": o["key"], "pixels": o["pixels"]})
    return {"settings": record["world"], "covered": covered, "visible": visible, "glimpses": glimpses}


def exists_answer(gt: dict, thing: str) -> str | None:
    """The answer to "is <thing> here?": yes, too dark, no, or None when no question is written (a faint glimpse)."""
    kinds = BIRD_KINDS if thing == "bird" else (thing,)
    if any(t["kind"] in kinds and t["pixels"] >= ASK_PIXELS for t in gt["visible"]):
        return YES[thing]
    if gt["settings"]["light"] == "dark":
        return TOO_DARK
    if any(t["kind"] in kinds for t in gt["visible"]) or any(g["kind"] in kinds for g in gt["glimpses"]):
        return None                                         # something of this kind shows, too faintly to answer
    return NO[thing]


def lamp_answers(gt: dict) -> dict | None:
    """The lamp pair, {"lamp_on", "lamp_off"}: asked only when ASK_PIXELS lamp pixels show (listed or glimpsed)."""
    lamp_px = sum(t["pixels"] for t in gt["visible"] + gt["glimpses"] if t["kind"] == "lamp")
    if lamp_px < ASK_PIXELS:
        return None
    on = gt["settings"]["lamp"] == "on"
    said = LAMP_ON if on else LAMP_OFF
    return {"lamp_on": ("yes. " if on else "no. ") + said,
            "lamp_off": ("no. " if on else "yes. ") + said}


def make_examples(gt: dict) -> dict:
    """Every existence and lamp example the rules allow, keyed (question, thing): ("exist", thing), ("lamp_on", "lamp"),
    ("lamp_off", "lamp"). A covered camera allows none: {}."""
    if gt["covered"]:
        return {}
    examples = {}
    for thing in THINGS:
        answer = exists_answer(gt, thing)
        if answer is not None:
            examples[("exist", thing)] = answer
    pair = lamp_answers(gt)
    if pair is not None:
        examples[("lamp_on", "lamp")] = pair["lamp_on"]
        examples[("lamp_off", "lamp")] = pair["lamp_off"]
    return examples
