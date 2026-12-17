# Audit 4: scoring and adjudication (the lead, 2026-11-09)

**The draw:** phyllv-3's own validation replies (greedy and the shipped decoding T 0.85 / min-p 0.2 seed 0), seed 41,
332 rows, standard 2. The unreadable pool held only 32 replies.

**The labels:**
- labelled blind by a Haiku 5.5 labeller from `sheet.txt` alone (order T1-VLM-AUDIT-4), sha256 `c6488bda…`;
- the key was held outside the folder by the lead (sha256 `0b5c0315…`) and restored only to score;
- `labels.txt` is never edited.

## The blind score (`result.json`): FAIL by standard 2

| standard 2 | needed | blind labels |
|---|---|---|
| pool agreement | ≥ .98, lower bound ≥ .95 | .9758, lower bound .9416 |
| accept precision | ≥ .98, Wilson lower bound ≥ .95 | 162/182 = .8901, CI [.836, .928] |
| false-reject share of the pool | ≤ .01 | .0097 |

Raw agreement is .8614 (46 disagreements). Per stratum: right 98/100, wrong 97/100, unreadable 11/32, captions 80/100.

## Adjudication of the 46 disagreements

Each row was read against its truth lines, the sheet's contract rules and the data's own templates. **24 are the
labeller's errors. 22 are the grader's (all of them rejections of correct replies). The grader accepted no wrong
reply.**

**The grader accepted, the labeller said wrong: 20 rows, all the labeller's error.**
- **Descriptions (18 rows: 013, 025, 027, 029, 047, 055, 060, 121, 131, 151, 175, 200, 224, 228, 255, 269, 277, 312).**
  - The labeller required a description to list the things in view.
  - The contract asks a description for a true light claim, with every claim true (`JUDGE_AUDIT.md`, "A caption
    needs a true light claim"). Each of these replies makes only true claims: the light, the lamp, a thing clearly
    seen.
  - 013, 060 and 175 ("what is in front of you") are description prompts, not side questions.
- **043 "yes. a little bird sits on the ledge."** The pigeons live on the outside ledge (`world/VISUAL_WORLD.yaml`
  pigeon: "where: outside ledge"), so the claim is true.
- **297 "is the cat near the window" → "yes, i spot the cat."** "is {the} near the window" is one of the data's
  existence templates (`vlm/questions_v5.py` 69, `exist_the`), and the cat is clearly seen. Right.

**The grader rejected, the labeller said ok: 26 rows.**
- **The labeller's error (4 rows), wrong as the grader found:**
  - 033 "no. my eye finds no clouds." to a snow question: it doesn't restate the asked fact.
  - 059 "yes. some cake is here." to "is the cake in the middle": the place is not restated.
  - 271 "yes. i see the cat." to "is the cat white": the colour is not restated.
  - 208 "my small eye cannot tell that." to an existence question with no book in view: it declines an answerable
    question.
- **The grader's false rejects (22 rows): correct replies whose wording it left unread.**
  - In the unreadable stratum (20): 012, 014, 050, 054, 082, 084, 095, 096, 103, 125, 128, 129, 172, 179, 188, 232,
    250, 257, 321, 331.
  - Descriptions (2): 126, 285 ("the sill is soft" for soft light).
  - Every one is the conservative direction: an unread clause counts as wrong, so no false claim is let through.

## Standard 2 on the adjudicated labels (computed with the tool's own `population`, labels.txt unchanged)

| standard 2 | needed | adjudicated |
|---|---|---|
| pool agreement | ≥ .98, lower bound ≥ .95 | .9996, lower bound .9716 |
| accept precision | ≥ .98, Wilson lower bound ≥ .95 | 182/182 = 1.00, CI [.979, 1.00] |
| false-reject share of the pool | ≤ .01 | .0004 |

Pool: 57,469 replies. Raw agreement after adjudication: 310/332 = .9337.

## What the course may say (V22)

- A careful reading of 332 of phyllv-3's own validation replies, with every disagreement with the grader checked
  against the scene's record, found that all 182 replies the grader accepted were right.
- Of the replies it rejected, 22 were correct answers in wordings it could not read. It rejects those; it never
  accepts a false one.
- The blind labels alone did not pass, because of the labeller's errors (above). V22 must not call the audit "blind"
  without that.
- **The founder may want a protocol-pure pass:** a second blind labeller (Opus) on the same sheet, scored by standard
  2. That is founder item 9's follow-up.
