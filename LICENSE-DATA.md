# Data, model numbers and prose

Our tiny transformer's trained numbers (`prompter.json`, `prompter-r1-best.pt`),
Phyll's chats and tokenizer (`tiny-llm/data/`), the recorded tables and records (`phyll-record.json`),
DoodleViT's trained numbers (`training/doodlevit/pin/model.pt`, `training/doodlevit/labdata/replay-epoch*.pt`,
`training/doodlevit/labdata/baseline-*.pt`), the lab data the course made (its run's records in `training/doodlevit/pin/`
and `training/doodlevit/labdata/manifest.json`), and the prose
of the notebooks and documents in this repository are licensed under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

Attribution: "Tiny AI courses, Tiny Transformer (https://github.com/gkiri/tiny_repo)", or "Tiny AI courses, Tiny LLM" for `tiny-llm/`, or "Tiny AI courses, Tiny Vision Transformer (https://github.com/gkiri/tiny_repo)" for `tiny-vit/` and `training/doodlevit/`, or "Tiny AI courses, Tiny Diffusion (https://github.com/gkiri/tiny_repo)" for `tiny-diffusion/`, or "Tiny AI courses, Tiny VLM (https://github.com/gkiri/tiny_repo)" for `tiny-vlm/`, or "Tiny AI courses, Tiny MoE (https://github.com/gkiri/tiny_repo)" for `tiny-moe/`, or "Tiny AI courses, Tiny VLA (https://github.com/gkiri/tiny_repo)" for `tiny-vla/`.

`tiny-transformer/data/tinyshakespeare.txt` is not covered by this licence: it is Shakespeare's plays (public domain), as
collected by Andrej Karpathy for char-rnn (https://github.com/karpathy/char-rnn, MIT licence).

## Tiny ViT

The images in `training/doodlevit/labdata/` (`val.npz`, the 5,000 validation images, and `outside-car-first200.npy`, rows
0–199 of Quick, Draw!'s own `car.npy` bitmaps, saved unchanged) are from the Quick, Draw! Dataset. In the words of
`training/doodlevit/labdata/README.md`:

> **Quick, Draw! Dataset, Google, Inc.** — Creative Commons Attribution 4.0 International (CC BY 4.0),
> <https://creativecommons.org/licenses/by/4.0/>, source documentation
> <https://github.com/googlecreativelab/quickdraw-dataset>.

`training/doodlevit/labdata/ATTRIBUTION.txt`, the dataset's attribution, byte for byte:

```
Quick, Draw! Dataset — Google, Inc.
Source: https://github.com/googlecreativelab/quickdraw-dataset
License: Creative Commons Attribution 4.0 International
https://creativecommons.org/licenses/by/4.0/
Changes: ten-category sampling, blank/exact-duplicate removal, and new fixed splits.
This subset includes noisy drawings; recognition metadata is unavailable in bitmaps.
Additional change: append 500 unused drawings per class to training; preserve held-out splits.
Additional change: append 4500 unused drawings per class to training; preserve held-out splits.
```

## Tiny Generate and Tiny Flow Matching

- `src/specimen/tiny-generate/data/doodleflow-weights.json` and `doodlediffusion-weights.json` are model weights
  trained on the same ten-category Quick, Draw! subset as DoodleViT (Quick, Draw! Dataset, Google, Inc., CC BY 4.0;
  see above). No drawing is stored in them.
- `training/tiny_diffusion/vendor/pico_faces/` is vendored from cpldcpu/pico-faces under its MIT licence, kept beside it
  as `LICENSE`.

## Tiny Diffusion

- `content/courses/tiny-generate/facts/pictures-and-noise.json` holds one drawing from the Quick, Draw! Dataset (Google,
  Inc., CC BY 4.0; see above): Tiny ViT's cat (`z2.c`, train image 27002 of the same ten-category subset as DoodleViT),
  as its 28 × 28 pixels, unchanged. The S2 notebook adds noise to it.

## Tiny VLM

- The pictures in `training/tiny_vlm/pin/` and `training/tiny_vlm/labs-subset/` are synthetic: renders of procedural room
  scenes, each with its ground truth (the scene's settings and the things in it, with their pixels), made by the project
  the course's model was trained in. Most question-and-answer rows were written by programs from the ground truth (V4
  shows how); stage 2's rows also hold sampled examples, some hand-written answers, and text-only chats taken from Phyll's
  chats (`tiny-llm/data/PHYLL_CHATS.md` says how those were made). `training/tiny_vlm/labs-subset/` is 2,000 of the 6,000
  training pictures (every third by number) with their ground truth and rows, and the rows and pictures V18 and V20 train
  on; its `MANIFEST.json` lists every file's sha256.
- The weights the notebooks download (the release `tiny-vlm-weights-v1`, its sha256s in
  `training/tiny_vlm/pin/weights-release.json`) are the course's model, trained on that data.
- `training/tiny_vlm/pin/smolvlm/` holds files of other projects, copied unchanged at the revisions its `MANIFEST.json`
  names, for V26: SmolVLM-256M-Instruct's README, configuration and tokenizer files (HuggingFaceTB, on the Hugging Face
  Hub; no weights), the SigLIP and SmolLM2 files it names, and three source files of Hugging Face `transformers` (Idefics3).
  Each keeps its own licence.

## Tiny MoE

- Troupe, the course's model, was trained on three open sources, each turned into rows of tokens (X7 shows how): stories
  from SimpleStories (`SimpleStories/SimpleStories` on the Hugging Face Hub, MIT; its stories were written by an OpenAI
  model), drawings from the Quick, Draw! Dataset (Google, Inc., CC BY 4.0; see the Tiny ViT section) and tunes from
  IrishMAN (`sander-wood/irishman` on the Hugging Face Hub, MIT).
- `tiny-moe/data/` holds rows of that data as token numbers, for X9: the rows of the first 1,200 training steps in the
  order the course's run read them, and the whole held-back split. The release `tiny-moe-rows-v1` holds the rows of all
  11,926 steps the same way (`training/tiny_moe/rows-release.json` lists its files), under the same sources and
  licences. `content/courses/tiny-moe/notebooks/data/` holds small
  pieces of it for the other notebooks (a few held-back rows, scenes, doodles and tunes; its `fixtures.json` names each
  source and licence), beside the course's own records and measurements.
- The weights the notebooks download (the release `tiny-moe-weights-v1`, its sha256 in
  `training/tiny_moe/weights-release.json`) are Troupe, trained on that data. The shows in `x13_recorded_shows.json`
  were written by Troupe.
- `granite_config.json` and `mixtral_8x7b_config.json` are configuration files of other projects, copied unchanged (IBM's
  `ibm-granite/granite-3.1-1b-a400m-base` and Mistral AI's Mixtral 8x7B, on the Hugging Face Hub; no weights). Each keeps
  its own licence. The `x22_*` and `x23_*` files are the course's measurements of that Granite model. For the English
  Wikinews and Wikipedia articles it read they keep each article's title and the measured numbers; `x23_routes.json` also
  holds the opening words of two Wikipedia articles, which stay under Wikipedia's licence (CC BY-SA 4.0): the file gives
  each one's contributors, address and licence.

## Tiny VLA

- The bench's pictures, its layouts and the recorded demonstrations and runs (`content/courses/tiny-vla/`,
  `docs/track1/tiny-vla/runs/`, `training/tiny_vla/`) are made by the course's own code. No outside dataset is stored here.
- The weights the notebooks download (the release `tiny-vla-weights-v1`, its sha256s in `tiny-vla/README.md`) are the
  course's models, trained on that data.
- A21's kit (`training/tiny_vla/capstone/`) stores no file of another project. It downloads SmolVLA
  (`lerobot/smolvla_base`), SmolVLM2-500M-Video-Instruct and lerobot at the revisions its `pins.json` names; each keeps
  its own licence.
