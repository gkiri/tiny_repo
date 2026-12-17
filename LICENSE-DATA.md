# Data, model numbers and prose

Our tiny transformer's trained numbers (`prompter.json`, `prompter-r1-best.pt`),
Phyll's chats and tokenizer (`tiny-llm/data/`), the recorded tables and records (`phyll-record.json`),
DoodleViT's trained numbers (`training/doodlevit/pin/model.pt`, `training/doodlevit/labdata/replay-epoch*.pt`,
`training/doodlevit/labdata/baseline-*.pt`), the lab data the course made (its run's records in `training/doodlevit/pin/`
and `training/doodlevit/labdata/manifest.json`), and the prose
of the notebooks and documents in this repository are licensed under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

Attribution: "Tiny AI courses, Tiny Transformer (https://github.com/gkiri/tiny_repo)", or "Tiny AI courses, Tiny LLM" for `tiny-llm/`, or "Tiny AI courses, Tiny Vision Transformer (https://github.com/gkiri/tiny_repo)" for `tiny-vit/` and `training/doodlevit/`, or "Tiny AI courses, Tiny Diffusion (https://github.com/gkiri/tiny_repo)" for `tiny-diffusion/`, or "Tiny AI courses, Tiny VLM (https://github.com/gkiri/tiny_repo)" for `tiny-vlm/`.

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
