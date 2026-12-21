# Tiny VLA

Tiny VLA builds a small robot policy from scratch. A camera picture and a sentence go in, and the robot's next moves come out. The policy learns on a simulated bench: a table with four enamel badges, two trays and a magnet. You train it, test it, and look inside it.

This folder holds the course's 26 notebooks. Each one is a Build notebook: you write some code, check it, and read what it shows. Every notebook starts with a **Setup** cell. Run it first.

## Run in Colab

Click a notebook's Colab badge, then run **Setup**. It downloads this labs repository into `/content/tiny_repo`, installs the few packages Colab lacks, and finds the course's code. Then run the other cells in order. A notebook that needs trained weights downloads them once.

## Run on your laptop

1. Use Python 3.12 (the version the course's runs used).
2. Download or clone this labs repository (github.com/gkiri/tiny_repo) and keep its layout. Each notebook finds the course's code by walking up from its own folder to `training/tiny_vla/bench.py`.
3. In a fresh virtual environment, install the pinned packages:

   `pip install -r tiny-vla/notebooks/requirements.txt`

   These are torch 2.10.0, numpy 2.2.6 and matplotlib 3.10.8. Two more, onnx 1.23.2 and onnxruntime 1.31.0, serve notebook A15 only.
4. Start Jupyter in `tiny-vla/notebooks/`, open a notebook, and run **Setup** first.

## Trained weights

Some notebooks use trained weights. They are not in git. Setup looks for each file in two places, in this order:

1. the folder named by the environment variable `TINY_VLA_WEIGHTS`, if you set it;
2. a folder called `weights/`, beside the labs folder (in its parent folder). A download puts its files there.

If a file is in neither place, Setup downloads it from the release `tiny-vla-weights-v1` (https://github.com/gkiri/tiny_repo/releases/download/tiny-vla-weights-v1/), then checks its sha256 against the course's record. A file that does not match stops the notebook, and a bad download is removed. With no network and no file, the notebook stops and says where the file comes from.

The four files, with their sizes and sha256 (the same list the release's SHA256SUMS holds):

| File | Size (bytes) | sha256 | Used by |
|---|---|---|---|
| `flow_seed0.pt` | 19,716,109 | `0a7db9f5d8b59e0eaa8aeae0460957ff45ad5006387ffa3983010c9c93c47cee` | 13 notebooks |
| `squared_seed0.pt` | 19,716,173 | `3186dbc29fd21103f12165e114c2962fd171deda6b75788592d08f1a9f16fced` | 2 notebooks |
| `stage2.pt` | 44,373,207 | `b8d2455ffe117f62c560f44412552a6d8a86ae4de493dfbaab80379689ad642b` | 1 notebook |
| `trunk_seed0.pt` | 11,501,235 | `830991bb0be8e63025a3981b13b9561a6a4d890d923bc35ecaf2b859484e512e` | 3 notebooks |

## The 26 notebooks

Each notebook is one lesson. The time is what one run took on a CPU in our test, rounded up to the half minute. Every notebook runs from this labs folder alone.

| Notebook | Lesson | Measured on a CPU | Weights |
|---|---|---|---|
| `A1-the-machine-that-refuses-to-let-go.ipynb` | The machine that refuses to let go | 30 s | none |
| `A2-from-pictures-and-words-to-actions.ipynb` | From pictures and words to actions | 30 s | `flow_seed0.pt` |
| `A3-build-the-badge-bench.ipynb` | Build the badge bench | 30 s | none |
| `A4-record-the-demonstrator.ipynb` | Record the demonstrator, lock away the exam | 30 s | none |
| `A5-pixels-to-tokens.ipynb` | Pixels to tokens | 30 s | `flow_seed0.pt` |
| `A5a-three-ways-in-one-row.ipynb` | Three ways in, one row | 30 s | `flow_seed0.pt` |
| `A5c-old-plus-update.ipynb` | One floor up | 30 s | `flow_seed0.pt` |
| `A6-tie-the-words-to-a-badge-and-a-tray.ipynb` | Tie the words to a badge and a tray | 60 s | `flow_seed0.pt` |
| `A6b-change-a-learned-number.ipynb` | Change a learned number | 270 s | `trunk_seed0.pt` |
| `A7-teach-it-to-point.ipynb` | Teach it to point | 60 s | none |
| `A8-give-it-a-body.ipynb` | Give it a body | 60 s | `flow_seed0.pt`, `squared_seed0.pt` |
| `A9-predict-eight-moves-directly.ipynb` | Predict eight moves directly | 60 s | `squared_seed0.pt` |
| `A10-moves-as-tokens.ipynb` | Moves as tokens | 30 s | `stage2.pt` |
| `A11-the-missing-release.ipynb` | The missing release | 90 s | none |
| `A12-from-noise-to-a-run-of-moves.ipynb` | From noise to a run of moves | 60 s | none |
| `A12a-one-arrow-a-lesson.ipynb` | One arrow a lesson | 60 s | `trunk_seed0.pt`, `flow_seed0.pt` |
| `A13-the-action-expert-layer-by-layer.ipynb` | The action expert, layer by layer | 30 s | `flow_seed0.pt` |
| `A14-flow-time-and-robot-time.ipynb` | Flow time and robot time | 30 s | `flow_seed0.pt` |
| `A14b-three-trainings-one-family-tree.ipynb` | Three trainings, one family tree | 300 s | `flow_seed0.pt`, `trunk_seed0.pt` |
| `A15-the-live-loop-in-the-browser.ipynb` | The live loop in the browser | 90 s | `flow_seed0.pt` |
| `A16-the-exam.ipynb` | The exam | 30 s | none |
| `A17-smolvlas-eyes-and-language-part.ipynb` | SmolVLA’s eyes and language part | 30 s | none |
| `A18-inside-its-action-expert.ipynb` | Inside its action expert | 30 s | none |
| `A19-settings-that-bite.ipynb` | Settings that bite | 60 s | `flow_seed0.pt` |
| `A20-the-family-map.ipynb` | The family map, and how to read a new paper | 30 s | none |
| `A21-fine-tune-a-real-one.ipynb` | Fine-tune a real one | 60 s | `flow_seed0.pt` |

A15 (The live loop in the browser): in this public copy its Node comparison is skipped, and the notebook says so. The engine's test files are not in the labs; the rest of the notebook runs.

## The real-model path (A21, optional)

A21 runs with `REAL = False` on any CPU, as written. It reads the capstone kit's files (`training/tiny_vla/capstone`) and the course's run record, and checks each file's fingerprint. The staging changed a folder name or a home folder in some of those files, so for them the check uses the fingerprint the labs' MANIFEST.json gives for the published file; the notebook says so where it checks.

`REAL = True` runs the published model. It needs one CUDA GPU, the kit's pinned packages (lerobot 0.7.2 and the rest, listed in `training/tiny_vla/capstone/README.md`), and two downloads from Hugging Face:

- `lerobot/smolvla_base`: model.safetensors, 906,712,520 bytes (about 0.9 GB), with its config and processor files;
- `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`: model.safetensors, 2,029,990,624 bytes (about 2.0 GB), with its JSON and text files.

The kit reads three environment variables: `CAPSTONE_FETCH=1` allows those downloads; `CAPSTONE_AREA` is the folder for them (default: `VLA_AREA/capstone` under the folder you start Jupyter in); `CAPSTONE_DATASET` is the dataset folder. The `REAL = True` path has not been run in this public copy.

## Credits and licences

- The course's code, notebooks and records are under the labs' `LICENSE` (MIT). The labs' `LICENSE-DATA.md` lists the third-party data the labs hold; Tiny VLA holds none.
- The bench's pictures and data are made by the course's own code.
- SmolVLA (`lerobot/smolvla_base`): Apache-2.0, as its model card states.
- SmolVLM2-500M-Video-Instruct and lerobot: see their model cards and repositories for their licences.
