"""Train D24's two baselines with the pinned recipe: a straight line and a small convolutional network (ADR 0023).

"Was a transformer worth it?" needs rivals trained the same way as DoodleViT. Both go through the vendored engine.py's
train_model, unchanged, with the pinned train_config (20 epochs, AdamW 1e-3, warmup and cosine, batch 64, clipping 1.0, weight
decay 0.01, seed 42, the same 80,000 drawings), and are chosen by validation exactly as the pin was. Each is then evaluated once
on the 5,000 test drawings, after the choice, as the pin was.

- linear: the founder's LinearBaseline (model.py, build_model("linear")): one Linear from 784 pixels to 10 scores, 7,850 numbers.
- cnn: SmallCNN below, made for the course (not the founder's): three 3×3 convolutions with ReLU, two 2×2 max-pools, a global
  average, dropout 0.1 and one Linear: 72,243 numbers, within 0.3% of DoodleViT's 72,074. engine.py builds it through its own
  build_model call, wrapped here for the one extra kind.

    python3 -B training/doodlevit/baselines.py [--only linear|cnn]     # about 5 + 30 minutes on this CPU
    python3 -B training/doodlevit/baselines.py --check                 # re-derives the record from the saved runs

Weights stay in artifacts/doodlevit/baselines/ (git-ignored); the record is content/courses/tiny-vit/facts/runs/baselines.json.
"""
import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from doodlevit import engine  # noqa: E402  (the vendored engine.py)
from doodlevit.data import DrawingDataset  # noqa: E402
from doodlevit.model import ModelConfig, build_model  # noqa: E402

SRC = Path(os.environ.get('DOODLEVIT_SRC', ''))
DATA = SRC / 'data' / 'quickdraw10_80k'
OUT = ROOT / 'artifacts' / 'doodlevit' / 'baselines'
RECORD = ROOT / 'content' / 'courses' / 'tiny-vit' / 'facts' / 'runs' / 'baselines.json'
PIN = HERE / 'pin'
KINDS = ('linear', 'cnn')


class SmallCNN(nn.Module):
    """A small convolutional network for D24 (course-made): 1 → 32 → 64 → 91 channels, then 91 → 10."""
    def __init__(self, config, widths=(32, 64, 91)):
        super().__init__()
        self.config = config
        a, b, c = widths
        self.features = nn.Sequential(
            nn.Conv2d(config.channels, a, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # [B, 32, 14, 14]
            nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),                   # [B, 64, 7, 7]
            nn.Conv2d(b, c, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),            # [B, 91, 1, 1]
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(config.dropout), nn.Linear(c, config.num_classes))

    def forward(self, images):
        return self.classifier(self.features(images))


def build(kind, config):
    return SmallCNN(config) if kind == 'cnn' else build_model(kind, config)


def configs():
    saved = json.loads((PIN / 'config.json').read_text())
    return engine.TrainConfig(**saved['train_config']), ModelConfig(**saved['model_config'])


def train(kind):
    config, model_config = configs()
    run = OUT / kind
    if run.exists():
        shutil.rmtree(run)
    original = engine.build_model
    engine.build_model = build                            # one extra kind; every other line of the loop is engine.py's
    try:
        engine.train_model(DATA, run, config, model_config, model_kind=kind)
    finally:
        engine.build_model = original


def result(kind):
    config, model_config = configs()
    run = OUT / kind
    best = torch.load(run / 'model.pt', map_location='cpu', weights_only=True)
    summary = json.loads((run / 'summary.json').read_text())
    history = json.loads((run / 'history.json').read_text())
    model = build(kind, model_config)
    model.load_state_dict(best['model_state'])
    test = DataLoader(DrawingDataset(DATA, 'test'), batch_size=config.batch_size, num_workers=0)
    metrics, _, _, _ = engine.evaluate_model(model, test)            # once, after the choice by validation
    return {
        'kind': kind, 'parameters': summary['parameters'], 'bestEpoch': summary['best_epoch'],
        'validation': {'accuracy': summary['best_val_accuracy'], 'loss': summary['best_val_loss']},
        'test': {'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1'], 'loss': metrics['loss'],
                 'recall': [c['recall'] for c in metrics['per_class']]},
        'history': [{k: r[k] for k in ('epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy')} for r in history],
        'trainSeconds': round(summary['epoch_seconds_total']),
        'weights': f'artifacts/doodlevit/baselines/{kind}/model.pt',
    }


def record():
    config, _ = configs()
    return {
        'generatedBy': 'python3 -B training/doodlevit/baselines.py (the vendored engine.py; do not edit)',
        'recipe': asdict(config),
        'note': 'Chosen by validation, then evaluated once on the 5,000 test drawings, as the pin was. SmallCNN is course-made.',
        'runs': {kind: result(kind) for kind in KINDS if (OUT / kind / 'summary.json').exists()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=KINDS)
    ap.add_argument('--check', action='store_true', help='re-derive the record from the saved runs; train nothing')
    args = ap.parse_args()
    if args.check:
        saved = json.loads(RECORD.read_text())
        fresh = record()
        for kind in fresh['runs']:                        # wall-clock time is the run's, not re-measured
            fresh['runs'][kind]['trainSeconds'] = saved['runs'][kind]['trainSeconds']
        if fresh != saved:
            sys.exit(f'{RECORD.relative_to(ROOT)} is stale: run baselines.py again')
        print('baselines OK: ' + ', '.join(f"{k} val {r['validation']['accuracy']:.4f} test {r['test']['accuracy']:.4f}"
                                           for k, r in saved['runs'].items()))
        return
    for kind in ([args.only] if args.only else KINDS):
        train(kind)
    rec = record()
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=1) + '\n')
    for kind, r in rec['runs'].items():
        print(f"{kind}: {r['parameters']:,} numbers, best epoch {r['bestEpoch']}, validation {r['validation']['accuracy']:.4f}, "
              f"test {r['test']['accuracy']:.4f} ({r['trainSeconds']} s)")


if __name__ == '__main__':
    main()
