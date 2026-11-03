# Vendored unchanged from the DoodleViT project (tinyvit_course/engine.py, sha256 f259b47a75c8b61f).
# The Tiny ViT course (ADR 0023) reads this exact file in its videos; vendor.py checks it is the source byte for byte.

"""A plain CPU training loop with validation, auditable checkpoints, and resume."""

from dataclasses import asdict, dataclass
import csv
import math
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import DrawingDataset, PREPROCESSING_VERSION, load_manifest, sha256_file, write_json
from .model import ModelConfig, build_model, parameter_count


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3
    minimum_learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    gradient_clip: float = 1.0
    translation_pixels: int = 2
    threads: int = 2
    seed: int = 42
    max_per_class: int | None = None

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.threads) <= 0:
            raise ValueError("epochs, batch_size, and threads must be positive")
        if not 0 < self.minimum_learning_rate <= self.learning_rate:
            raise ValueError("require 0 < minimum_learning_rate <= learning_rate")
        if self.warmup_epochs < 0 or self.warmup_epochs > self.epochs:
            raise ValueError("warmup_epochs must be between zero and epochs")
        if self.translation_pixels < 0 or self.weight_decay < 0 or self.gradient_clip <= 0:
            raise ValueError("invalid augmentation, weight decay, or gradient clipping setting")
        if self.max_per_class is not None and self.max_per_class <= 0:
            raise ValueError("max_per_class must be positive")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def translate_batch(images, padding):
    """Integer translation with zero fill, never wraparound; training only."""
    if padding == 0:
        return images
    batch, _, height, width = images.shape
    padded = nn.functional.pad(images, (padding, padding, padding, padding))
    offsets = torch.randint(0, 2 * padding + 1, (batch, 2))
    # Cropping a padded image at a random offset shifts it by [-padding,+padding].
    return torch.stack([
        padded[index, :, int(row):int(row) + height, int(column):int(column) + width]
        for index, (row, column) in enumerate(offsets)
    ])


def classification_metrics(labels, predictions, num_classes):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    matrix = np.bincount(num_classes * labels + predictions,
                         minlength=num_classes**2).reshape(num_classes, num_classes)
    true_positive = np.diag(matrix).astype(float)
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    precision = np.divide(true_positive, predicted, out=np.zeros(num_classes), where=predicted > 0)
    recall = np.divide(true_positive, support, out=np.zeros(num_classes), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(num_classes), where=(precision + recall) > 0)
    return {
        "accuracy": float(true_positive.sum() / max(1, matrix.sum())),
        "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist(),
        "per_class": [{"precision": float(precision[i]), "recall": float(recall[i]),
                       "f1": float(f1[i]), "support": int(support[i])}
                      for i in range(num_classes)],
    }


@torch.inference_mode()
def evaluate_model(model, loader):
    model.eval()
    total_loss = 0.0
    labels, probabilities = [], []
    for images, targets in loader:
        logits = model(images)
        total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        labels.append(targets.numpy())
        probabilities.append(logits.softmax(dim=-1).numpy())
    if not labels:
        raise ValueError("evaluation dataset is empty")
    labels = np.concatenate(labels)
    probabilities = np.concatenate(probabilities)
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(labels, predictions, probabilities.shape[1])
    metrics["loss"] = total_loss / len(labels)
    return metrics, labels, predictions, probabilities


def peak_memory_mb():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024**2 if platform.system() == "Darwin" else 1024)
    except ImportError:
        return None


def environment_info(threads):
    processor = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                processor = line.split(":", 1)[1].strip()
                break
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "platform": platform.platform(),
            "processor": processor, "logical_cpus": os.cpu_count(),
            "threads": threads, "device": "cpu"}


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def capture_random_state(generator):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), numpy_state[2],
                  numpy_state[3], numpy_state[4]),
        "loader": generator.get_state(),
    }


def restore_random_state(state, generator):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32),
                         *numpy_state[2:]))
    generator.set_state(state["loader"])


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    if checkpoint.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("unsupported checkpoint preprocessing version")
    config = ModelConfig(**checkpoint["model_config"])
    if len(checkpoint["classes"]) != config.num_classes:
        raise ValueError("checkpoint class count does not match model configuration")
    model = build_model(checkpoint["model_kind"], config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def learning_rate_schedule(config, batches_per_epoch):
    warmup_steps = config.warmup_epochs * batches_per_epoch
    total_steps = config.epochs * batches_per_epoch
    minimum_ratio = config.minimum_learning_rate / config.learning_rate

    def multiplier(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return minimum_ratio + (1 - minimum_ratio) * cosine

    return multiplier


def save_history(directory, history):
    write_json(Path(directory) / "history.json", history)
    with (Path(directory) / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def train_model(data_dir, run_dir, config=None, model_config=None, model_kind="vit",
                resume=None, stop_after_epoch=None, initialize_from=None):
    """Train using validation only. Test evaluation is a separate, explicit command.

    stop_after_epoch pauses at a boundary without changing the planned schedule,
    allowing an exact continuation in the same run directory with --resume.
    initialize_from starts a new optimizer and schedule from existing weights in
    a new run directory. Its initial validation score remains eligible for best.pt.
    """
    config = config or TrainConfig()
    if resume is not None and initialize_from is not None:
        raise ValueError("choose either exact resume or initialize_from")
    manifest = load_manifest(data_dir)
    model_config = model_config or ModelConfig(num_classes=len(manifest["classes"]))
    if (model_config.image_size, model_config.channels) != (28, 1):
        raise ValueError("the QuickDraw pipeline requires 28x28 single-channel inputs")
    if model_config.num_classes != len(manifest["classes"]):
        raise ValueError("model classes do not match the dataset")
    if stop_after_epoch is not None and not 1 <= stop_after_epoch <= config.epochs:
        raise ValueError("stop_after_epoch must be between 1 and the planned epochs")
    run_dir = Path(run_dir)
    if resume is None and any((run_dir / name).exists() for name in ("last.pt", "best.pt")):
        raise ValueError("run already contains checkpoints; use --resume or choose a new --run-dir")
    seed_everything(config.seed, config.threads)
    training = DrawingDataset(data_dir, "train", config.max_per_class)
    validation = DrawingDataset(data_dir, "val")
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(training, batch_size=config.batch_size, shuffle=True,
                              generator=generator, num_workers=0)
    # Separate generators keep validation iteration from consuming the model RNG.
    val_loader = DataLoader(validation, batch_size=config.batch_size, num_workers=0,
                            generator=torch.Generator().manual_seed(0))
    model = build_model(model_kind, model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, learning_rate_schedule(config, len(train_loader)))
    history, first_epoch = [], 1
    best_accuracy, best_loss = -1.0, float("inf")
    best_epoch = 0
    initialization = None
    if initialize_from is not None:
        source_model, source = load_checkpoint(initialize_from)
        for key, expected in (("model_config", asdict(model_config)), ("model_kind", model_kind),
                              ("dataset_fingerprint", manifest["fingerprint"]),
                              ("classes", manifest["classes"])):
            if source[key] != expected:
                raise ValueError(f"initialization {key} differs from the new run")
        model.load_state_dict(source_model.state_dict())
        initial_metrics, _, _, _ = evaluate_model(model, val_loader)
        best_accuracy, best_loss = initial_metrics["accuracy"], initial_metrics["loss"]
        initialization = {"checkpoint": str(Path(initialize_from).resolve()),
                          "sha256": sha256_file(initialize_from), "source_epoch": source["epoch"],
                          "initial_val_accuracy": best_accuracy, "initial_val_loss": best_loss}
    if resume is not None:
        if Path(resume).resolve().parent != run_dir.resolve():
            raise ValueError("resume in the original run directory so best.pt remains associated")
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved.get("format_version") != 1 or "optimizer_state" not in saved:
            raise ValueError("resume requires a training checkpoint, normally last.pt")
        for key, expected in (("train_config", asdict(config)), ("model_config", asdict(model_config)),
                              ("dataset_fingerprint", manifest["fingerprint"]), ("model_kind", model_kind)):
            if saved[key] != expected:
                raise ValueError(f"resume {key} differs from the original run")
        if not (run_dir / "best.pt").exists():
            raise ValueError("resume requires the associated best.pt checkpoint")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        restore_random_state(saved["random_state"], generator)
        history, first_epoch = saved["history"], saved["epoch"] + 1
        best_accuracy, best_loss = saved["best_accuracy"], saved["best_loss"]
        best_epoch = saved["best_epoch"]
        initialization = saved.get("initialization")
    run_dir.mkdir(parents=True, exist_ok=True)
    environment = environment_info(config.threads)
    metadata = {
        "format_version": 1, "model_kind": model_kind, "model_config": asdict(model_config),
        "train_config": asdict(config), "classes": manifest["classes"],
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_fingerprint": manifest["fingerprint"], "environment": environment,
        "parameters": parameter_count(model), "training_examples": len(training),
    }
    if initialization is not None:
        metadata["initialization"] = initialization
    write_json(run_dir / "config.json", metadata)
    if initialize_from is not None:
        initial_checkpoint = {**metadata, "model_state": model.state_dict(), "epoch": 0,
                              "best_accuracy": best_accuracy, "best_loss": best_loss, "best_epoch": 0,
                              "optimizer_state": optimizer.state_dict(),
                              "scheduler_state": scheduler.state_dict(),
                              "random_state": capture_random_state(generator), "history": []}
        atomic_torch_save(initial_checkpoint, run_dir / "last.pt")
        atomic_torch_save(initial_checkpoint, run_dir / "best.pt")
        atomic_torch_save({**metadata, "model_state": model.state_dict(), "epoch": 0}, run_dir / "model.pt")
        print(f"Initialized from epoch {initialization['source_epoch']}: "
              f"validation {best_accuracy:.2%}; starting a new {config.epochs}-epoch schedule", flush=True)
    final_epoch = stop_after_epoch or config.epochs
    for epoch in range(first_epoch, final_epoch + 1):
        started = time.perf_counter()
        model.train()
        train_loss, correct, seen = 0.0, 0, 0
        for images, targets in train_loader:
            images = translate_batch(images, config.translation_pixels)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss; inspect the data and learning rate")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            last_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(targets)
            correct += (logits.argmax(dim=-1) == targets).sum().item()
            seen += len(targets)
        train_seconds = time.perf_counter() - started
        val_metrics, _, _, _ = evaluate_model(model, val_loader)
        history.append({
            "epoch": epoch, "train_loss": train_loss / seen, "train_accuracy": correct / seen,
            "val_loss": val_metrics["loss"], "val_accuracy": val_metrics["accuracy"],
            "learning_rate": last_lr, "train_seconds": train_seconds,
            "epoch_seconds": time.perf_counter() - started,
            "examples_per_second": seen / train_seconds,
        })
        improved = (val_metrics["accuracy"] > best_accuracy or
                    (val_metrics["accuracy"] == best_accuracy and val_metrics["loss"] < best_loss))
        if improved:
            best_accuracy, best_loss, best_epoch = val_metrics["accuracy"], val_metrics["loss"], epoch
        checkpoint = {**metadata, "model_state": model.state_dict(), "epoch": epoch,
                      "best_accuracy": best_accuracy, "best_loss": best_loss, "best_epoch": best_epoch,
                      "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                      "random_state": capture_random_state(generator), "history": history}
        atomic_torch_save(checkpoint, run_dir / "last.pt")
        if improved:
            atomic_torch_save(checkpoint, run_dir / "best.pt")
            atomic_torch_save({**metadata, "model_state": model.state_dict(), "epoch": epoch},
                              run_dir / "model.pt")
        save_history(run_dir, history)
        print(f"Epoch {epoch:02d}/{config.epochs}: loss {train_loss / seen:.4f}, "
              f"train {correct / seen:.1%}, val {val_metrics['accuracy']:.1%}, "
              f"{history[-1]['epoch_seconds']:.1f}s", flush=True)
    summary = {"completed_epochs": len(history), "planned_epochs": config.epochs,
               "best_epoch": best_epoch, "best_val_accuracy": best_accuracy,
               "best_val_loss": best_loss, "parameters": parameter_count(model),
               "epoch_seconds_total": sum(row["epoch_seconds"] for row in history),
               "process_peak_memory_mb": peak_memory_mb(), "test_evaluated": False,
               "dataset_fingerprint": manifest["fingerprint"]}
    if initialization is not None:
        summary["initialization"] = initialization
    write_json(run_dir / "summary.json", summary)
    return summary
