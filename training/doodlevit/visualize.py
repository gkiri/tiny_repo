# Vendored unchanged from the DoodleViT project (tinyvit_course/visualize.py, sha256 813c49be82bd16a9).
# The Tiny ViT course (ADR 0023) reads this exact file in its videos; vendor.py checks it is the source byte for byte.

"""Figures shared by the CLI and notebooks; figures are returned to the caller."""

import os
from pathlib import Path
import tempfile

# A writable cache also makes the course work in restricted classroom containers.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tinyvit-course-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .model import patchify


def plot_gallery(images, labels, classes, per_class=5):
    figure, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.5, len(classes) * 1.25), squeeze=False)
    for label, name in enumerate(classes):
        indices = np.flatnonzero(np.asarray(labels) == label)[:per_class]
        for column, axis in enumerate(axes[label]):
            if column < len(indices):
                axis.imshow(images[indices[column]], cmap="gray", vmin=0, vmax=255)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(name, rotation=0, ha="right", va="center")
    figure.suptitle("Examples by class — bright strokes are the model input")
    figure.tight_layout()
    return figure


def plot_patches(image, patch_size=4):
    image = torch.as_tensor(image).detach().cpu().squeeze()
    grid = image.shape[0] // patch_size
    patches = patchify(image[None, None], patch_size)[0]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(image.numpy(), cmap="gray", vmin=0, vmax=1)
    for coordinate in np.arange(patch_size, image.shape[0], patch_size) - 0.5:
        axes[0].axhline(coordinate, color="tab:orange", lw=0.6)
        axes[0].axvline(coordinate, color="tab:orange", lw=0.6)
    for index in range(len(patches)):
        row, column = divmod(index, grid)
        axes[0].text(column * patch_size + (patch_size - 1) / 2,
                     row * patch_size + (patch_size - 1) / 2, str(index),
                     ha="center", va="center", color="tab:orange", fontsize=6)
    axes[0].set_title(f"{grid} × {grid} patch grid")
    axes[1].imshow(patches.numpy(), cmap="gray", aspect="auto", vmin=0, vmax=1)
    axes[1].set(xlabel="Pixel within a patch", ylabel="Patch index", title="Flattened patches")
    figure.tight_layout()
    return figure


def plot_attention(image, attention_maps, block=0, head=0):
    weights = attention_maps[block][0, head].detach().cpu().numpy()
    grid = int(np.sqrt(weights.shape[-1] - 1))
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].imshow(torch.as_tensor(image).detach().cpu().squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Model input")
    matrix = axes[1].imshow(weights, cmap="viridis", vmin=0)
    axes[1].set(xlabel="Key token", ylabel="Query token", title="All tokens; CLS is index 0")
    figure.colorbar(matrix, ax=axes[1], fraction=0.046)
    heatmap = axes[2].imshow(weights[0, 1:].reshape(grid, grid), cmap="magma", vmin=0)
    axes[2].set_title("CLS attention to patch tokens")
    figure.colorbar(heatmap, ax=axes[2], fraction=0.046)
    figure.suptitle(f"Block {block + 1}, head {head + 1}: attention weights, not causal importance")
    figure.tight_layout()
    return figure


def plot_history(history):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = [row["epoch"] for row in history]
    for prefix in ("train", "val"):
        axes[0].plot(epochs, [row[f"{prefix}_loss"] for row in history], label=prefix)
        axes[1].plot(epochs, [row[f"{prefix}_accuracy"] for row in history], label=prefix)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    return figure


def plot_confusion(matrix, classes):
    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(7, 6))
    rendered = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(classes)), yticks=range(len(classes)),
             xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="Actual")
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    threshold = matrix.max() / 2
    for row in range(len(classes)):
        for column in range(len(classes)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > threshold else "black", fontsize=8)
    figure.colorbar(rendered, ax=axis)
    figure.tight_layout()
    return figure


def plot_errors(images, labels, predictions, probabilities, classes, limit=12):
    wrong = np.flatnonzero(labels != predictions)
    # Show confidently wrong examples first; selection is explicit and reproducible.
    wrong = wrong[np.argsort(-probabilities[wrong].max(axis=1), kind="stable")][:limit]
    figure, axes = plt.subplots(3, 4, figsize=(10, 7))
    for axis, index in zip(axes.flat, wrong):
        axis.imshow(images[index], cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"True: {classes[labels[index]]}\nPred: {classes[predictions[index]]} "
                       f"({probabilities[index].max():.0%})", fontsize=9)
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle("Confident mistakes" if len(wrong) else "No errors in this evaluated split")
    figure.tight_layout()
    return figure


def save_figure(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


@torch.inference_mode()
def patch_occlusion(model, image, class_index=None):
    """Measure score changes when individual patches are erased; no causal claim."""
    model.eval()
    if image.shape != (1, model.config.channels, model.config.image_size, model.config.image_size):
        raise ValueError("occlusion expects exactly one image")
    original = model(image).softmax(-1)[0]
    class_index = int(original.argmax()) if class_index is None else class_index
    patch_size = model.config.patch_size
    grid = model.config.image_size // patch_size
    masked = image.repeat(grid**2, 1, 1, 1)
    for index in range(grid**2):
        row, column = divmod(index, grid)
        masked[index, :, row * patch_size:(row + 1) * patch_size,
               column * patch_size:(column + 1) * patch_size] = 0
    changes = original[class_index] - model(masked).softmax(-1)[:, class_index]
    return changes.reshape(grid, grid), class_index
