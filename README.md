# Tiny AI Labs

The runnable side of the **Tiny AI courses**: for each course, a notebook that trains the course's model yourself, with its
dataset; and the companion notebooks of its episodes, with the data and the trained model they load. Every notebook opens in
Google Colab from the links below, or runs on your own computer.

## Train it yourself

One notebook per course trains the course's own model with the course's own recipe, top to bottom, in short sections a
beginner can read: set up, get the data, the model, train, watch it learn, how good is it, make it write, and save the trained
model to an `outputs/` folder. Open it in Colab, sign in with your Google account, and choose **Runtime → Run all**.

| Course | Model | Data | Time | Open |
|---|---|---|---|---|
| Tiny Transformer | our tiny transformer, 9,417 numbers | Tiny Shakespeare, 1.1 MB | about 1 min (quick) · about 21 min (full), CPU, measured on the course's server | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T8-train-your-own.ipynb) |
| Tiny LLM (Phyll) | Phyll, the cactus chat model, 8,726,016 numbers | Phyll's 217,798 chats, 11 MB gzipped | about 25 min (quick, 2,000 steps), CPU, measured on the course's server · use a T4 GPU; the full 18,000 steps are not timed (Phyll's own two runs took about 3.3 h on that CPU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-llm/notebooks/L14-train-your-own.ipynb) |
| Tiny ViT, Tiny VLM | later | | | |

## Tiny Transformer

The course is about one real model: **our tiny transformer**, 9,417 learned numbers trained on *Tiny Shakespeare*. It reads
up to 32 characters and gives a probability to each of the 65 characters that could come next. The notebooks run it, open it
part by part with every tensor's shape, and train it.

| Episode | | Open |
|---|---|---|
| P0 · Python Fundamentals for Transformers | optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python.ipynb) |
| P1 · PyTorch Fundamentals for Transformers | optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch.ipynb) |
| P2.1 · Vectors and shapes | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-vectors.ipynb) |
| P2.2 · Dot products | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-dot-product.ipynb) |
| P2.3 · Matrices and learned linear layers | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-linear.ipynb) |
| P2.4 · Token and position embeddings | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-positions.ipynb) |
| P2.5 · Mean, variance and LayerNorm | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-layernorm.ipynb) |
| P2.6 · Exponentials, probability and softmax | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-softmax.ipynb) |
| P2.7 · Attention as a weighted mixture | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-attention.ipynb) |
| P2.8 · Nonlinearity and GELU | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-gelu.ipynb) |
| P2.9 · Residual additions | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-residuals.ipynb) |
| P2.10 · Logarithms and cross-entropy | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-loss.ipynb) |
| P2.11 · Derivatives and backpropagation | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-gradients.ipynb) |
| P2.12 · Learning updates and the complete calculation | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P2-math-updates.ipynb) |
| F0 · The big picture: text in, next character out | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/F0-whole-machine.ipynb) |
| M1 · The data and the goal | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/M1-training-data.ipynb) |
| F1 · Optional: the baseline to beat, counting pairs | unit 1, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/F1-counting.ipynb) |
| M2 · Inside the machine 1: characters become vectors | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/M2-inside-embeddings.ipynb) |
| M3 · Inside the machine 2: self-attention and two heads | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/M3-inside-attention.ipynb) |
| M4 · Inside the machine 3: feed-forward and the residual add | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/M4-inside-feed-forward.ipynb) |
| M5 · Inside the machine 4: from vectors to the next character | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/M5-inside-readout.ipynb) |
| M6 · How training works | unit 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/M6-training-loop.ipynb) |
| T1 · Picking the batches | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T1-training-batches.ipynb) |
| T2 · One number to make small | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T2-training-objective.ipynb) |
| T3 · Who gets the blame | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T3-training-gradients.ipynb) |
| T4 · AdamW, step by step | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T4-training-optimizer.ipynb) |
| T5 · The loop, as the run ran it | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T5-training-step.ipynb) |
| T6 · The check, and what it can say | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T6-training-metrics.ipynb) |
| T7 · Reading the curve | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T7-training-progress.ipynb) |
| T8 · Train your own tiny transformer | unit 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/T8-train-your-own.ipynb) |
| P0.1 · Read, run, inspect | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-runtime.ipynb) |
| P0.2 · Text, positions, and slices | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-text.ipynb) |
| P0.3 · Containers and shared references | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-containers.ipynb) |
| P0.4 · Build a vocabulary | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-vocabulary.ipynb) |
| P0.5 · Follow iteration and unpacking | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-iteration.ipynb) |
| P0.6 · Functions with clear contracts | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-functions.ipynb) |
| P0.7 · Imports, files, and configuration | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-files.ipynb) |
| P0.8 · Classes and instances | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-classes.ipynb) |
| P0.9 · Read real model Python | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-model-python.ipynb) |
| P0.10 · Text-to-batch capstone | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P0-python-pipeline.ipynb) |
| P1.1 · What a tensor contains | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-tensors.ipynb) |
| P1.2 · Read tensor axes | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-axes.ipynb) |
| P1.3 · Select the values you mean | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-indexing.ipynb) |
| P1.4 · Assemble sequences and batches | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-batches.ipynb) |
| P1.5 · Reshape without losing meaning | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-reshape.ipynb) |
| P1.6 · Elementwise operations and broadcasting | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-broadcasting.ipynb) |
| P1.7 · Reduce along the right axis | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-reductions.ipynb) |
| P1.8 · Matrix multiplication and linear layers | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-matmul.ipynb) |
| P1.9 · Embeddings and positions | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-embeddings.ipynb) |
| P1.10 · Modules, parameters, and model state | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-modules.ipynb) |
| P1.11 · Assemble attention tensors | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-attention.ipynb) |
| P1.12 · Feed-forward blocks and residual paths | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-blocks.ipynb) |
| P1.13 · Predictions, targets, and loss | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-loss.ipynb) |
| P1.14 · Autograd follows the computation | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-autograd.ipynb) |
| P1.15 · Perform one training step | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-step.ipynb) |
| P1.16 · Evaluation and repeatable experiments | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-modes.ipynb) |
| P1.17 · Generate one token at a time | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-generation.ipynb) |
| P1.18 · Read, run, save, and restore | unit 0, optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-transformer/notebooks/P1-pytorch-capstone.ipynb) |

Open a notebook, press **Setup** (the first cell), then run the cells from top to bottom. Each section ends with a **Your turn**
exercise and a hidden solution.

### On your own computer

```
git clone https://github.com/gkiri/tiny_repo
cd tiny_repo/tiny-transformer/notebooks
pip install -r requirements.txt
jupyter notebook
```

## Tiny ViT

The course is about one real model: **DoodleViT**, a small Vision Transformer (ViT) with 72,074 learned numbers, its
parameters. It takes in a 28 × 28 grayscale image from Google's *Quick, Draw!* dataset and gives a probability to each of ten
classes: airplane, apple, bicycle, cat, clock, fish, flower, house, star and umbrella. It was trained on 80,000 of those
images, and the notebooks measure it on 5,000 more that it never trained on, the validation images. Most notebooks follow
one input image all the way through the model: validation image 1502, a cat.

There are two kinds of notebook. An **Explore** notebook re-measures what its video says, on the real model, then gives you
one thing to try yourself. A **Build** notebook has you write the video's lines of PyTorch yourself, run them, and check them
against the course's tested code in `training/doodlevit/model.py`. Each one runs on a CPU in under 5 minutes, and each number
its video says is checked by an `assert`, so a run that finishes has computed the same numbers again.

| Module | | Open |
|---|---|---|
| D1 · An image in, ten probabilities out | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D1-ten-classes.ipynb) |
| D2 · The forward pass, end to end | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D2-forward-pass.ipynb) |
| D3 · Splitting an image into patches | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D3-cutting-into-patches.ipynb) |
| D4 · Patches in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D4-patches-in-code.ipynb) |
| D5 · Patch embedding: 16 pixels to 64 features | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D5-patch-embedding.ipynb) |
| D6 · Patch embedding in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D6-patch-embedding-in-code.ipynb) |
| D7 · The class token and position embeddings | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D7-class-token-and-positions.ipynb) |
| D8 · The class token and position embeddings in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D8-positions-in-code.ipynb) |
| D9 · The encoder block: LayerNorm and residual connections | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D9-encoder-block.ipynb) |
| D10 · The encoder block in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D10-block-in-code.ipynb) |
| D11 · Self-attention: query, key and value | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D11-self-attention.ipynb) |
| D12 · Scaled dot-product and multi-head attention | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D12-scale-and-heads.ipynb) |
| D13 · Attention in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D13-attention-in-code.ipynb) |
| D14 · The MLP and the GELU non-linearity | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D14-mlp.ipynb) |
| D15 · The MLP in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D15-mlp-in-code.ipynb) |
| D16 · The classification head: class token to logits | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D16-classification-head.ipynb) |
| D17 · The whole model in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D17-model-in-code.ipynb) |
| D18 · Training: loss, gradients and AdamW | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D18-twenty-epochs.ipynb) |
| D19 · The training loop in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D19-training-step-in-code.ipynb) |
| D20 · Why training accuracy is below validation | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D20-dropout.ipynb) |
| D21 · What twenty epochs of training built | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D21-what-training-built.ipynb) |
| D22 · Evaluating on the test set | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D22-one-honest-test.ipynb) |
| D23 · Attention maps and occlusion | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D23-what-it-looks-at.ipynb) |
| D24 · ViT or CNN: was attention worth it? | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D24-worth-it.ipynb) |
| D25 · From image tokens to words: ViT in a VLM | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vit/notebooks/D25-vit-to-vlm.ipynb) |

### How Setup finds the files

Run the **Setup** cell (the first code cell) first, each time the notebook starts. In Google Colab it clones this repository
into `/content/tiny_repo` and installs only what Colab lacks. On your own computer it starts in the notebook's folder and goes
up one folder at a time until it finds `training/doodlevit/pin/model.pt`, so open the notebook inside your copy of this
repository. Either way it then loads the trained model (`training/doodlevit/pin/model.pt`), the 5,000 validation images
(`training/doodlevit/labdata/`) and the model's code (`training/doodlevit/`). Nothing is downloaded.

### On your own computer

```
git clone https://github.com/gkiri/tiny_repo
cd tiny_repo/tiny-vit/notebooks
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt` pins the versions the course ran with Python 3.12 (torch 2.10.0, numpy 2.2.6, matplotlib 3.10.8, pillow
12.1.1). Other versions usually work: Setup prints a note when your torch or numpy differ. Jupyter is not in the file;
`pip install notebook` adds it.

## Tiny Diffusion

DDPM from the forward process to DoodleDiffusion. Each notebook re-measures or rebuilds what its video says, and each number
it prints is checked by an `assert` against the course's records.

| Module | | Open |
|---|---|---|
| S2 · The forward process in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-diffusion/notebooks/S2-forward-in-code.ipynb) |

## Tiny VLM

A vision-language model (VLM) built from scratch and kept small: 16,391,936 learned numbers in a vision encoder, a multimodal projector and an LLM, trained on synthetic pictures of rooms. Most notebooks follow one picture (a lit lamp at the left, a cat in the middle) and one question, "is the lamp on?", from the pixels to the answer. Each notebook re-measures or rebuilds what its video says, and each number it prints is checked by an `assert` against the course's records. Each notebook's **Setup** cell clones this repository in Colab, or finds it from the notebook's own folder, then downloads the weights files that notebook reads from the release `tiny-vlm-weights-v1` into `training/tiny_vlm/pin/weights/`, each checked by its sha256; a file already there is only checked. Each runs on a CPU (its badge gives the time).

| Module | | Open |
|---|---|---|
| V1 · What a VLM does | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V1-what-a-vlm-does.ipynb) |
| V2 · The forward pass | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V2-the-forward-pass.ipynb) |
| V3 · The forward pass in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V3-forward-pass-in-code.ipynb) |
| V4 · Synthetic training data | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V4-synthetic-data.ipynb) |
| V5 · Data in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V5-data-in-code.ipynb) |
| V6 · The vision encoder | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V6-vision-encoder.ipynb) |
| V7 · The vision encoder, in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V7-vision-encoder-in-code.ipynb) |
| V8 · Pre-training the vision encoder | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V8-vision-encoder-pretraining.ipynb) |
| V9 · Pre-training, in code | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V9-pretraining-in-code.ipynb) |
| V10 · Pixel shuffle | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V10-pixel-shuffle.ipynb) |
| V11 · The MLP projector | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V11-mlp-projector.ipynb) |
| V12 · The chat template and the image tokens | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V12-chat-template-and-image-tokens.ipynb) |
| V13 · The projector, in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V13-projector-in-code.ipynb) |
| V14 · The training sequence | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V14-the-training-sequence.ipynb) |
| V15 · The training sequence in code | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V15-training-sequence-in-code.ipynb) |
| V16 · The LLM | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V16-the-llm.ipynb) |
| V17 · Stage 1: projector pre-training | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V17-stage-1-projector-pretraining.ipynb) |
| V18 · Stage 1 in code | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V18-stage-1-in-code.ipynb) |
| V19 · Stage 2: visual instruction tuning | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V19-stage-2-instruction-tuning.ipynb) |
| V20 · Stage 2 in code | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V20-stage-2-in-code.ipynb) |
| V21 · Decoding | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V21-decoding.ipynb) |
| V22 · Evaluating a VLM | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V22-evaluating-a-vlm.ipynb) |
| V23 · Object hallucination | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V23-object-hallucination.ipynb) |
| V24 · Attention maps and occlusion | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V24-attention-and-occlusion.ipynb) |
| V25 · VLM architectures | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V25-vlm-architectures.ipynb) |
| V26 · From tiny to real | Explore · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vlm/notebooks/V26-from-tiny-to-real.ipynb) |

## Tiny MoE

A mixture-of-experts language model built from scratch and kept small: Troupe has eight experts in every layer and a router that chooses two of them for each token. It writes a short scene, draws the scene's guest and plays a tune. The notebooks build it part by part, train its first 1,200 steps, test what its experts do, and open a real mixture, IBM's Granite. Each notebook re-measures or rebuilds what its video says, and each number it prints is checked by an `assert` against the course's records. Each notebook's **Setup** cell clones this repository in Colab, or finds it from the notebook's own folder; a notebook that reads Troupe's trained weights downloads them from the release `tiny-moe-weights-v1` and checks their sha256. X9 is the exception to the asserts: it trains Troupe's first 1,200 steps on a free Colab GPU and sets its own run beside the course's. Every other notebook runs on a CPU (its badge gives the time).

| Module | | Open |
|---|---|---|
| X2 · Total and active parameters | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X2-stored-and-awake.ipynb) |
| X3 · The router: eight scores, top-2 | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X3-choose-two.ipynb) |
| X4 · The weighted sum, and the layer in code | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X4-build-a-mixture.ipynb) |
| X5 · Train a router, live | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X5-train-a-router.ipynb) |
| X6 · Expert collapse and the load balancing loss | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X6-balance-the-work.ipynb) |
| X7 · The data: one vocabulary, three kinds of sequence | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X7-write-the-performance.ipynb) |
| X8 · The whole model in code | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X8-assemble-troupe.ipynb) |
| X9 · Train Troupe: the run, and your own | Build · GPU-optional | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X9-train-your-own.ipynb) |
| X10 · Token or context: what the router follows | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X10-same-letter-three-jobs.ipynb) |
| X11 · Removing one expert (ablation) | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X11-send-an-expert-home.ipynb) |
| X12 · A mixture against two dense models | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X12-race-three-models.ipynb) |
| X13 · What one token costs at inference | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X13-pocket-theatre.ipynb) |
| X14 · Routing by token id | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X14-fire-the-router.ipynb) |
| X15 · Fine-grained experts | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X15-divide-the-budget.ipynb) |
| X16 · Shared experts | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X16-always-awake.ipynb) |
| X17 · Balancing with a selection bias | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X17-balance-without-a-loss.ipynb) |
| X18 · Sorting tokens for speed | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X18-sort-the-tokens.ipynb) |
| X19 · Expert capacity | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X19-expert-capacity.ipynb) |
| X20 · Upcycling a dense model | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X20-grow-a-mixture.ipynb) |
| X21 · Reading a model's config | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X21-read-the-settings.ipynb) |
| X22 · Open Granite | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X22-open-granite.ipynb) |
| X23 · What did the experts learn? | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X23-what-did-the-experts-learn.ipynb) |
| X24 · Beyond RAM | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X24-beyond-ram.ipynb) |
| X25 · From a Transformer block to a mixture-of-experts block | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X25-transformer-block-to-moe-block.ipynb) |
| X26 · The forward pass, end to end | Explore · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X26-the-forward-pass.ipynb) |
| X27 · The expert: a gated feed-forward network | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X27-the-expert.ipynb) |
| X28 · The loss, and where the gradient goes | Explore · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X28-where-the-gradient-goes.ipynb) |
| X29 · The training loop in code | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X29-the-training-loop-in-code.ipynb) |
| X30 · How the experts came to matter | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X30-how-the-experts-came-to-matter.ipynb) |
| X31 · Mixture-of-experts architectures, 1991 to today | Explore · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-moe/notebooks/X31-moe-architectures.ipynb) |

## Tiny VLA

A vision-language-action model (VLA), built from scratch and kept small: a camera picture and a sentence go in, and the robot's next moves come out. Its bench is a simulated table with four enamel badges, two trays and a magnet. Each notebook runs one step of the course's own code there. Each notebook re-measures or rebuilds what its video says, and each number it prints is checked by an `assert` against the course's records. Each notebook's **Setup** cell clones the labs in Colab, or finds them from its own folder, then downloads the weights files it reads from the release `tiny-vla-weights-v1` into a `weights/` folder beside the labs, each checked by its sha256; a file already there is only checked. Each runs on a CPU (its badge gives the time).

| Module | | Open |
|---|---|---|
| A1 · The machine that refuses to let go | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A1-the-machine-that-refuses-to-let-go.ipynb) |
| A2 · From pictures and words to actions | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A2-from-pictures-and-words-to-actions.ipynb) |
| A3 · Build the badge bench | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A3-build-the-badge-bench.ipynb) |
| A4 · Record the demonstrator, lock away the exam | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A4-record-the-demonstrator.ipynb) |
| A5 · Pixels to tokens | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A5-pixels-to-tokens.ipynb) |
| A5a · Three ways in, one row | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A5a-three-ways-in-one-row.ipynb) |
| A5c · Old plus update | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A5c-old-plus-update.ipynb) |
| A6 · Tie the words to a badge and a tray | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A6-tie-the-words-to-a-badge-and-a-tray.ipynb) |
| A6b · Change a learned number | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A6b-change-a-learned-number.ipynb) |
| A7 · Teach it to point | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A7-teach-it-to-point.ipynb) |
| A8 · Give it a body | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A8-give-it-a-body.ipynb) |
| A9 · Predict eight moves directly | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A9-predict-eight-moves-directly.ipynb) |
| A10 · Moves as tokens | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A10-moves-as-tokens.ipynb) |
| A11 · The missing release | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A11-the-missing-release.ipynb) |
| A12 · From noise to a run of moves | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A12-from-noise-to-a-run-of-moves.ipynb) |
| A12a · One arrow a lesson | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A12a-one-arrow-a-lesson.ipynb) |
| A13 · The action expert, layer by layer | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A13-the-action-expert-layer-by-layer.ipynb) |
| A14 · Flow time and robot time | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A14-flow-time-and-robot-time.ipynb) |
| A14b · Three trainings, one family tree | Build · CPU+ ≤15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A14b-three-trainings-one-family-tree.ipynb) |
| A15 · The live loop in the browser | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A15-the-live-loop-in-the-browser.ipynb) |
| A16 · The exam | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A16-the-exam.ipynb) |
| A17 · SmolVLA's eyes and language part | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A17-smolvlas-eyes-and-language-part.ipynb) |
| A18 · Inside its action expert | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A18-inside-its-action-expert.ipynb) |
| A19 · Settings that bite | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A19-settings-that-bite.ipynb) |
| A20 · The family map, and how to read a new paper | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A20-the-family-map.ipynb) |
| A21 · Fine-tune a real one | Build · CPU ≤5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gkiri/tiny_repo/blob/main/tiny-vla/notebooks/A21-fine-tune-a-real-one.ipynb) |

## What is here

- `tiny-transformer/notebooks/`: the notebooks, committed with their outputs. `T8-train-your-own.ipynb` is the
  train-it-yourself notebook.
- `tiny-transformer/requirements.txt`: what T8 installs (lower bounds; Colab's preinstalled versions satisfy them).
  `tiny-transformer/notebooks/requirements.txt` pins the exact versions the course ran.
- `tiny-transformer/model/`: our tiny transformer's trained numbers (`prompter.json`, run prompter-r1, and the file the run
  saved them in, `prompter-r1-best.pt`, which T5 opens), its `prompter_model.py`, config, model card and the run's training log
  (`prompter-r1-train.json`, the curve T8 draws yours against).
- `tiny-transformer/data/tinyshakespeare.txt`: Tiny Shakespeare (from karpathy/char-rnn; the plays are in the public domain)
  and its datasheet.
- `tiny-llm/notebooks/L14-train-your-own.ipynb`: train your own Phyll, the Tiny LLM courses' cactus (Lesson 14 of the
  Advanced course), with `tiny-llm/requirements.txt`.
- `tiny-llm/data/`: Phyll's chats (`train.jsonl.gz`, `eval.jsonl.gz`), its tokenizer and their datasheet (`PHYLL_CHATS.md`).
- `tiny-llm/model/`: `model.py`, Phyll's model code, and `phyll-record.json`, Phyll's recorded training and the finished
  Phyll's scores, which the notebook draws your run against.
- `tiny-vit/notebooks/`: Tiny ViT's 25 notebooks, D1 to D25, committed with their outputs, and their `requirements.txt`.
- `training/doodlevit/`: DoodleViT's code (`model.py`, the whole model; `data.py`, which loads the images; `engine.py`, the
  training loop; `visualize.py`; `baselines.py`, the two rival models of D24), the trained model and its run's records (`pin/`:
  `model.pt`, `config.json`, `history.csv`, `PIN.json`, `summary.json`, `test-metrics.json`), and `labdata/`: the 5,000
  validation images (`val.npz`, checked against `manifest.json`), 200 car images from outside the ten classes (D16), the
  weights before training and after epochs 1 and 5 (`replay-epoch00.pt`, `replay-epoch01.pt`, `replay-epoch05.pt`, for D18 to
  D21), the two rival models' weights (`baseline-linear.pt`, `baseline-cnn.pt`, for D24) and the dataset's `ATTRIBUTION.txt`.
- `tiny-diffusion/notebooks/`: Tiny Diffusion's notebooks, committed with their outputs, and their `requirements.txt`; the
  code, records and facts they read keep their course paths (`training/tiny_diffusion/`, `content/courses/`).
- `tiny-vlm/notebooks/`: Tiny VLM's notebooks, committed with their outputs, and their `requirements.txt`; the code, records and facts they read keep their course paths (`training/tiny_vlm/`, `content/courses/tiny-vlm/facts/`, `src/specimen/tiny-vlm/lab/data/`).
- `training/tiny_vlm/`: the course's model code (`model.py`, `vision_encoder.py`, `projector.py`, `llm.py`, `generate.py`, and the training code of `stage1.py`, `stage2.py`, `sequence.py` and `pretrain_encoder.py`), its stored records and pictures (`pin/`, without the weights), the labs subset (`labs-subset/`: 2,000 training pictures with their ground truth and rows) and V22's grader audit (`audit/judge_audit_4/`). The weights are the release `tiny-vlm-weights-v1`: `pin/weights-release.json` lists each file's URL and sha256.
- `tiny-moe/notebooks/`: Tiny MoE's notebooks, committed with their outputs, and their `requirements.txt`; the code, records and facts they read keep their course paths (`training/tiny_moe/`, `content/courses/tiny-moe/notebooks/data/`).
- `tiny-moe/data/` and `tiny-moe/model/`: what X9 downloads: the training rows of the course's first 1,200 steps, the held-back rows, the vocabulary's merges and the course's own run as numbers (`troupe-s1-record.json`). The weights are the release `tiny-moe-weights-v1`: `training/tiny_moe/weights-release.json` gives the file's URL and sha256. The rows of the whole run, for X9's `QUICK = False`, are the release `tiny-moe-rows-v1` (374 MB): `training/tiny_moe/rows-release.json` lists each file's size and sha256.
- `tiny-vla/notebooks/`: Tiny VLA's notebooks, committed with their outputs, and their `requirements.txt`; the code, records and facts they read keep their course paths (`training/tiny_vla/`, `content/courses/tiny-vla/` (facts and recordings), `docs/track1/tiny-vla/runs/`).
- `MANIFEST.json`: every file's sha256 and the course commit it was published from.

## Licences

Code (`*.py`, notebook code cells): MIT, see `LICENSE`. Data, model numbers and prose: CC BY 4.0, see `LICENSE-DATA.md`. For Tiny ViT's files, see the Tiny ViT section of `LICENSE-DATA.md`. For Tiny Diffusion's third-party data, see the Tiny Diffusion section of `LICENSE-DATA.md`. For Tiny VLM's third-party data, see the Tiny VLM section of `LICENSE-DATA.md`. For Tiny MoE's third-party data, see the Tiny MoE section of `LICENSE-DATA.md`.
These files are published from the course repository by its own tooling; please report problems there rather than editing here.
