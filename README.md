# ATLAS in PyTorch

A three-file PyTorch implementation of ATLAS for character-level language modeling. It uses the Omega rule to update neural memory at test time and a Muon-style optimizer to control each update.

[Paper · Behrouz et al., ICML 2026](https://proceedings.mlr.press/v306/behrouz26b.html) · [arXiv](https://arxiv.org/abs/2505.23735) · [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

This independent implementation uses a small model so you can trace a memory update, change the learning rule and run experiments on a single device.

## Quick start

Run these commands from the directory containing `train.py`. Use Python 3.10+ and PyTorch 2.4+. Skip the installation command if PyTorch is already installed.

```bash
python -m pip install torch
python train.py --check
python train.py --steps 100 --batch 4
```

The offline check compares analytical Omega gradients with PyTorch autograd, checks the backward pass, and tests causality and state continuity across a split input. A successful check prints `PASS: Omega gradients, backward, streaming and causality`.

Training automatically uses CUDA when available and falls back to CPU. The script first looks for `input.txt` in the working directory, then for a single matching file under `/kaggle/input`. If neither is present, it downloads Tiny Shakespeare. To select a UTF-8 corpus explicitly, run `python train.py --data path/to/input.txt`.

### Kaggle

Extract the project under `/kaggle/working`. In a notebook cell, run

```python
%cd /kaggle/working/ATLAS-Simple
!python train.py --check
!python train.py --steps 100 --batch 4
```

Enable Internet for the first download or attach the dataset and pass its path with `--data`. If GPU memory is limited, try `--batch 1`. Evaluation uses the separate `BATCH` constant in `train.py`.

## How the memory works

Each layer projects the input into queries, keys and values. A causal convolution mixes four consecutive positions. The model normalizes queries and keys and expands them into polynomial features. With four input coordinates and degree two, the memory receives 15 features per head.

Each head maintains a two-layer residual MLP. At position $t$, the **Omega rule** measures how well that MLP predicts the values of the most recent $c$ key–value pairs. A learned gate weights each pair.

$$
\mathcal L_t(W) = \sum_{i=\max(1,t-c+1)}^t \gamma_i^{(t)}
\left\|M_W(\phi(k_i))-v_i\right\|_2^2
$$

The model computes the gradient $G_t$ at the start-of-chunk memory weights. It updates momentum, applies Newton–Schulz to each momentum matrix, then reads from the updated memory.

$$
S_t = \theta_t S_{t-1} + G_t, \qquad
W_t = \alpha_t W_{t-1} - \eta_t\,\mathrm{NS}_5(S_t)
$$

Here $\alpha_t$ controls retention, $\theta_t$ controls momentum, and $\eta_t$ scales the update. The implementation uses the step-size convention in Equations 8–9 of the ICML paper. During training, AdamW differentiates the next-character loss through these memory updates.

**Window size and chunk size control different things.** With `window=4` and `chunk=16`, each update uses up to four pairs, and the 16 positions in a chunk share one reference for gradient evaluation. The next chunk re-evaluates the preceding three pairs at its new reference. Set `chunk=1` for fully sequential updates, or `window=1` to study a single-pair objective.

## Code map

| File | What to look for |
|---|---|
| [memory/omega.py](memory/omega.py) | Residual MLP, Omega gradients, momentum, Newton–Schulz and state updates |
| [model/atlas.py](model/atlas.py) | Polynomial features, adaptive gates, causal convolution and language model |
| [train.py](train.py) | Dataset, training loop, checks, evaluation and text generation |

## Default experiment

Run `python train.py` for the default schedule. Edit `CONFIG` at the top of `train.py` for architecture changes.

| Setting | Default |
|---|---|
| Layers / heads / model width | 2 / 4 / 64 |
| Key width / polynomial degree | 4 / 2 |
| Memory MLP per head | 15 → 60 → 15 with GELU and a residual connection |
| Omega window / chunk size | 4 / 16 |
| Newton–Schulz iterations | 5 |
| Sequence length | 128 characters |
| Training batch / accumulation | 4 sequences / 4 microbatches |
| Optimizer updates / peak learning rate | 3,000 / 0.0003 |
| Trainable parameters | 109,452 with the 65-character Tiny Shakespeare vocabulary |

The script splits text chronologically into 90% training, 5% validation and 5% test. Each split must contain more than 128 characters, and all characters must occur in the training split.

## Checkpoints and generation

Every 100 steps and at the final step, the script evaluates up to ten validation batches. It saves the weights with the lowest sampled validation loss to `best.pt` and the most recent evaluated weights to `last.pt`. Runs in the same working directory overwrite these files. Each checkpoint stores the weights, architecture, vocabulary and step number. Optimizer state is omitted.

After training, the best checkpoint is evaluated on both complete held-out splits. The script reports cross-entropy, character perplexity and bits per character, then generates a sample. To generate again without retraining, run this Python snippet from the project directory.

```python
import torch
from model.atlas import ATLAS, Config
from train import generate

checkpoint = torch.load("best.pt", map_location="cpu", weights_only=True)
chars = checkpoint["chars"]
model = ATLAS(Config(**checkpoint["config"]), len(chars))
model.load_state_dict(checkpoint["model"])
print(generate(model, chars, prompt="JULIET:", length=120))
```

For streaming, pass the returned state to the next call with only the new tokens. Reset it to `None` when starting an unrelated sequence.

## Verification and references

Component checks used [atlas-torch](https://github.com/danielquintas8/atlas-torch/tree/b2b7634913391145a9fa5762811f680ef7587e3a), [Atlas](https://github.com/toddwbucy/Atlas/tree/822a1b21435d256a01c5489354f43b2248ee7607) and [Muon](https://github.com/KellerJordan/Muon/tree/f98f1cacc0263b04290753e32be8d498c1efc806). With matched FP64 inputs and five window/chunk configurations, the maximum absolute difference in the Omega gradients was below $5\times10^{-15}$. The upstream Muon routine uses BF16 internally. This project uses FP32 during standard training.

A short CPU run verified training, evaluation, checkpoint loading and generation. Full training on a Kaggle T4 and reproduction of the paper's benchmark results remain unverified.
