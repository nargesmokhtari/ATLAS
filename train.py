import argparse
import math
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen
import torch
import torch.nn.functional as F
from model.atlas import ATLAS, Config
from memory.omega import omega, read

# Set chunk=1 to evaluate gradients at every step.
CONFIG = Config(dim=64, layers=2, heads=4, key=4, degree=2, window=4, chunk=16)
LENGTH, BATCH, ACCUMULATION = 128, 4, 4
LR = 3e-4
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def dataset(path):
    if path is None:
        path = Path("input.txt")
        if not path.exists():
            files = list(Path("/./input").rglob("input.txt"))
            if len(files) == 1:
                path = files[0]
            elif files:
                raise ValueError("Choose one file with --data /path/to/input.txt")
            else:
                try:
                    with urlopen(URL, timeout=40) as response:
                        text = response.read().decode("utf8")
                    if not text.startswith("First Citizen:"):
                        raise ValueError("Unexpected dataset response")
                    path.write_text(text, encoding="utf8")
                except Exception as error:
                    raise RuntimeError(
                        "Try Again"
                    ) from error
    text = path.read_text(encoding="utf8")
    a, b = int(0.90 * len(text)), int(0.95 * len(text))
    chars = "".join(sorted(set(text[:a])))
    ids = {ch: i for i, ch in enumerate(chars)}
    if set(text[a:]) - set(chars):
        raise ValueError("All characters must occur in the training split.")
    tokens = torch.tensor([ids[ch] for ch in text])
    if min(a, b - a, len(text) - b) <= LENGTH:
        raise ValueError("Text is too short for this sequence length.")
    return chars, tokens[:a], tokens[a:b], tokens[b:]


@torch.no_grad()
def evaluate(model, split, limit=None):
    model.eval()
    total, count = 0.0, 0
    device = next(model.parameters()).device
    for i, batch in enumerate(split.unfold(0, LENGTH + 1, LENGTH).split(BATCH)):
        if limit is not None and i >= limit:
            break
        batch = batch.to(device)
        logits, _ = model(batch[:, :-1])
        y = batch[:, 1:].flatten()
        total += F.cross_entropy(logits.flatten(0, 1), y, reduction="sum").item()
        count += y.numel()
    if limit is None and count < len(split) - 1:
        tail = split[count:].to(device)
        logits, _ = model(tail[None, :-1])
        total += F.cross_entropy(logits[0], tail[1:], reduction="sum").item()
        count += tail.numel() - 1
    return total / count


@torch.no_grad()
def generate(model, chars, prompt="ROMEO:", length=120):
    model.eval()
    if not set(prompt) <= set(chars):
        prompt = chars[0]
    x = torch.tensor([[chars.index(ch) for ch in prompt]], device=next(model.parameters()).device)
    state = None
    for _ in range(length):
        logits, state = model(x, state)
        x = torch.multinomial((logits[:, -1] / 0.8).softmax(-1), 1)
        prompt += chars[x.item()]
    return prompt


def check():
    cfg = Config(layers=1, chunk=3, window=5, dropout=0.0)
    model = ATLAS(cfg, 65).double()
    memory = model.blocks[0].mixer.memory
    weights = memory.reset(2).weights
    k, v = torch.randn(2, 2, cfg.heads, 9, cfg.width, dtype=torch.double)
    gates = torch.rand(2, cfg.heads, 5, 5, dtype=torch.double)
    gradients = omega(weights, k, v, gates)
    for i in range(5):
        e = read(weights, k[:, :, i : i + 5]) - v[:, :, i : i + 5]
        loss = (e.square().sum(-1) * gates[:, :, i]).sum()
        for got, want in zip(gradients, torch.autograd.grad(loss, weights)):
            torch.testing.assert_close(got[:, :, i], want, atol=1e-10, rtol=1e-10)
    ids = torch.randint(65, (2, 11))
    full, _ = model(ids)
    F.cross_entropy(full[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        first, state = model(ids[:, :4])
        suffix, _ = model(ids[:, 4:], state)
        torch.testing.assert_close(torch.cat([first, suffix], 1), full)
        ids[:, 5:] = 0
        torch.testing.assert_close(model(ids)[0][:, :5], full[:, :5])
    print("Omega gradients, backward, streaming and causality")


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chars, train_ids, val_ids, test_ids = dataset(args.data)
    model = ATLAS(CONFIG, len(chars)).to(device)
    print(device, sum(p.numel() for p in model.parameters()), "parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    rng = torch.Generator().manual_seed(42)
    best = float("inf")
    warmup = min(200, args.steps // 5)
    for step in range(1, args.steps + 1):
        progress = (step - warmup - 1) / max(1, args.steps - warmup)
        scale = step / warmup if step <= warmup else 0.5 * (1 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = LR * scale
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(ACCUMULATION):
            idx = torch.randint(len(train_ids) - LENGTH, (args.batch, 1), generator=rng)
            batch = train_ids[idx + torch.arange(LENGTH + 1)].to(device)
            logits, _ = model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()) / ACCUMULATION
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 10 == 0:
            print(f"Step {step}   train {total.item():.4f}", flush=True)
        if step % 100 == 0 or step == args.steps:
            val = evaluate(model, val_ids, limit=10)
            print(f"Step {step}   validation sample {val:.4f}", flush=True)
            payload = dict(model=model.state_dict(), config=asdict(CONFIG), chars=chars, step=step)
            torch.save(payload, "last.pt")
            if val < best:
                best = val
                torch.save(payload, "best.pt")
    model.load_state_dict(torch.load("best.pt", map_location=device, weights_only=True)["model"])
    val = evaluate(model, val_ids)
    test = evaluate(model, test_ids)
    print(
        f"Validation {val:.4f}   test {test:.4f}   character PPL {math.exp(test):.3f}   BPC {test/math.log(2):.3f}"
    )
    print(generate(model, chars))
    if device.type == "cuda":
        print(f"Peak allocated {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("--steps and --batch must be positive")
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        torch.set_num_threads(2)
    if args.check:
        check()
    else:
        train(args)
