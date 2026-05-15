"""Training script for the scratchpad approach.

Trains a small character-level Transformer on scratchpad sequences that
mirror long multiplication (how humans multiply):

    1222x3399=|10998|109980|366600|3666000|4153578
              ^---- model must learn to generate this part ----^

Each '|'-delimited segment is one partial product (a * digit_i(b) * 10^i),
followed by the final answer.  Teaching the model to emit these intermediate
steps dramatically lowers the difficulty of each individual prediction.

Usage
-----
    # Step 1 - generate data (do this once)
    python generate_dataset.py --n 100000 --test-frac 0.1 --seed 0

    # Step 2 - train
    python train.py --data data/train.jsonl --epochs 50 --batch-size 512

    # Step 3 - evaluate
    python run.py --approach scratchpad --data data/test.jsonl

    # Step 4 - single inference
    python run.py --approach scratchpad --prompt 3344x1119
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from math_nlp.approaches.scratchpad import (
    _CHECKPOINT,
    _VOCAB,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    Transform,
    TransformerLM,
)
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ScratchpadDataset(Dataset):
    """Loads a JSONL multiplication file and converts each row into a
    full scratchpad token sequence (BOS + chars + EOS).

    Each row has the form:  {"prompt": "1222x3399=", "completion": "4153578"}
    """

    def __init__(self, path: Path, max_len: int = 64):
        transform = Transform()
        self.sequences: list[list[int]] = []
        skipped = 0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)

                # Parse operands from prompt "AxB="
                prompt = row["prompt"]
                a_str, rest = prompt.split("x")
                b_str = rest.rstrip("=")
                a, b = int(a_str), int(b_str)

                # Build full scratchpad string and tokenise
                seq_str = transform.make_scratchpad(a, b)
                tokens = (
                    [BOS_ID] + [_VOCAB[c] for c in seq_str if c in _VOCAB] + [EOS_ID]
                )

                if len(tokens) > max_len:
                    skipped += 1
                    continue

                self.sequences.append(tokens)

        if skipped:
            print(f"  [info] skipped {skipped} sequences longer than {max_len} tokens")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> list[int]:
        return self.sequences[idx]


def collate_fn(batch: list[list[int]]) -> torch.Tensor:
    """Pad sequences in a batch to the same length."""
    max_len = max(len(s) for s in batch)
    padded = [s + [PAD_ID] * (max_len - len(s)) for s in batch]
    return torch.tensor(padded, dtype=torch.long)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ── data ──────────────────────────────────────────────────────────────
    dataset = ScratchpadDataset(args.data)
    print(f"Training examples : {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # ── model ─────────────────────────────────────────────────────────────
    model = TransformerLM().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters  : {n_params:,}")

    best_loss = float("inf")
    if args.resume and _CHECKPOINT.exists():
        state = torch.load(_CHECKPOINT, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Resumed from checkpoint: {_CHECKPOINT}")
        # Estimate best_loss from checkpoint so we keep saving on improvement
        best_loss = 0.0  # will be updated after first epoch
    elif args.resume:
        print(
            f"[warning] --resume set but no checkpoint found at {_CHECKPOINT}, starting fresh."
        )

    # ── optimiser & schedule ──────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(loader)

    if args.resume:
        # CosineAnnealingLR is restartable; OneCycleLR is not.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=args.lr / 100
        )
        best_loss = float("inf")  # re-evaluate from fresh run of epochs
    else:
        # OneCycleLR: 10 % linear warmup then cosine decay.
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="cos",
        )

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    # ── epoch loop ────────────────────────────────────────────────────────
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for batch in loader:
            batch = batch.to(device)

            # Standard LM objective: predict token t+1 given tokens 0..t
            x = batch[:, :-1]  # input  (B, T-1)
            y = batch[:, 1:]  # target (B, T-1)

            logits = model(x)  # (B, T-1, V)
            loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch + 1:3d}/{args.epochs}  loss={avg_loss:.4f}  lr={lr_now:.2e}"
        )

        # ── checkpoint on improvement ──────────────────────────────────
        if avg_loss < best_loss:
            best_loss = avg_loss
            _CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), _CHECKPOINT)
            print(f"  → checkpoint saved  (best loss={best_loss:.4f})")

    print(f"\nTraining complete.  Best loss: {best_loss:.4f}")
    print(f"Checkpoint: {_CHECKPOINT}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/train.jsonl"),
        help="path to training JSONL (default: data/train.jsonl)",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="number of training epochs (default: 50)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="mini-batch size (default: 512)",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="peak learning rate for OneCycleLR (default: 3e-4)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="load existing checkpoint and continue training from it",
    )
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
