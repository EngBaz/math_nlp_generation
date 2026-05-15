"""Fine-tuning script for GPT-2 on scratchpad multiplication sequences.

Trains GPT-2 (124 M parameters) on the same scratchpad format used by
scratchpad.py.  Unlike train.py (which trains a 3-16 M param custom model),
this script fine-tunes a pre-trained language model.

Expected training time (RTX 5060 8 GB):
    ~5-10 minutes per epoch with batch-size 16 on 90 K examples.
    10 epochs is usually enough to see meaningful improvement over the frozen
    baseline; 30-50 epochs may be needed for high accuracy.

Usage:
    python train_finetune.py --epochs 10 --batch-size 16 --lr 5e-5
    python train_finetune.py --epochs 20 --batch-size 16 --lr 2e-5 --resume
"""

import argparse
import json
from pathlib import Path

import torch
from math_nlp.approaches.finetune_gpt2 import Transform
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

_CHECKPOINT = Path("checkpoints") / "finetune_gpt2.pt"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ScratchpadDataset(Dataset):
    """Reads JSONL pairs and converts each to a scratchpad token sequence."""

    def __init__(self, path: Path, tokenizer):
        self._samples: list[list[int]] = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                prompt = row["prompt"]  # e.g. "1222x3399="
                a_str, rest = prompt.split("x")
                b_str = rest.rstrip("=")
                a, b = int(a_str), int(b_str)
                seq = Transform.make_scratchpad(a, b)
                self._samples.append(tokenizer.encode(seq))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx) -> list[int]:
        return self._samples[idx]


def collate_fn(batch: list[list[int]], pad_id: int) -> torch.Tensor:
    max_len = max(len(x) for x in batch)
    padded = [x + [pad_id] * (max_len - len(x)) for x in batch]
    return torch.tensor(padded, dtype=torch.long)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.eos_token_id

    print("Loading GPT-2 (124 M) ...")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)

    _CHECKPOINT.parent.mkdir(exist_ok=True)
    if args.resume and _CHECKPOINT.exists():
        state = torch.load(_CHECKPOINT, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Resumed from {_CHECKPOINT}")

    dataset = ScratchpadDataset(Path(args.data), tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    if args.resume and _CHECKPOINT.exists():
        # OneCycleLR cannot restart; use cosine annealing when resuming.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs * len(loader)
        )
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            steps_per_epoch=len(loader),
            epochs=args.epochs,
        )

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            # Mask padding so it does not contribute to the loss.
            attention_mask = (batch != pad_id).long()
            labels = batch.clone()
            labels[labels == pad_id] = -100  # -100 is ignored by CrossEntropyLoss
            # HuggingFace handles the causal (next-token) shift internally.
            outputs = model(
                input_ids=batch,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch:3d}/{args.epochs}  loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), _CHECKPOINT)
            print(f"  → checkpoint saved  (best loss {best_loss:.4f})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--epochs", type=int, default=10, help="number of training epochs (default: 10)"
    )
    p.add_argument(
        "--batch-size", type=int, default=16, help="per-GPU batch size (default: 16)"
    )
    p.add_argument(
        "--lr", type=float, default=5e-5, help="peak learning rate (default: 5e-5)"
    )
    p.add_argument(
        "--data",
        default="data/train.jsonl",
        help="training JSONL file (default: data/train.jsonl)",
    )
    p.add_argument(
        "--resume", action="store_true", help="resume from existing checkpoint"
    )
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
