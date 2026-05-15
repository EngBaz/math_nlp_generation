"""Skeleton inference + evaluation pipeline.

Two modes (mutually exclusive):

    python run.py --data data/test.jsonl
    python run.py --prompt 3344x1119

The pipeline is::

    text     = format_prompt(a, b)             # canonical data side
    pre      = transform.preprocess(text)      # placeholder: identity
    tokens   = tokenizer.encode(pre)           # placeholder: identity
    pred     = model.predict(tokens)           # placeholder: random integer
    detoked  = tokenizer.decode(pred)          # placeholder: identity
    out      = transform.postprocess(detoked)  # placeholder: identity

Replace any of ``Transform`` / ``Tokenizer`` / ``Model`` with real
implementations to turn this skeleton into a working LLM-based
multiplier.
"""

import argparse
import re
from pathlib import Path

from math_nlp import (
    exact_match_accuracy,
    format_prompt,
    load_jsonl,
)


def _load_approach(approach: str):
    """Return (Transform, Tokenizer, Model) classes for the chosen approach.

    placeholder -- original skeleton (random output, runs end-to-end).
    baseline    -- frozen GPT-2 with few-shot prompting.  Requires
                   `pip install transformers`.  Expected accuracy: ~0 %.
    scratchpad  -- small transformer trained from scratch on long-
                   multiplication scratchpad sequences.  Run train.py first.
    """
    if approach == "baseline":
        from math_nlp.approaches.baseline import Model, Tokenizer, Transform
    elif approach == "scratchpad":
        from math_nlp.approaches.scratchpad import Model, Tokenizer, Transform
    elif approach == "finetune_gpt2":
        from math_nlp.approaches.finetune_gpt2 import Model, Tokenizer, Transform
    else:  # placeholder (default)
        from math_nlp import Model, Tokenizer, Transform
    return Transform, Tokenizer, Model


PROMPT_RE = re.compile(r"^(\d+)x(\d+)=?$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", type=Path, help="JSONL file to evaluate on")
    g.add_argument(
        "--prompt",
        type=str,
        help="single inference, format: AxB or AxB=",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--approach",
        choices=["placeholder", "baseline", "scratchpad", "finetune_gpt2"],
        default="placeholder",
        help="which approach to use (default: placeholder)",
    )
    return p.parse_args()


def infer(
    transform: Transform,
    tokenizer: Tokenizer,
    model: Model,
    prompt_text: str,
) -> str:
    pre_text = transform.preprocess(prompt_text)
    tokens = tokenizer.encode(pre_text)
    pred_tokens = model.predict(tokens)
    pred_text = tokenizer.decode(pred_tokens)
    return transform.postprocess(pred_text)


def run_eval(
    data_path: Path,
    transform: Transform,
    tokenizer: Tokenizer,
    model: Model,
) -> None:
    rows = load_jsonl(data_path)
    preds = [infer(transform, tokenizer, model, row["prompt"]) for row in rows]
    targets = [row["completion"] for row in rows]

    acc = exact_match_accuracy(preds, targets)
    correct = sum(p == t for p, t in zip(preds, targets))
    print(f"exact-match accuracy : {acc:.4f}  ({correct}/{len(rows)})")

    # Digit-level accuracy: pad both strings to the same length (right-aligned),
    # then count matching digit positions across all examples.
    total_digits = 0
    correct_digits = 0
    for pred, target in zip(preds, targets):
        length = max(len(pred), len(target))
        pred_pad = pred.zfill(length)
        target_pad = target.zfill(length)
        correct_digits += sum(a == b for a, b in zip(pred_pad, target_pad))
        total_digits += length
    digit_acc = correct_digits / total_digits if total_digits else 0.0
    print(f"digit-level accuracy : {digit_acc:.4f}  ({correct_digits}/{total_digits})")

    wrong = [
        (row["prompt"], pred, row["completion"])
        for row, pred in zip(rows, preds)
        if pred != row["completion"]
    ]
    if wrong:
        print("sample errors:")
        for prompt, pred, target in wrong[:5]:
            print(f"  {prompt}{pred}   (expected {target})")


def run_prompt(
    prompt: str,
    transform: Transform,
    tokenizer: Tokenizer,
    model: Model,
) -> None:
    m = PROMPT_RE.match(prompt)
    if not m:
        raise SystemExit(f"--prompt must look like 'AxB' or 'AxB=', got: {prompt!r}")
    a, b = int(m.group(1)), int(m.group(2))
    prompt_text = format_prompt(a, b)
    pred = infer(transform, tokenizer, model, prompt_text)
    print(f"prompt:     {prompt_text}")
    print(f"prediction: {pred}")


def main():
    args = parse_args()
    Transform, Tokenizer, Model = _load_approach(args.approach)
    transform = Transform()
    tokenizer = Tokenizer()
    model = Model(seed=args.seed)

    if args.data is not None:
        run_eval(args.data, transform, tokenizer, model)
    else:
        run_prompt(args.prompt, transform, tokenizer, model)


if __name__ == "__main__":
    main()
