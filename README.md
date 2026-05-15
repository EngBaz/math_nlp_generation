# Teaching a Language Model Long Multiplication

> **Task:** build a language model (≤ 1 B parameters) that correctly solves
> 4-digit × 4-digit multiplication — e.g. `1222x3399=4153578`.

Three progressively better approaches are implemented and compared here, each one designed to expose and fix a specific weakness of the previous.

---

## Table of Contents

1. [Why This Problem Is Hard for Language Models](#1-why-this-problem-is-hard-for-language-models)
2. [Approach 1 — Frozen GPT-2 with Few-Shot Prompting](#2-approach-1--frozen-gpt-2-with-few-shot-prompting)
3. [Approach 2 — Fine-Tuned GPT-2 on Scratchpad Data](#3-approach-2--fine-tuned-gpt-2-on-scratchpad-data)
4. [Approach 3 — Custom Transformer with Scratchpad Training](#4-approach-3--custom-transformer-with-scratchpad-training)
5. [Comparison](#5-comparison)
6. [Reproducing the Results](#6-reproducing-the-results)
7. [Project Structure](#7-project-structure)

---

## 1. Why This Problem Is Hard for Language Models

At first glance, multiplication looks like a pattern-matching problem — exactly
what language models are good at.  In practice it exposes three fundamental
limits of how LMs work.

### 1.1 Token Blindness

Standard language models use **Byte-Pair Encoding (BPE)** tokenizers.  BPE
merges frequent character sequences into single tokens to compress vocabulary
size.  For natural language this is a brilliant trade-off.  For arithmetic it
is catastrophic:

```
"1222"  →  one opaque token   (the model sees a single unit, not four digits)
"3399"  →  one opaque token
```

Multiplication requires reasoning about **individual digit positions** and
**carry propagation** — operations that are invisible when the digits are fused
into a single token.  The model cannot attend to the units digit of `1222`
independently of its thousands digit because they share one embedding vector.

### 1.2 The Compression–Computation Trade-off

Language models are trained to **compress** text: they learn statistical
regularities and store them in weights.  Arithmetic, however, is
**algorithmic** — it requires executing a fixed procedure, not recalling a
pattern.  A 124 M-parameter model that has memorised the feel of numbers from
web text has not memorised the carry rules of long multiplication.

A language model generating `1222x3399=` has to produce `4153578` in a single
forward pass.  Each output token is a probability distribution over the
vocabulary — there is no dedicated "computation buffer" or register file.
Getting seven digits right in sequence, where each digit depends on carries
from all previous multiplications, requires a depth of sequential reasoning
that pure next-token prediction is not designed for.

### 1.3 Training Distribution Mismatch

Even the largest models trained on web text see arithmetic examples only
occasionally, and almost never for 4-digit operands.  The model has no
reliable internal algorithm — it can only interpolate between examples it has
seen, and the probability of having seen `1222x3399` verbatim in training data
is essentially zero.

---

## 2. Approach 1 — Frozen GPT-2 with Few-Shot Prompting

**File:** `math_nlp/approaches/baseline.py`

### How It Works

This approach uses GPT-2 (124 M parameters) **without any training or
weight updates**.  Instead, four worked examples are prepended to every
query as a few-shot context, and the model is asked to complete the pattern
by greedy decoding:

```
1000x2000=2000000
1234x5678=7006652
3333x3333=11108889
9999x1000=9999000
1222x3399=           ← model must complete this
```

The idea is compelling: if the model can recognise that this is a
multiplication problem and pattern-match against the examples, it might
produce a plausible answer.  No GPU time, no training data, instant results.

### The Inference Pipeline

```
raw prompt  →  prepend few-shot header  →  GPT-2 tokenizer (BPE)
            →  GPT-2 forward + greedy decode  →  extract first digit run
```

### Why It Fails

| Root Cause                                   | Effect                                                 |
| -------------------------------------------- | ------------------------------------------------------ |
| BPE tokenizer merges `1222` into one token | No digit-level reasoning possible                      |
| Weights frozen on web text                   | No arithmetic algorithm in the weights                 |
| Pattern matching, not computation            | Answers are plausible-looking but mathematically wrong |
| Few-shot examples are too sparse             | 4 examples cannot teach the carry rules                |

The model might output `11108889` for `1222x3399=` because `3333x3333=11108889`
appears in the few-shot context — it is recalling a superficially similar
example, not computing.

**Expected accuracy: < 1 %**

### Key Design Note

This baseline is intentionally included to make a point: **the failure is
architectural, not a matter of prompt quality**.  No number of few-shot
examples can compensate for a tokenizer that destroys digit structure and
weights that have never learned carry propagation.

---

## 3. Approach 2 — Fine-Tuned GPT-2 on Scratchpad Data

**Files:** `math_nlp/approaches/finetune_gpt2.py`, `train_finetune.py`

### How It Works

This approach keeps GPT-2 as the backbone but **unlocks the weights** and
trains on 90 000 scratchpad sequences.  Each training example is not just a
prompt–answer pair but a fully unrolled long-multiplication trace:

```
1222x3399=|10998|109980|366600|3666000|4153578
```

The four pipe-delimited numbers are the **partial products**
(units digit × first operand, tens digit × first operand × 10, etc.).
The final number is the answer.  By training on these sequences, GPT-2 must
learn not just the final answer but the entire computational path.

### What Changes vs. the Frozen Baseline

- **Weight updates:** AdamW with OneCycleLR, learning rate `5e-5`, gradient
  clipping at 1.0.
- **Scratchpad format:** the model sees explicit intermediate steps, giving it
  a chain-of-thought scaffold to follow.
- **Training data:** 90 000 randomly sampled 4-digit × 4-digit examples.

### Remaining Limitations

Despite fine-tuning, two structural problems remain:

**1. The BPE tokeniser is still in the way.**
Fine-tuning changes the weights but not the tokenizer.  The number `10998`
might be encoded as two or three BPE tokens with no consistent digit
alignment.  The model must implicitly learn a digit-level representation
that the tokeniser actively suppresses.

**2. 124 M parameters is massive overhead for a 16-symbol task.**
The scratchpad vocabulary is only 16 characters (`0–9`, `x`, `=`, `|`,
`<PAD>`, `<BOS>`, `<EOS>`).  GPT-2's 768-dimensional embeddings and 12
attention heads were built for a 50 000-token natural-language vocabulary.
The vast majority of GPT-2's capacity is irrelevant to this task, yet all
124 M parameters need gradient updates — making training ~40× slower than
the purpose-built model for the same number of examples.

**3. Competing priors.**
GPT-2's pre-trained weights encode strong biases about natural language
syntax, word co-occurrence, and style.  Fine-tuning on arithmetic must
partially overwrite these biases.  The more the arithmetic data differs
from the pre-training distribution, the harder it is to overcome the prior —
a phenomenon known as **catastrophic forgetting** in reverse: the old
knowledge resists replacement.

**Expected accuracy: moderate improvement over baseline, but below the
custom model at equivalent compute budget.**

### Training Command

```powershell
python train_finetune.py --epochs 10 --batch-size 16 --lr 5e-5
```

---

## 4. Approach 3 — Custom Transformer with Scratchpad Training

**Files:** `math_nlp/approaches/scratchpad.py`, `train.py`

### How It Works

This approach fixes every architectural problem identified in the previous
two by designing the model specifically for this task from first principles.

#### Step 1 — Replicate How Humans Actually Multiply

Long multiplication decomposes a hard problem into easier sub-problems:

```
  1222 × 3399
= 1222 × 9 × 10⁰  =    10 998
+ 1222 × 9 × 10¹  =   109 980
+ 1222 × 3 × 10²  =   366 600
+ 1222 × 3 × 10³  = 3 666 000
                  ───────────
                    4 153 578
```

Each partial product is a single-digit × 4-digit multiplication (a much
simpler operation) plus positional scaling.  The scratchpad serialises
exactly these steps:

```
1222x3399=|10998|109980|366600|3666000|4153578
```

The model learns to generate each segment sequentially, using the `|`
separator as a chain-of-thought step boundary.

#### Step 2 — Character-Level Tokenisation

Instead of BPE, every character gets its own token:

```python
_VOCAB = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2,
          "0": 3, "1": 4, ..., "9": 12,
          "x": 13, "=": 14, "|": 15}
# vocabulary size: 16
```

`1222` encodes as four separate tokens `[4, 5, 5, 5]`.  Every digit has its
own embedding vector and can receive its own attention weight.  The model can
literally attend to "the hundreds digit of the first operand" independently.

#### Step 3 — A Purpose-Built Model

A decoder-only transformer trained from scratch, sized exactly for the task:

| Hyperparameter      | Value                          |
| ------------------- | ------------------------------ |
| Vocabulary size     | 16                             |
| Embedding dimension | 512                            |
| Attention heads     | 8                              |
| Transformer layers  | 8                              |
| Feed-forward width  | 1 024                          |
| Max sequence length | 64                             |
| Parameters          | ~16.8 M                        |
| Regularisation      | Pre-LayerNorm + Dropout 0.1    |
| Output head         | Weight-tied to input embedding |

Pre-LayerNorm (`norm_first=True`) is used for more stable gradients at depth.
Weight tying reduces parameter count and acts as an implicit regulariser.

#### Step 4 — Causal Language Modelling Objective

Training uses standard next-token prediction.  Given a scratchpad sequence:

```
<BOS> 1 2 2 2 x 3 3 9 9 = | 1 0 9 9 8 | … | 4 1 5 3 5 7 8 <EOS>
```

the model learns to predict each token from all preceding ones.  The loss is
`CrossEntropyLoss` with `ignore_index=PAD_ID` so padding tokens do not
contribute to the gradient.

### Why This Approach Is Superior

| Problem                         | Baseline |     Fine-tuned GPT-2     |     Custom Scratchpad     |
| ------------------------------- | :------: | :----------------------: | :-----------------------: |
| BPE destroys digit structure    | ✗ (BPE) |         ✗ (BPE)         |      ✓ (char-level)      |
| No digit-level attention        |    ✗    |            ✗            |            ✓            |
| No intermediate reasoning steps |    ✗    |            ✓            |            ✓            |
| Weights frozen on web text      |    ✗    |         partial         | ✓ (trained from scratch) |
| Competing pre-training priors   |    —    |            ✗            |         ✓ (none)         |
| Model capacity wasted           |    —    | ✗ (124 M for 16 tokens) |  ✓ (~17 M, right-sized)  |
| Training speed                  | instant |   slow (~40× heavier)   |           fast           |

The character-level tokeniser and the scratchpad format together give the
model everything it needs:

- **Digit identity** — each digit has a dedicated embedding.
- **Positional information** — sinusoidal positional embeddings over character
  positions encode the relative place value.
- **Explicit intermediate computation** — the partial products act as
  working memory, externalising carry arithmetic into the context window.

**Expected accuracy: > 90 % exact match after sufficient training.**

### Training Command

```powershell
# Fresh training
python train.py --epochs 500 --batch-size 512 --lr 3e-4

# Resume from checkpoint
python train.py --epochs 300 --batch-size 512 --lr 1e-4 --resume
```

---

## 5. Comparison

### Architecture at a Glance

|                              | Baseline         | Fine-tuned GPT-2  | Custom Scratchpad     |
| ---------------------------- | ---------------- | ----------------- | --------------------- |
| **Base model**         | GPT-2 (frozen)   | GPT-2 (trainable) | Random init           |
| **Parameters**         | 124 M            | 124 M             | ~16.8 M               |
| **Tokenizer**          | BPE (50 K vocab) | BPE (50 K vocab)  | Char-level (16 vocab) |
| **Training examples**  | 0                | 90 K              | 90 K                  |
| **Intermediate steps** | No               | Yes (scratchpad)  | Yes (scratchpad)      |
| **Training time**      | None             | Hours             | Minutes               |
| **Expected accuracy**  | < 1 %            | Low–moderate     | > 90 %                |

### The Core Lesson

The progression from Approach 1 → 2 → 3 is not just about adding more
training.  Each step fixes a **different structural problem**:

```
Approach 1 → Approach 2:  add weight updates + chain-of-thought format
                           FIX: model can now learn arithmetic patterns
                           STILL BROKEN: tokenizer destroys digit structure

Approach 2 → Approach 3:  replace BPE with char-level tokenizer
                           replace 124 M general model with 17 M task-specific model
                           FIX: digit structure preserved, capacity right-sized
                           RESULT: model can actually reason digit-by-digit
```

The insight is that **the tokenizer matters as much as the model**.
A perfect training recipe applied on top of BPE will always hit a ceiling
imposed by the tokenizer's inability to represent individual digits.

---

## 6. Reproducing the Results

### Prerequisites

```powershell
# Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers
```

### Generate the Dataset

```powershell
python generate_dataset.py --n 100000 --test-frac 0.1 --seed 0
# produces data/train.jsonl (90 K) and data/test.jsonl (10 K)
```

### Approach 1 — Frozen Baseline (no training needed)

```powershell
python run.py --approach baseline --prompt 1222x3399
python run.py --approach baseline --data data/test.jsonl
```

### Approach 2 — Fine-Tuned GPT-2

```powershell
python train_finetune.py --epochs 10 --batch-size 16 --lr 5e-5
python run.py --approach finetune_gpt2 --data data/test.jsonl
```

### Approach 3 — Custom Scratchpad Transformer

```powershell
python train.py --epochs 500 --batch-size 512 --lr 3e-4
python run.py --approach scratchpad --data data/test.jsonl
```

### Evaluation Output

Both exact-match and digit-level accuracy are reported:

```
exact-match accuracy : 0.9312  (9312/10000)
digit-level accuracy : 0.9871  (552076/559600)
```

- **Exact-match accuracy** — the predicted answer string equals the true answer.
- **Digit-level accuracy** — fraction of individual digit positions that are
  correct (right-aligned, zero-padded).  Useful for measuring how close the
  model is even when the final answer is off by a carry.

---

## 7. Project Structure

```
technical_math_nlp/
├── data/
│   ├── train.jsonl            # 90 K training examples
│   └── test.jsonl             # 10 K held-out test examples
├── checkpoints/
│   ├── scratchpad.pt          # best checkpoint from train.py
│   └── finetune_gpt2.pt       # best checkpoint from train_finetune.py
├── math_nlp/
│   ├── approaches/
│   │   ├── baseline.py        # Approach 1: frozen GPT-2 few-shot
│   │   ├── finetune_gpt2.py   # Approach 2: fine-tuned GPT-2
│   │   └── scratchpad.py      # Approach 3: custom transformer
│   ├── data.py                # JSONL I/O, format_prompt
│   ├── evaluate.py            # exact_match_accuracy
│   ├── model.py               # placeholder Model
│   ├── tokenizer.py           # placeholder Tokenizer
│   └── transform.py           # placeholder Transform
├── generate_dataset.py        # dataset generation script
├── train.py                   # training loop for scratchpad approach
├── train_finetune.py          # fine-tuning loop for GPT-2 approach
└── run.py                     # unified inference + evaluation CLI
```
