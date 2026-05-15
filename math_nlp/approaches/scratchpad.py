import re
from pathlib import Path

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
_SPECIAL = ["<PAD>", "<BOS>", "<EOS>"]
_CHARS = list("0123456789x=|")
_VOCAB = {tok: i for i, tok in enumerate(_SPECIAL + _CHARS)}
_IVOCAB = {i: tok for tok, i in _VOCAB.items()}

PAD_ID = _VOCAB["<PAD>"]
BOS_ID = _VOCAB["<BOS>"]
EOS_ID = _VOCAB["<EOS>"]
VOCAB_SIZE = len(_VOCAB)  # 16

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class Tokenizer:
    """Character-level tokenizer over the scratchpad vocabulary.

    encode : text -> [BOS, char_id, char_id, ...] (no EOS -- added by train.py
             for full sequences; omitted for inference prompts so the model
             knows it must continue generating).
    decode : token_ids -> text  (strips BOS / PAD / EOS)
    """

    def encode(self, text: str) -> list[int]:
        return [BOS_ID] + [_VOCAB[c] for c in text if c in _VOCAB]

    def decode(self, tokens) -> str:
        out = []
        for t in tokens:
            tok = _IVOCAB.get(int(t), "")
            if tok == "<EOS>":
                break
            if tok in ("<PAD>", "<BOS>"):
                continue
            out.append(tok)
        return "".join(out)


# ---------------------------------------------------------------------------
# Data transform
# ---------------------------------------------------------------------------


class Transform:
    """
    make_scratchpad (static) -- used by train.py to build training sequences.
    preprocess  -- identity: the model was trained on raw "AxB=" prompts.
    postprocess -- extracts the final answer from the generated scratchpad.
    """

    @staticmethod
    def make_scratchpad(a: int, b: int) -> str:
        """Return the full scratchpad training string for a * b.

        Format:  {a}x{b}=|{P0}|{P1}|{P2}|{P3}|{answer}
        where Pi = a * digit_i(b) * 10^i  (least-significant digit first).
        """
        b_digits = str(b)
        partials = [a * int(d) * (10**i) for i, d in enumerate(reversed(b_digits))]
        result = a * b
        parts = [f"{a}x{b}="] + [f"|{p}" for p in partials] + [f"|{result}"]
        return "".join(parts)

    def preprocess(self, text: str) -> str:
        return text

    def postprocess(self, text: str) -> str:
        """Extract the answer: the last pipe-delimited segment that is all digits.

        Generated text looks like: "|10998|109980|366600|3666000|4153578"
        We want the last segment: "4153578".
        """
        for seg in reversed(text.split("|")):
            seg = seg.strip()
            if re.fullmatch(r"\d+", seg):
                return seg
        nums = re.findall(r"\d+", text)
        return nums[-1] if nums else ""


# ---------------------------------------------------------------------------
# Transformer LM
# ---------------------------------------------------------------------------

_MAX_LEN = 64
_D_MODEL = 512
_N_HEADS = 8
_N_LAYERS = 8
_D_FF = 1024


class TransformerLM(nn.Module):
    """Decoder-only Transformer language model (~3.2 M parameters).

    Uses nn.TransformerEncoder with a causal (upper-triangular) attention
    mask -- the standard PyTorch pattern for a decoder-only / GPT-style model.
    Pre-LayerNorm (norm_first=True) for more stable training.
    Weight tying between the token embedding and the output projection head.
    """

    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, _D_MODEL, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(_MAX_LEN, _D_MODEL)
        self.drop = nn.Dropout(0.1)

        layer = nn.TransformerEncoderLayer(
            d_model=_D_MODEL,
            nhead=_N_HEADS,
            dim_feedforward=_D_FF,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=_N_LAYERS, enable_nested_tensor=False
        )
        self.ln_f = nn.LayerNorm(_D_MODEL)
        self.head = nn.Linear(_D_MODEL, VOCAB_SIZE, bias=False)

        self.head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T)  integer token ids
        returns logits : (B, T, vocab_size)
        """
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)  # (1, T)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)

        h = self.drop(self.tok_emb(x) + self.pos_emb(pos))
        h = self.transformer(h, mask=causal_mask)
        h = self.ln_f(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Model (inference wrapper used by run.py)
# ---------------------------------------------------------------------------

_CHECKPOINT = Path(__file__).parent.parent.parent / "checkpoints" / "scratchpad.pt"


class Model:
    """Loads a trained TransformerLM checkpoint and runs greedy generation.

    If no checkpoint is found the model will produce garbage -- run
    train.py first.
    """

    def __init__(self, seed: int = 0):
        self._net = TransformerLM()
        n_params = sum(p.numel() for p in self._net.parameters())
        print(f"TransformerLM  params: {n_params:,}")

        if _CHECKPOINT.exists():
            state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
            self._net.load_state_dict(state)
            print(f"Loaded checkpoint: {_CHECKPOINT}")
        else:
            print(
                f"[WARNING] No checkpoint at {_CHECKPOINT}.\n"
                "          Run  python train.py  before evaluating."
            )
        self._net.eval()

    @torch.no_grad()
    def predict(self, tokens: list[int]) -> list[int]:
        """Greedy autoregressive decoding.

        Feeds the prompt tokens to the model, then samples the argmax token
        at each step until EOS or max_seq_len is reached.
        Returns only the newly generated tokens (not the prompt).
        """
        ids = list(tokens)
        prompt_len = len(ids)

        for _ in range(_MAX_LEN - prompt_len):
            x = torch.tensor([ids], dtype=torch.long)
            logits = self._net(x)  # (1, T, V)
            next_id = int(logits[0, -1].argmax())
            if next_id in (EOS_ID, PAD_ID):
                break
            ids.append(next_id)

        return ids[prompt_len:]
