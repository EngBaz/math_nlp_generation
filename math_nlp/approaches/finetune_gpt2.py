import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_CHECKPOINT = Path(__file__).parent.parent.parent / "checkpoints" / "finetune_gpt2.pt"


# ---------------------------------------------------------------------------
# Data transform  (same scratchpad format as scratchpad.py)
# ---------------------------------------------------------------------------


class Transform:
    """Builds scratchpad training sequences; pre/post-processes inference text.

    The scratchpad format is identical to the custom transformer approach:
        {a}x{b}=|P0|P1|P2|P3|{answer}
    where Pi = a * digit_i(b) * 10^i  (least-significant digit first).
    """

    @staticmethod
    def make_scratchpad(a: int, b: int) -> str:
        """Return the full scratchpad training string for a * b."""
        b_digits = str(b)
        partials = [a * int(d) * (10**i) for i, d in enumerate(reversed(b_digits))]
        result = a * b
        parts = [f"{a}x{b}="] + [f"|{p}" for p in partials] + [f"|{result}"]
        return "".join(parts)

    def preprocess(self, text: str) -> str:
        return text

    def postprocess(self, text: str) -> str:
        """Extract the final answer from the generated scratchpad text.

        Generated text looks like: "|10998|109980|366600|3666000|4153578"
        We want the last pipe-delimited segment: "4153578".
        """
        for seg in reversed(text.split("|")):
            seg = seg.strip()
            if re.fullmatch(r"\d+", seg):
                return seg
        nums = re.findall(r"\d+", text)
        return nums[-1] if nums else ""


# ---------------------------------------------------------------------------
# Tokenizer  (GPT-2 BPE -- same as baseline)
# ---------------------------------------------------------------------------


class Tokenizer:
    """Thin wrapper around GPT-2's BPE tokenizer.

    NOTE: BPE merges multi-digit numbers into single tokens, which is a
    structural disadvantage vs the character-level tokenizer in scratchpad.py.
    """

    def __init__(self):
        self._tok = AutoTokenizer.from_pretrained("gpt2")
        self._tok.pad_token = self._tok.eos_token

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text)

    def decode(self, tokens) -> str:
        if isinstance(tokens, str):
            return tokens
        return self._tok.decode(tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Model  (fine-tuned GPT-2)
# ---------------------------------------------------------------------------


class Model:
    """GPT-2 small (124 M) fine-tuned on scratchpad sequences.

    Loads the base GPT-2 weights and overlays the fine-tuned checkpoint
    produced by train_finetune.py.  If no checkpoint is found, it falls back
    to the un-fine-tuned GPT-2 with a warning (same as the frozen baseline).
    """

    def __init__(self, seed: int = 0):
        print("Loading fine-tuned GPT-2 (124 M) ...")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {self._device}")
        self._tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained("gpt2")
        if _CHECKPOINT.exists():
            state = torch.load(
                _CHECKPOINT, map_location=self._device, weights_only=True
            )
            self._model.load_state_dict(state)
            print(f"  Loaded checkpoint: {_CHECKPOINT}")
        else:
            print(
                f"  WARNING: no checkpoint found at {_CHECKPOINT}.\n"
                "  Run  python train_finetune.py  first.\n"
                "  Falling back to un-fine-tuned GPT-2 (= frozen baseline)."
            )
        self._model.to(self._device)
        self._model.eval()

    def predict(self, tokens: list[int]) -> list[int]:
        """Greedy autoregressive generation; returns only the new token ids."""
        input_ids = torch.tensor([tokens]).to(self._device)
        attention_mask = torch.ones_like(input_ids)
        prompt_len = len(tokens)
        with torch.no_grad():
            output = self._model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=60,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return output[0][prompt_len:].tolist()
