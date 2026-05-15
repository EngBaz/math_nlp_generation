"""Baseline approach: few-shot prompting of a frozen GPT-2 (124 M parameters).

No training is performed. We prepend several worked examples to the prompt
and let the model complete the answer by greedy decoding.

WHY THIS FAILS
--------------
1. GPT-2's BPE tokenizer merges multi-digit numbers into opaque tokens
   (e.g. "1222" may become a single token with no digit-level structure).
   The model therefore cannot reason about individual digit positions or
   carry propagation.

2. GPT-2 was trained on general web text, not on arithmetic. It has no
   internal algorithm for multiplication; it can only pattern-match
   against arithmetic examples it saw during pretraining, which are rare
   and mostly involve small numbers.

3. Even with few-shot examples, <=1 B parameter frozen models fail on
   4-digit x 4-digit multiplication because the task requires 7-step
   precise computation -- well beyond what in-context pattern matching
   can achieve.

This baseline is included deliberately to motivate the design choices
in the scratchpad approach.
"""

import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Few-shot prompt  (four worked examples covering easy and hard cases)
# ---------------------------------------------------------------------------
_FEW_SHOT = (
    "1000x2000=2000000\n1234x5678=7006652\n3333x3333=11108889\n9999x1000=9999000\n"
)


class Transform:
    """Prepends few-shot examples so GPT-2 can attempt pattern completion.

    preprocess : adds the few-shot header before the query prompt.
    postprocess: extracts the first contiguous digit sequence from whatever
                 the model generated -- that is our predicted answer.
    """

    def preprocess(self, text: str) -> str:
        return _FEW_SHOT + text

    def postprocess(self, text: str) -> str:
        # The model output is the raw generated text after the '=' sign.
        # We take the first run of digits as the predicted number.
        m = re.search(r"\d+", text)
        return m.group(0) if m else ""


class Tokenizer:
    """Thin wrapper around GPT-2's BPE tokenizer.

    This is the standard HuggingFace tokenizer -- the same one used to
    train GPT-2.  Multi-digit numbers are often merged into a single token
    (e.g. '1234' -> one token id), which is a fundamental limitation for
    digit-level arithmetic.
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


class Model:
    """Frozen GPT-2 small (124 M parameters).  No gradient updates are made.

    Inference: greedy decoding with max_new_tokens=12 (enough for any
    8-digit product).
    """

    def __init__(self, seed: int = 0):
        print("Loading frozen GPT-2 (124 M)  -- downloading on first run ~500 MB ...")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {self._device}")
        self._model = AutoModelForCausalLM.from_pretrained("gpt2").to(self._device)
        self._model.eval()
        self._eos_id = AutoTokenizer.from_pretrained("gpt2").eos_token_id

    def predict(self, tokens: list[int]) -> list[int]:
        """Run greedy generation; return only the newly generated token ids."""
        input_ids = torch.tensor([tokens]).to(self._device)
        attention_mask = torch.ones_like(input_ids)
        prompt_len = len(tokens)
        with torch.no_grad():
            output = self._model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=12,  # 9999*9999=99980001 is 8 digits
                do_sample=False,  # greedy -- reproducible
                pad_token_id=self._eos_id,
            )
        return output[0][prompt_len:].tolist()
