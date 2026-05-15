"""Placeholder model.

REPLACE ME. The skeleton ``predict`` returns a uniformly random integer
in the valid product range so the pipeline runs end-to-end as wired.

A real implementation is a decoder-only generative language model
(<= 1B parameters). Train it from scratch, fine-tune a pretrained
checkpoint, or prompt a frozen pretrained model - your call.

``predict`` consumes the tokenized prompt produced by
``Tokenizer.encode`` and returns a tokenized completion that
``Tokenizer.decode`` turns back into a string.
"""

from random import Random


class Model:
    def __init__(self, seed: int = 0):
        self._rng = Random(seed)

    def predict(self, tokens):
        return str(self._rng.randint(1_000_000, 9999 * 9999))
