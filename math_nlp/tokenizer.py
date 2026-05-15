"""Placeholder tokenizer.

REPLACE ME. The skeleton ``encode`` / ``decode`` are identity passthroughs
so the pipeline runs end-to-end as wired.

A real implementation maps prompt / completion strings to integer token
ids and back. The choice of vocabulary, granularity, and whether to reuse
an existing pretrained tokenizer is yours.
"""


class Tokenizer:
    def encode(self, text: str):
        return text

    def decode(self, tokens):
        return tokens
