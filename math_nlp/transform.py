"""Placeholder data transformation.

An optional text-level transformation between the canonical data format
(e.g. ``1222x3399=`` / ``4153578``) and the form your model actually
consumes and produces.

- ``preprocess`` is applied to a prompt before tokenization.
- ``postprocess`` is applied to a detokenized model output before it is
  used as the final answer (so evaluation always compares in the
  canonical format).

Default is identity in both directions. Replace it if you have a reason
to; keep it as-is if you don't.
"""


class Transform:
    def preprocess(self, text: str) -> str:
        return text

    def postprocess(self, text: str) -> str:
        return text
