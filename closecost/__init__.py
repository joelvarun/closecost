"""closecost: budget aware schema constrained decoding.

The library keeps a running answer to one question, "how many tokens does it
take to close this document right now", and refuses to spend a token that would
make the answer unaffordable. Structured output then stays schema valid under a
token cap instead of being cut in half.
"""

from .closure import ClosureCost
from .decoder import BudgetedDecoder, DecodeResult
from .generator import ContentSource
from .grammar import Grammar
from .repair import repair
from .schema import Schema
from .tokenizer import Tokenizer

__all__ = [
    "BudgetedDecoder",
    "ClosureCost",
    "ContentSource",
    "DecodeResult",
    "Grammar",
    "Schema",
    "Tokenizer",
    "repair",
]

__version__ = "0.1.0"
