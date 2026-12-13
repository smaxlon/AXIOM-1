"""Reference checker. No dependency on dataset, tokenizer or model."""

import re
from itertools import zip_longest

DECIMAL = r"(?:0|[1-9][0-9]*)"
PROMPT = re.compile(rf"({DECIMAL})\+({DECIMAL})=")
ANSWER = re.compile(DECIMAL)


def expected_sum(left: str, right: str) -> str:
    """Add from right to left, using one column and its carry at a time."""
    digits = []
    carry = 0
    for a, b in zip_longest(reversed(left), reversed(right), fillvalue="0"):
        carry, digit = divmod(int(a) + int(b) + carry, 10)
        digits.append(str(digit))
    if carry:
        digits.append(str(carry))
    return "".join(reversed(digits))


def verify(prompt: str, answer: str) -> bool:
    operands = PROMPT.fullmatch(prompt)
    if operands is None or ANSWER.fullmatch(answer) is None:
        return False
    return answer == expected_sum(*operands.groups())
