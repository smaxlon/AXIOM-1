"""Change only the order of supervised answer digits and undo it for scoring."""

from verifier import ANSWER


def target_rows(rows, reverse: bool):
    if not reverse:
        return rows
    return [{**row, "answer": row["answer"][::-1]} for row in rows]


def normalize_generation(output: list[int], eos_id: int, reverse: bool):
    """Reverse visited token IDs before EOS while preserving termination status."""
    ended = eos_id in output
    content = output[:output.index(eos_id)] if ended else output.copy()
    canonical = content[::-1] if reverse else content.copy()
    if ended:
        canonical.append(eos_id)
    return content, canonical, ended


def score_decimal_places(gold: str, generated: str, ended: bool, carry_places: list[int]) -> dict:
    """Count correct visible decimal columns against gold columns, right-aligned."""
    actual = generated[::-1] if ended and ANSWER.fullmatch(generated) else ""
    counters = {
        "carry_hits": 0, "carry_targets": 0,
        "plain_hits": 0, "plain_targets": 0, "units_hit": False,
    }
    for column, digit in enumerate(reversed(gold)):
        category = "carry" if 10 ** column in carry_places else "plain"
        correct = column < len(actual) and digit == actual[column]
        counters[f"{category}_hits"] += correct
        counters[f"{category}_targets"] += 1
        if column == 0:
            counters["units_hit"] = correct
    return counters
