def recall_at_k(ranked, gold, k):
    """Share of gold docs found in the top k. gold is a non-empty set."""
    if not gold:
        raise ValueError("gold must not be empty")
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def reciprocal_rank(ranked, gold):
    for pos, d in enumerate(ranked, 1):
        if d in gold:
            return 1.0 / pos
    return 0.0
