import random
from collections import defaultdict


def stratified_split(
    records: list[dict],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    label_key: str = "label",
    seed: int = 42,
) -> tuple[list, list, list]:
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in records:
        by_label[r[label_key]].append(r)

    train, val, test = [], [], []
    for label_records in by_label.values():
        shuffled = list(label_records)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        test.extend(shuffled[:n_test])
        val.extend(shuffled[n_test:n_test + n_val])
        train.extend(shuffled[n_test + n_val:])

    return train, val, test
