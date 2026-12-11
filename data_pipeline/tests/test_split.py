from data_pipeline.split import stratified_split

def _make_records(n=100):
    labels = ["glioma"] * 40 + ["meningioma"] * 30 + ["pituitary"] * 20 + ["none"] * 10
    return [{"id": i, "label": labels[i]} for i in range(n)]

def test_split_sizes_match_ratios():
    records = _make_records(100)
    train, val, test = stratified_split(records, val_ratio=0.15, test_ratio=0.15)
    assert len(train) + len(val) + len(test) == 100
    assert 65 <= len(train) <= 72
    assert 13 <= len(val) <= 17
    assert 13 <= len(test) <= 17

def test_split_is_stratified():
    records = _make_records(100)
    train, val, test = stratified_split(records, val_ratio=0.15, test_ratio=0.15)
    for split in [train, val, test]:
        labels = [r["label"] for r in split]
        assert "glioma" in labels
        assert "none" in labels

def test_split_is_reproducible():
    records = _make_records(100)
    t1, v1, te1 = stratified_split(records, seed=42)
    t2, v2, te2 = stratified_split(records, seed=42)
    assert [r["id"] for r in t1] == [r["id"] for r in t2]
