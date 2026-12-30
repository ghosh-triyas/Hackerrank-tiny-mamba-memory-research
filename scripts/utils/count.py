import gzip, json
from collections import Counter
for split in ["test_id", "test_ood_256", "test_ood_512", "stress_gap_512", "stress_overwrite_512"]:
    counts = Counter()
    with gzip.open(f"sample_data/dataset/{split}.jsonl.gz", "rt") as f:
        for line in f:
            item = json.loads(line)
            # adjust field name if your items store query answers differently
            counts.update(t for t in item["query_targets"] if t is not None) if "query_targets" in item else None
    total = sum(counts.values())
    top = counts.most_common(1)[0] if counts else (None, 0)
    print(split, "majority class", top, "acc", top[1]/total if total else None)