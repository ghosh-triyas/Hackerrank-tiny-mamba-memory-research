import gzip
import json
import random
from pathlib import Path

from generate_dataset import make_sequence

OUTPUT_DIR = Path("sample_data/dataset")


def generate_long_standard(path, count, seed, length_range=(128, 384)):
    """Ordinary interleaved SET/QUERY/NOOP sequences across all 8 keys, same as
    train/val, but at lengths well beyond the original 32-128 cap -- exposes the
    model to the general statistics of longer sequences."""
    rng = random.Random(seed)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
        for i in range(count):
            n = rng.randint(*length_range)
            item = make_sequence(rng, n, "standard", i)
            item = {"sample_id": f"train_long_std_{i:06d}", "split": "train", **item}
            f.write(json.dumps(item, separators=(",", ":")) + "\n")
    print(f"wrote {count} long-standard sequences -> {path}")


def generate_long_gap(path, count, seed, length_range=(151, 401)):
    """Gap-mode sequences (one SET on a focus key, filler excluding it, one QUERY
    at the end). probe_gap = length-1 here, so this range trains gaps of 150-400 --
    deliberately short of stress_gap_512's held-out gap of 511, so that split stays
    a genuine generalization test rather than something we trained on directly."""
    rng = random.Random(seed)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
        for i in range(count):
            n = rng.randint(*length_range)
            item = make_sequence(rng, n, "gap", i)
            item = {"sample_id": f"train_long_gap_{i:06d}", "split": "train", **item}
            f.write(json.dumps(item, separators=(",", ":")) + "\n")
    print(f"wrote {count} long-gap sequences -> {path}")


def main():
    generate_long_standard(OUTPUT_DIR / "train_long_standard.jsonl.gz", count=2000, seed=20001)
    generate_long_gap(OUTPUT_DIR / "train_long_gap.jsonl.gz", count=2000, seed=20002)


if __name__ == "__main__":
    main()