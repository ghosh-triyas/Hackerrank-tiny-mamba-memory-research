"""Automated dataset checks (assignment's required check: "Oracle correctness:
are target labels actually correct given the input stream?"), written against
the real generate_dataset.py / data/dataset.py in this repo.

These tests do NOT trust make_sequence()'s own internal state/latest_update
bookkeeping -- each test independently replays the event stream from scratch
with its own oracle and checks make_sequence()'s labels against that replay,
so a bug in the generator's own state tracking would be caught rather than
silently agreeing with itself.
"""
import random

import pytest

from generate_dataset import (
    KEYS, NUM_VALUES, encode_event, random_event, make_sequence,
)
from data.dataset import collate_batch


# ---------------------------------------------------------------- independent oracle
def independent_oracle_targets(events):
    """Replays a raw events list ([op, key, val] triples) with a fresh
    state-tracking oracle, built independently of make_sequence()'s own loop,
    and returns the expected query_targets list (None at non-QUERY positions)."""
    state = {}
    targets = []
    for op, key, val in events:
        if op == "SET":
            state[key] = val
            targets.append(None)
        elif op == "QUERY":
            targets.append(state.get(key, 0))
        else:  # NOOP
            targets.append(None)
    return targets


# ---------------------------------------------------------------- oracle correctness
@pytest.mark.parametrize("seed", range(10))
def test_oracle_correctness_standard_mode(seed):
    rng = random.Random(seed)
    item = make_sequence(rng, length=200, mode="standard", sample_index=0)
    assert item["query_targets"] == independent_oracle_targets(item["events"])


@pytest.mark.parametrize("seed", range(10))
def test_oracle_correctness_gap_mode(seed):
    rng = random.Random(seed)
    item = make_sequence(rng, length=128, mode="gap", sample_index=0)
    assert item["query_targets"] == independent_oracle_targets(item["events"])


@pytest.mark.parametrize("sample_index", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_oracle_correctness_overwrite_mode(seed, sample_index):
    rng = random.Random(seed)
    item = make_sequence(rng, length=128, mode="overwrite", sample_index=sample_index)
    assert item["query_targets"] == independent_oracle_targets(item["events"])


# ---------------------------------------------------------------- overwrites
@pytest.mark.parametrize("sample_index", [0, 1, 2, 3])  # -> overwrite_count 1, 2, 4, 8
@pytest.mark.parametrize("seed", range(10))
def test_overwrite_scored_target_reflects_the_last_set_not_an_earlier_one(seed, sample_index):
    """The whole point of stress_overwrite_512: the scored final QUERY must
    reflect only the *most recent* SET of the focus key, never an earlier
    (overwritten) value."""
    rng = random.Random(seed)
    item = make_sequence(rng, length=128, mode="overwrite", sample_index=sample_index)
    events = item["events"]

    assert events[-1][0] == "QUERY"
    focus_key = events[-1][1]

    focus_sets = [(t, val) for t, (op, key, val) in enumerate(events)
                  if op == "SET" and key == focus_key]
    assert len(focus_sets) >= 1
    last_set_t, last_set_val = focus_sets[-1]

    scored_target = item["query_targets"][-1]
    assert scored_target == last_set_val, (
        "the scored overwrite-split target does not reflect the most recent "
        "SET of the focus key -- an earlier overwritten value leaked through"
    )


@pytest.mark.parametrize("sample_index,expected_overwrite_count",
                          [(0, 1), (1, 2), (2, 4), (3, 8)])
def test_overwrite_count_field_matches_requested_cycle(sample_index, expected_overwrite_count):
    rng = random.Random(0)
    item = make_sequence(rng, length=256, mode="overwrite", sample_index=sample_index)
    assert item["overwrite_count"] == expected_overwrite_count


# ---------------------------------------------------------------- NOOP effect
@pytest.mark.parametrize("seed", range(10))
def test_noop_does_not_change_state(seed):
    """A NOOP must be a pure no-op on the tracked state: querying a key
    immediately before and after a run of NOOPs (nothing else happening in
    between) must return the same value."""
    rng = random.Random(seed)
    key = rng.choice(KEYS)
    val = rng.randint(1, NUM_VALUES)
    n_noops = rng.randint(1, 50)

    events = [["SET", key, val]] + [["NOOP", None, None]] * n_noops + [["QUERY", key, None]]
    targets = independent_oracle_targets(events)
    assert targets[-1] == val


def test_noop_events_never_carry_a_real_target_in_generated_sequences():
    rng = random.Random(0)
    for mode in ("standard", "gap", "overwrite"):
        for i in range(20):
            item = make_sequence(rng, length=100, mode=mode, sample_index=i)
            for (op, _, _), tgt in zip(item["events"], item["query_targets"]):
                if op == "NOOP":
                    assert tgt is None


# ---------------------------------------------------------------- query-only loss masking
@pytest.mark.parametrize("mode", ["standard", "gap", "overwrite"])
@pytest.mark.parametrize("seed", range(5))
def test_targets_are_none_everywhere_except_query_positions(mode, seed):
    rng = random.Random(seed)
    item = make_sequence(rng, length=150, mode=mode, sample_index=0)
    for (op, _, _), tgt in zip(item["events"], item["query_targets"]):
        if op == "QUERY":
            assert tgt is not None, "a QUERY position must carry a real (non-null) target"
            assert 0 <= tgt <= NUM_VALUES
        else:
            assert tgt is None, "a non-QUERY position must never carry a real target"


def test_collate_batch_converts_null_to_minus_100_and_masks_padding():
    """data/dataset.py's StateTrackingDataset converts None -> -100 before
    this point, so collate_batch's pad_label=-100 and the dataset's own
    conversion must agree; this checks collate_batch's padding behavior
    directly on synthetic (input_ids, targets) tensors shaped the way
    StateTrackingDataset.__getitem__ produces them."""
    import torch

    short = {"sample_id": "a", "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
             "targets": torch.tensor([-100, -100, 2], dtype=torch.long),
             "probe_index": None, "probe_gap": None, "overwrite_count": None}
    long_ = {"sample_id": "b", "input_ids": torch.tensor([4, 5, 6, 7, 8], dtype=torch.long),
             "targets": torch.tensor([-100, 1, -100, -100, 3], dtype=torch.long),
             "probe_index": None, "probe_gap": None, "overwrite_count": None}

    batch = collate_batch([short, long_])
    assert batch["input_ids"].shape == (2, 5)
    assert batch["targets"].shape == (2, 5)
    assert batch["lengths"].tolist() == [3, 5]
    # padded tail of the short example must be all -100 (never scored)
    assert (batch["targets"][0, 3:] == -100).all()
    assert (batch["input_ids"][0, 3:] == 0).all()


# ---------------------------------------------------------------- no leakage
@pytest.mark.parametrize("mode", ["standard", "gap", "overwrite"])
@pytest.mark.parametrize("seed", range(10))
def test_no_target_leakage_from_future_events(mode, seed):
    """A target at a QUERY position must be determined entirely by events at
    or before that position. Truncating the event stream right after a given
    QUERY and replaying the independent oracle on just that prefix must
    reproduce exactly the same target make_sequence() assigned there."""
    rng = random.Random(seed)
    item = make_sequence(rng, length=200, mode=mode, sample_index=0)
    events, targets = item["events"], item["query_targets"]
    query_positions = [t for t, (op, _, _) in enumerate(events) if op == "QUERY"]
    for qp in query_positions:
        prefix_targets = independent_oracle_targets(events[:qp + 1])
        assert prefix_targets[-1] == targets[qp], (
            f"target at position {qp} depends on information beyond that "
            "position -- possible leakage"
        )


# ---------------------------------------------------------------- probe_gap sanity
@pytest.mark.parametrize("seed", range(10))
def test_probe_gap_matches_distance_since_the_focus_key_was_last_set(seed):
    """gap mode: probe_gap should equal (probe_index - position of the last
    SET of the probed key), matching make_sequence()'s own latest_update
    bookkeeping -- checked here against an independent recomputation."""
    rng = random.Random(seed)
    item = make_sequence(rng, length=300, mode="gap", sample_index=0)
    events = item["events"]
    probe_index = item["probe_index"]
    probed_key = events[probe_index][1]

    last_set_t = max(t for t, (op, key, _) in enumerate(events)
                      if op == "SET" and key == probed_key and t <= probe_index)
    assert item["probe_gap"] == probe_index - last_set_t
