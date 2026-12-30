"""Automated causality check (assignment's required check: "Causality:
earlier outputs cannot depend on later inputs").

Tests the architecture itself (freshly initialized, untrained) rather than
any particular checkpoint, since causality is a property of the forward
pass, not of what the model learned. Covers both model/state_tracker.py
(the Part A2 starter, also what train.py / train_adaptive_retention.py
train) and model/explicit_memory.py's StateTrackerExplicitMemory (the
explicit-memory modification): the latter's extra computation
(compute_queried_value, a cummax over the sequence dimension) only looks
backward in time, so it should remain causal too -- this is exactly what
"correct interfaces... causality preserved" (Part B) asks to be checked.
"""
import random

import pytest
import torch

from model.state_tracker import StateTracker
from model.explicit_memory import StateTrackerExplicitMemory

VOCAB_SIZE = 41


def _random_tokens(batch_size=8, seqlen=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, (batch_size, seqlen), generator=g)


@pytest.fixture(autouse=True)
def _seed_everything():
    torch.manual_seed(0)
    random.seed(0)


@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
@pytest.mark.parametrize("flip_pos", [0, 1, 20, 63])
def test_flipping_a_later_token_does_not_change_earlier_logits(model_cls, flip_pos):
    model = model_cls().eval()
    tokens = _random_tokens(seqlen=128, seed=flip_pos)

    tokens_b = tokens.clone()
    tokens_b[:, flip_pos] = (tokens_b[:, flip_pos] + 1) % VOCAB_SIZE

    with torch.no_grad():
        out_a = model(tokens)
        out_b = model(tokens_b)

    same_before = torch.allclose(out_a[:, :flip_pos], out_b[:, :flip_pos], atol=1e-6)
    assert same_before, (
        f"CAUSALITY VIOLATION ({model_cls.__name__}): flipping token at "
        f"position {flip_pos} changed logits at an earlier position"
    )


@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
def test_flipping_a_token_does_change_its_own_and_later_logits(model_cls):
    """Sanity check on the test above: the flip must actually matter to the
    model somewhere, otherwise the causality test would pass vacuously."""
    model = model_cls().eval()
    tokens = _random_tokens(seqlen=128, seed=123)
    flip_pos = 20

    tokens_b = tokens.clone()
    tokens_b[:, flip_pos] = (tokens_b[:, flip_pos] + 1) % VOCAB_SIZE

    with torch.no_grad():
        out_a = model(tokens)
        out_b = model(tokens_b)

    differs_after = not torch.allclose(out_a[:, flip_pos:], out_b[:, flip_pos:], atol=1e-6)
    assert differs_after, f"{model_cls.__name__}: flipping a token had no effect anywhere"


@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
@pytest.mark.parametrize("seed", range(5))
def test_causality_holds_across_random_batches_and_flip_positions(model_cls, seed):
    model = model_cls().eval()
    rng = random.Random(seed)
    tokens = _random_tokens(seqlen=256, seed=seed)
    flip_pos = rng.randrange(1, 256)

    tokens_b = tokens.clone()
    tokens_b[:, flip_pos] = (tokens_b[:, flip_pos] + 1) % VOCAB_SIZE

    with torch.no_grad():
        out_a = model(tokens)
        out_b = model(tokens_b)

    assert torch.allclose(out_a[:, :flip_pos], out_b[:, :flip_pos], atol=1e-6)
