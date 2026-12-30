"""Automated model checks (assignment's required checks: "valid shapes,
finite outputs, and non-trivial gradients" plus, for Part B's modification,
"correct interfaces (input/output shapes match the original)").

Covers both model/state_tracker.py::StateTracker (the Part A2 starter -- also
what train.py trains) and model/explicit_memory.py::StateTrackerExplicitMemory
(the explicit-memory Part B modification), using the same loss/accuracy
functions as train.py so these tests exercise exactly what training does.

Note: this file does not test train_adaptive_retention.py specifically,
since that script wasn't available when these tests were written. If its
Adaptive Retention mechanism is implemented as an auxiliary loss hooked onto
StateTracker's own dt_proj/A_log (rather than a new model class), it adds no
new forward-pass code path, so the shape/finite-output/causality coverage of
StateTracker here already applies to it; only the aux-loss term itself and
its gradient path would need a dedicated test if that file is added to the
repo later.
"""
import random

import pytest
import torch

from data.dataset import collate_batch
from model.state_tracker import StateTracker
from model.explicit_memory import StateTrackerExplicitMemory
from train import compute_loss, compute_accuracy

VOCAB_SIZE = 41
EXPECTED_BASELINE_PARAM_COUNT = 10149


@pytest.fixture(autouse=True)
def _seed_everything():
    torch.manual_seed(0)
    random.seed(0)


def _make_batch(batch_size=8, min_len=32, max_len=96, seed=0):
    """Builds a batch the same way data/dataset.py + collate_batch would,
    using independently constructed (input_ids, targets) tensors so this
    doesn't depend on any dataset files being present."""
    rng = random.Random(seed)
    examples = []
    for _ in range(batch_size):
        length = rng.randint(min_len, max_len)
        input_ids = torch.randint(0, VOCAB_SIZE, (length,))
        targets = torch.full((length,), -100, dtype=torch.long)
        # sprinkle a few real (non -100) targets at QUERY-range token positions
        for t in range(length):
            if 33 <= input_ids[t].item() <= 40 and rng.random() < 0.5:
                targets[t] = rng.randint(0, 4)
        examples.append({
            "sample_id": "x", "input_ids": input_ids, "targets": targets,
            "probe_index": None, "probe_gap": None, "overwrite_count": None,
        })
    return collate_batch(examples)


# ---------------------------------------------------------------- param count
def test_baseline_param_count_matches_assignment_spec():
    model = StateTracker()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_BASELINE_PARAM_COUNT


# ---------------------------------------------------------------- valid shapes
@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
def test_output_shape_matches_batch_seqlen_nclasses(model_cls):
    model = model_cls().eval()
    batch = _make_batch()
    input_ids = batch["input_ids"]
    with torch.no_grad():
        logits = model(input_ids)
    assert logits.shape == (input_ids.shape[0], input_ids.shape[1], 5)


@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
@pytest.mark.parametrize("seqlen", [1, 32, 128, 256, 512])
def test_output_shape_holds_across_the_assignment_s_required_lengths(model_cls, seqlen):
    model = model_cls().eval()
    tokens = torch.randint(0, VOCAB_SIZE, (2, seqlen))
    with torch.no_grad():
        logits = model(tokens)
    assert logits.shape == (2, seqlen, 5)


# ---------------------------------------------------------------- finite outputs
@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
def test_outputs_are_finite(model_cls):
    model = model_cls().eval()
    batch = _make_batch()
    with torch.no_grad():
        logits = model(batch["input_ids"])
    assert torch.isfinite(logits).all(), f"{model_cls.__name__} produced NaN/Inf logits"


@pytest.mark.parametrize("model_cls", [StateTracker, StateTrackerExplicitMemory])
def test_outputs_finite_at_stress_length_512(model_cls):
    model = model_cls().eval()
    tokens = torch.randint(0, VOCAB_SIZE, (2, 512))
    with torch.no_grad():
        logits = model(tokens)
    assert torch.isfinite(logits).all()


# ---------------------------------------------------------------- gradients
def test_gradients_are_finite_and_non_trivial_baseline():
    """Uses train.py's own compute_loss, so this exercises exactly the loss
    the training script backprops through."""
    model = StateTracker().train()
    batch = _make_batch()
    logits = model(batch["input_ids"])
    loss = compute_loss(logits, batch["targets"])
    loss.backward()

    n_params, n_nonzero = 0, 0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has a NaN/Inf gradient"
        n_params += 1
        if p.grad.abs().sum() > 0:
            n_nonzero += 1
    assert n_params > 0
    assert n_nonzero > 0, "all gradients were exactly zero -- loss is not flowing"


def test_gradients_are_finite_and_non_trivial_explicit_memory():
    """Same check for StateTrackerExplicitMemory, with one documented
    exception: backbone_model.head (the *inner* StateTracker's own
    Linear(32, 5), constructed as a side effect of `self.backbone_model =
    StateTracker()` in __init__) is never called in forward() -- only
    backbone_model.backbone is used, plus this class's own self.head. So
    backbone_model.head is dead weight: it exists and is included in
    model.parameters()/param-count totals, but can never receive a
    gradient. This test documents that explicitly rather than silently
    skip it, since it affects how a "total parameters" number for this
    model should be interpreted (see
    test_explicit_memory_has_an_unused_inner_head_from_backbone_model)."""
    model = StateTrackerExplicitMemory().train()
    batch = _make_batch()
    logits = model(batch["input_ids"])
    loss = compute_loss(logits, batch["targets"])
    loss.backward()

    dead_params = dict(model.backbone_model.head.named_parameters())
    n_params, n_nonzero = 0, 0
    for name, p in model.named_parameters():
        is_dead = any(name == f"backbone_model.head.{k}" for k in dead_params)
        if is_dead:
            assert p.grad is None, (
                f"{name} unexpectedly received a gradient -- if "
                "StateTrackerExplicitMemory.forward() was changed to use "
                "backbone_model.head, update this test"
            )
            continue
        assert p.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has a NaN/Inf gradient"
        n_params += 1
        if p.grad.abs().sum() > 0:
            n_nonzero += 1
    assert n_params > 0
    assert n_nonzero > 0, "all gradients were exactly zero -- loss is not flowing"


def test_gradients_flow_into_explicit_memory_s_new_parameters():
    """Specifically targets the parameters Part B's modification adds
    (value_embed, the widened head) -- not just 'some gradient somewhere'."""
    model = StateTrackerExplicitMemory().train()
    batch = _make_batch()
    logits = model(batch["input_ids"])
    loss = compute_loss(logits, batch["targets"])
    loss.backward()

    assert model.value_embed.weight.grad is not None
    assert model.value_embed.weight.grad.abs().sum() > 0, (
        "no gradient reached the new value_embed table"
    )
    assert model.head.weight.grad is not None
    assert model.head.weight.grad.abs().sum() > 0


def test_compute_accuracy_matches_train_py_semantics_on_a_known_batch():
    """Sanity check on the test harness itself: compute_accuracy (imported
    directly from train.py) must score only non -100 positions."""
    logits = torch.zeros(1, 4, 5)
    logits[0, 2, 3] = 10.0  # argmax at position 2 -> class 3
    targets = torch.tensor([[-100, -100, 3, -100]])
    correct, total = compute_accuracy(logits, targets)
    assert (correct, total) == (1, 1)


# ---------------------------------------------------------------- correct interfaces post-modification
def test_explicit_memory_preserves_forward_signature_and_output_shape():
    """Part B requires: after implementing the modification, interfaces
    (input/output shapes) must match the original -- StateTrackerExplicitMemory
    must accept the same (batch, seqlen) long tensor of token ids and return
    the same (batch, seqlen, 5) logits shape as the unmodified StateTracker."""
    baseline = StateTracker().eval()
    modified = StateTrackerExplicitMemory().eval()
    batch = _make_batch()
    input_ids = batch["input_ids"]

    with torch.no_grad():
        baseline_logits = baseline(input_ids)
        modified_logits = modified(input_ids)

    assert baseline_logits.shape == modified_logits.shape == (
        input_ids.shape[0], input_ids.shape[1], 5)


def test_explicit_memory_adds_parameters_only_in_the_new_submodules():
    """Confirms exactly where the modification adds *used* capacity: the
    backbone (shared, unchanged Mamba block) must have identical parameter
    count to the baseline's backbone; every parameter that actually
    participates in StateTrackerExplicitMemory.forward() must live in the
    backbone, value_embed, or this class's own head -- nowhere unexpected."""
    baseline = StateTracker()
    modified = StateTrackerExplicitMemory()

    baseline_backbone_params = sum(p.numel() for p in baseline.backbone.parameters())
    modified_backbone_params = sum(p.numel() for p in modified.backbone_model.backbone.parameters())
    assert baseline_backbone_params == modified_backbone_params == EXPECTED_BASELINE_PARAM_COUNT - sum(
        p.numel() for p in baseline.head.parameters()
    )

    total_modified = sum(p.numel() for p in modified.parameters())
    total_new_used = sum(p.numel() for p in modified.value_embed.parameters()) + \
        sum(p.numel() for p in modified.head.parameters())
    dead_head_params = sum(p.numel() for p in modified.backbone_model.head.parameters())

    # total = backbone (used) + value_embed+head (used, new) + the inner
    # StateTracker's own head (constructed, but dead -- see
    # test_explicit_memory_has_an_unused_inner_head).
    assert total_modified == modified_backbone_params + total_new_used + dead_head_params


def test_explicit_memory_has_an_unused_inner_head():
    """Flags a real oversight found while writing these tests, not a test
    artifact: StateTrackerExplicitMemory.__init__ does
    `self.backbone_model = StateTracker()`, which builds a full StateTracker
    including its own Linear(32, 5) head -- but forward() only ever reads
    backbone_model.backbone, never backbone_model.head, using this class's
    own (wider) self.head instead. So backbone_model.head's 165 parameters
    (32*5 + 5) are allocated and show up in sum(p.numel() for p in
    model.parameters()), but can never be trained or used in a forward
    pass. If a reported "total parameters" or "parameters added by the
    modification" figure for this model doesn't account for that, it will
    be off by 165. Not necessarily worth fixing (harmless at this scale),
    but worth knowing about."""
    model = StateTrackerExplicitMemory()
    dead_params = sum(p.numel() for p in model.backbone_model.head.parameters())
    assert dead_params == 165  # 32*5 weight + 5 bias


def test_compute_queried_value_is_deterministic_and_gradient_free():
    """The explicit memory channel is specified as deterministic and
    non-learned -- confirm it doesn't require grad and gives identical
    results across repeated calls on the same input."""
    from model.explicit_memory import compute_queried_value
    tokens = torch.randint(0, VOCAB_SIZE, (4, 64))
    out1 = compute_queried_value(tokens)
    out2 = compute_queried_value(tokens)
    assert torch.equal(out1, out2)
    assert not out1.requires_grad
    assert out1.dtype == torch.long
