"""Unit tests verifying zero trial or subject leakage in dataset splitting."""

from neuro_bridge.dataset import (
    generate_synthetic_mi_trials,
    slice_trials_to_windows,
    split_trials_by_subject,
    split_trials_chronological,
)


def test_chronological_split_has_zero_trial_overlap() -> None:
    trials = generate_synthetic_mi_trials(subjects=(1, 2), trials_per_class=8)
    tr, te = split_trials_chronological(trials, test_fraction=0.25)

    _, _, tr_ids = slice_trials_to_windows(tr, stride_samples=16)
    _, _, te_ids = slice_trials_to_windows(te, stride_samples=16)

    assert len(tr_ids) > 0 and len(te_ids) > 0
    assert len(set(tr_ids.tolist()) & set(te_ids.tolist())) == 0


def test_subject_split_is_strictly_disjoint() -> None:
    trials = generate_synthetic_mi_trials(subjects=(1, 2, 3), trials_per_class=6)
    tr, te = split_trials_by_subject(trials, test_subjects=[3])

    assert all(t.subject_id in (1, 2) for t in tr)
    assert all(t.subject_id == 3 for t in te)
    assert len(set(t.trial_id for t in tr) & set(t.trial_id for t in te)) == 0
