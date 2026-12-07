"""Switching share used for Table IX: own-path position versus the policy's own previous position."""
import pandas as pd
import pytest

from experiments.checklist_analysis import _switch_share


def _path(q):
    return pd.DataFrame({"q": q, "q_prev": [0] + q[:-1]})


def test_first_day_counts_from_flat():
    assert _switch_share(_path([1, 1, 1, 1])) == pytest.approx(1 / 4)
    assert _switch_share(_path([0, 0, 0, 0])) == 0.0


def test_short_to_long_counts_once():
    # flat -> short (switch), short -> long (one switch), long -> long, long -> flat (switch)
    assert _switch_share(_path([-1, 1, 1, 0])) == pytest.approx(3 / 4)


def test_broken_chain_raises():
    x = _path([1, 0, 1])
    x.loc[2, "q_prev"] = 1  # logged previous position no longer equals the day before
    with pytest.raises(AssertionError):
        _switch_share(x)
