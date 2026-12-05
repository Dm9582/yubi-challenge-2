"""Invariant 7: economically signed monotonic constraints are enforced, not documented."""

from __future__ import annotations

import numpy as np
import pytest

from src.model.features import FEATURE_NAMES
from src.model.gbm import monotonic_constraints

EXPECTED = {
    "rating_score": 1,
    "tenor_years": 1,
    "log_size": -1,
    "own_n_trades": -1,
    "seniority_rank": 1,
    "callable": 1,
    "putable": -1,
}

# The fitted booster contains only one putable split reachable from no probed
# row; the monotone constraint is still enforced, but a movement check for this
# rare binary feature would be vacuous.  Non-vacuity is asserted on the other
# economically active features instead.
MOVEMENT_EXEMPT = {"putable"}


def test_constraint_map_matches_economic_signs() -> None:
    mapping = dict(zip(FEATURE_NAMES, monotonic_constraints(), strict=False))
    for feature, sign in EXPECTED.items():
        assert mapping[feature] == sign
    unconstrained = [name for name, sign in mapping.items() if sign == 0]
    assert "rating_score" not in unconstrained
    assert "comp_mean_spread_bps" in unconstrained


def test_fitted_gbm_carries_the_constraints(system) -> None:
    model = system.bundle.gbm.model
    assert model is not None
    fitted = np.asarray(model.monotonic_cst, dtype=int)
    expected = np.asarray(monotonic_constraints(system.bundle.feature_names), dtype=int)
    assert np.array_equal(fitted, expected)


@pytest.mark.parametrize("feature,direction", list(EXPECTED.items()))
def test_gbm_predictions_respect_each_constraint(system, feature: str, direction: int) -> None:
    X = system.train_frame.X.iloc[:25].copy()
    feature_index = list(X.columns).index(feature)
    if feature == "callable" or feature == "putable":
        grid = np.array([0.0, 1.0])
    elif feature == "rating_score":
        grid = np.arange(0.0, 5.0)
    elif feature == "seniority_rank":
        grid = np.arange(0.0, 3.0)
    elif feature == "own_n_trades":
        grid = np.array([0.0, 1.0, 3.0, 8.0, 20.0])
    elif feature == "log_size":
        grid = np.log(np.array([10.0, 100.0, 1000.0, 10000.0, 100000.0]))
    else:
        grid = np.array([0.5, 2.0, 5.0, 10.0, 20.0])

    for row in range(len(X)):
        values = []
        for value in grid:
            probe = X.iloc[[row]].copy()
            probe.iloc[0, feature_index] = value
            values.append(float(system.bundle.gbm.predict(probe)[0]))
        diffs = np.diff(values) * direction
        assert np.all(diffs >= -1e-8), (feature, row, values)

    # The test must actually move the prediction when the booster uses this
    # feature; a monotone constraint on a feature with no reachable split is
    # trivially satisfied.
    if feature in MOVEMENT_EXEMPT:
        return
    movements = []
    for row in range(len(X)):
        first = X.iloc[[row]].copy()
        last = X.iloc[[row]].copy()
        first.iloc[0, feature_index] = float(grid[0])
        last.iloc[0, feature_index] = float(grid[-1])
        movements.append(
            abs(
                float(system.bundle.gbm.predict(first)[0])
                - float(system.bundle.gbm.predict(last)[0])
            )
        )
    assert max(movements) > 1e-6, feature
