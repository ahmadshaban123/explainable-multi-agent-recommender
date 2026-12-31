"""Small statistics helpers of the analysis: Holm correction, equivalence test, JSON output."""

import numpy as np


TOST_MARGIN = 0.10


def tost(values, margin):
    """Two one-sided t-tests: is the mean inside (-margin, +margin)?"""
    from scipy import stats

    values = np.asarray(values, dtype=float)
    if len(values) < 3 or np.allclose(values, values[0]):
        return float("nan")
    p_low = stats.ttest_1samp(values, -margin, alternative="greater").pvalue
    p_high = stats.ttest_1samp(values, margin, alternative="less").pvalue
    return float(max(p_low, p_high))


def holm(pvals: dict) -> dict:
    from statsmodels.stats.multitest import multipletests

    # Missing tests stay in the planned family. They never shrink the penalty.
    if not pvals:
        return {}
    adj = multipletests([1.0 if np.isnan(p) else p for p in pvals.values()], method="holm")[1]
    return {k: float("nan") if np.isnan(pvals[k]) else float(p) for k, p in zip(pvals, adj)}


def _json_ready(value):
    """Keep incomplete estimates as JSON null instead of a non-standard NaN token."""
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
