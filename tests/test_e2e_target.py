import numpy as np
import pytest

from identity_free_volatility import data
from identity_free_volatility.baselines import historical
from identity_free_volatility.paths import DEC_CSV

pytestmark = pytest.mark.skipif(not DEC_CSV.exists(), reason="DEC.csv not downloaded")


def test_residual_base_is_stpev_on_test_calls():
    """The M1 target subtracts exactly what the STPEV baseline predicts."""
    from identity_free_volatility.models import e2e
    dec = data.load_dec()
    ref = historical.stpev(dec).set_index(["test", "call_id"])[data.LABELS]
    ids = dec.frame["call_id"].to_numpy()
    for test in dec.splits:
        te = dec.masks(test)[2]
        base = e2e.stpev_base(dec, test)
        assert np.isfinite(base).all()
        assert np.allclose(base[te], ref.loc[test].loc[ids[te]].to_numpy(), atol=1e-12)


def test_residual_base_ignores_the_test_quarter():
    from identity_free_volatility.models import e2e
    dec = data.load_dec()
    test = "2022Q1"
    te = dec.masks(test)[2]
    before = e2e.stpev_base(dec, test)
    saved = dec.frame.loc[te, data.LABELS].copy()
    dec.frame.loc[te, data.LABELS] = 99.0
    try:
        assert np.array_equal(before, e2e.stpev_base(dec, test))
    finally:
        dec.frame.loc[te, data.LABELS] = saved
