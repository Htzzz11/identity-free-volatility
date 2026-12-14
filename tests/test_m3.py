"""M3 (gradient-reversal ticker adversary) and the identity-probe split."""
import numpy as np
import pandas as pd
import pytest
import torch

from identity_free_volatility import data, identity
from identity_free_volatility.data import LABELS, Corpus
from identity_free_volatility.models import hier
from identity_free_volatility.paths import DEC_CSV

needs_dec = pytest.mark.skipif(not DEC_CSV.exists(), reason="DEC.csv not downloaded")


def test_grad_reverse_is_identity_forward_and_negated_backward():
    x = torch.randn(5, 3, requires_grad=True)
    out = hier.grad_reverse(x, 0.7)
    assert torch.equal(out, x)
    out.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.7))


def test_ramp_schedule():
    assert hier.ramp(0.0, 2.0) == 0.0
    assert hier.ramp(1.0, 2.0) == pytest.approx(2.0, abs=1e-3)
    assert hier.ramp(5.0, 2.0) == hier.ramp(1.0, 2.0)
    assert 0 < hier.ramp(0.2, 1.0) < hier.ramp(0.5, 1.0) < 1.0


def _toy(n_tick=20, per=20, n_chunks=4, dim=16, seed=0):
    """Chunk vectors carry a strong per-ticker offset in dims 4-15; the target is a
    call-level signal in dim 0 that has nothing to do with the ticker."""
    g = np.random.default_rng(seed)
    tick = np.repeat(np.arange(n_tick), per)
    offset = np.zeros((n_tick, dim))
    offset[:, 4:] = g.normal(0, 2, (n_tick, dim - 4))
    signal = g.normal(0, 1, len(tick))
    chunks = [(offset[t] + g.normal(0, 1, (n_chunks, dim))).astype(np.float32) for t in tick]
    for c, s in zip(chunks, signal):
        c[:, 0] += s
    y = np.stack([signal] * 4, 1)
    frame = pd.DataFrame({"call_id": np.arange(len(tick)), "ticker": [f"T{t}" for t in tick],
                          "date": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.tile(np.arange(per), n_tick) * 91, "D"),
                          **{c: y[:, i] for i, c in enumerate(LABELS)}})
    return Corpus("toy", frame), chunks


def _fit(corpus, chunks, lam, epochs=14, ramp_epochs=4, adv_loss="reverse"):
    tr, va, _ = identity.identity_split(corpus)
    x, pad = hier.pad_chunks(chunks)
    y = torch.tensor(corpus.y, dtype=torch.float32)
    tick = torch.as_tensor(hier.ticker_ids(corpus))
    return hier.fit(x, pad, y, torch.as_tensor(tr), torch.as_tensor(va), 0, tickers=tick,
                    adv_lambda=lam, epochs=epochs, ramp_epochs=ramp_epochs, adv_loss=adv_loss), x, pad, tick


def test_lambda_zero_ignores_tickers():
    corpus, chunks = _toy()
    (a, _, _), x, pad, tick = _fit(corpus, chunks, 0.0)
    tr, va, _ = identity.identity_split(corpus)
    b, _, _ = hier.fit(x, pad, torch.tensor(corpus.y, dtype=torch.float32), torch.as_tensor(tr),
                       torch.as_tensor(va), 0, epochs=14)
    assert a.adv is None
    for (k, v), (_, w) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(v, w), k


def _vectors(model, x, pad):
    return hier._predict(model, x, pad, torch.arange(len(x)), vectors=True).numpy()


@pytest.mark.parametrize("adv_loss", ["reverse", "confusion"])
def test_adversary_waits_for_ramp(adv_loss):
    corpus, chunks = _toy()
    (m3, _, _), *_ = _fit(corpus, chunks, 1.0, adv_loss=adv_loss)
    assert m3.adv is not None
    assert m3.fit_info["best_epoch"] >= 4                  # nothing kept before the ramp ends


def test_reverse_only_trains_the_adversary_through_the_reversal():
    """Encoder gradient is the negated, scaled adversary gradient; adversary gradient unchanged."""
    m = hier.HierModel(8, d_model=16, heads=2, n_tickers=3)
    v = torch.randn(6, 16, requires_grad=True)
    t = torch.tensor([0, 1, 2, 0, 1, 2])
    torch.nn.functional.cross_entropy(m.adversary(v, 0.5), t).backward()
    g_rev, g_adv = v.grad.clone(), [p.grad.clone() for p in m.adv.parameters()]
    v.grad = None
    m.zero_grad()
    torch.nn.functional.cross_entropy(m.adv(v), t).backward()
    assert torch.allclose(g_rev, -0.5 * v.grad)
    assert all(torch.allclose(a, p.grad) for a, p in zip(g_adv, m.adv.parameters()))


def test_confusion_loss_leaves_the_adversary_alone():
    m = hier.HierModel(8, d_model=16, heads=2, n_tickers=3)
    v = torch.randn(6, 16, requires_grad=True)
    m.confusion(v).backward()
    assert v.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.adv.parameters())


def test_confusion_lowers_between_ticker_share_of_call_vectors():
    """On the toy, the confusion objective shrinks the ticker part of the call vectors
    while its adversary stays above chance (it is not just being fooled). Gradient
    reversal does not have this property here, which is why both are kept."""
    corpus, chunks = _toy()
    y = hier.ticker_ids(corpus)
    (std, _, _), x, pad, tick = _fit(corpus, chunks, 0.0, epochs=30, ramp_epochs=10)
    (m3, _, _), *_ = _fit(corpus, chunks, 1.0, epochs=30, ramp_epochs=10, adv_loss="confusion")
    before = identity.between_share(_vectors(std, x, pad), y)
    after = identity.between_share(_vectors(m3, x, pad), y)
    assert after < 0.6 * before
    tr = torch.as_tensor(identity.identity_split(corpus)[0])
    assert hier.adversary_accuracy(m3, x, pad, tick, tr.nonzero().squeeze(1)) > 2 / 20


def test_identity_split_toy():
    corpus, _ = _toy(per=20)
    tr, va, held = identity.identity_split(corpus)
    counts = pd.DataFrame({"t": corpus.frame["ticker"], "tr": tr, "va": va, "held": held}).groupby("t").sum()
    assert (counts["tr"] == 12).all() and (counts["va"] == 3).all() and (counts["held"] == 5).all()


@needs_dec
def test_identity_split_dec_is_chronological():
    dec = data.load_dec()
    tr, va, held = identity.identity_split(dec)
    f = dec.frame.assign(part=np.select([tr, va], ["tr", "va"], "held"))
    for _, g in f.groupby("ticker"):
        assert (g["part"].value_counts().reindex(["tr", "va", "held"]).to_list()) == [12, 3, 5]
        assert g.loc[g.part == "tr", "date"].max() < g.loc[g.part == "va", "date"].min()
        assert g.loc[g.part == "va", "date"].max() < g.loc[g.part == "held", "date"].min()


@needs_dec
def test_history_mean_matches_e2e_stpev_base():
    from identity_free_volatility.models import e2e
    dec = data.load_dec()
    for test in dec.splits:
        tr, va, _ = dec.masks(test)
        assert np.array_equal(hier.history_mean(dec, tr | va), e2e.stpev_base(dec, test))


def test_ticker_share_extremes():
    corpus, _ = _toy()
    f = corpus.frame
    lookup = f[["call_id"]].assign(test="x", **{c: f.groupby("ticker")[c].transform("mean") for c in LABELS})
    noise = f[["call_id"]].assign(test="x", **{c: np.random.default_rng(1).normal(size=len(f)) for c in LABELS})
    assert identity.ticker_share(corpus, lookup) == pytest.approx(1.0)
    assert identity.ticker_share(corpus, noise) < 0.2


def test_residual_ticker_share_matches_calls_and_quarters():
    corpus, _ = _toy(n_tick=2, per=2)
    base = corpus.frame[["call_id"]].assign(test="q", **{c: [0., 0., 10., 10.] for c in LABELS})
    preds = base.copy()
    preds[LABELS] = base[LABELS].to_numpy() + np.array([1, -1, 1, -1])[:, None]
    # A second quarter must not affect the reported metric.
    preds = pd.concat([preds, base.assign(test="other")], ignore_index=True)
    assert identity.residual_ticker_share(corpus, preds, base.iloc[::-1], ["q"]) == pytest.approx(0)
    with pytest.raises(KeyError):
        identity.residual_ticker_share(corpus, preds, base)
    with pytest.raises(ValueError, match="Duplicate"):
        identity.residual_ticker_share(corpus, preds, pd.concat([base, base]), ["q"])


def test_m3_paired_bootstrap_resamples_tickers():
    from scripts.analysis.m3_diagnostics import bootstrap
    errors = pd.DataFrame({"M1": [0, 10, 1, 5], "STPEV": [1, 11, 2, 6], "m3": [3, 9, 1, 11]})
    tickers = pd.Series(["B", "B", "A", "A"])
    result = bootstrap(errors, tickers).set_index("baseline")
    assert result.loc["M1", ["delta_mse", "lo95", "hi95"]].tolist() == pytest.approx([2, 1, 3])
    assert result.loc["STPEV", ["delta_mse", "lo95", "hi95"]].tolist() == pytest.approx([1, 0, 2])


def test_m3_mse_components_before_seed_and_horizon_average():
    from scripts.analysis.m3_diagnostics import call_mse, decompose
    truth = np.ones((4, 2))
    offsets = np.array([[2, -2], [2, -2], [1, 1], [-1, -1]])
    preds = np.stack([truth + offsets, truth - offsets])
    errors = call_mse(preds, truth)
    assert errors.tolist() == pytest.approx([4, 4, 1, 1])
    parts = decompose(preds, truth, np.array(["a", "a", "b", "b"]))
    assert parts["mean_sq"].tolist() == pytest.approx([4, 0])
    assert parts["variance"].tolist() == pytest.approx([0, 1])
