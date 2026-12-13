import types

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from identity_free_volatility.models import e2e, hier, pair


def test_previous_call_follows_dates_within_ticker():
    frame = pd.DataFrame({
        "ticker": ["A", "B", "A", "B", "A"],
        "date": pd.to_datetime(["2020-04-01", "2020-01-05", "2020-01-01", "2020-04-05", "2020-07-01"]),
    }, index=[10, 11, 12, 13, 14])
    assert pair.previous_call(frame).tolist() == [2, -1, -1, 1, 0]


def test_model_names():
    assert e2e.model_name("raw") == "hier_e2e_deberta"
    assert e2e.model_name("residual") == "hier_e2e_deberta_m1"
    assert e2e.model_name("residual", "diff") == "hier_e2e_deberta_m2"
    assert e2e.model_name("residual", "concat") == "hier_e2e_deberta_m2c"
    with pytest.raises(ValueError):
        e2e.model_name("raw", "diff")


def test_combine_matches_the_definition():
    torch.manual_seed(0)
    z, zp = torch.randn(3, 256), torch.randn(3, 256)
    for variant, x in (("single", z), ("diff", z - zp), ("concat", torch.cat([z, zp], 1))):
        m = pair.PairModel(8, variant).eval()
        assert torch.allclose(m.combine(z, zp), m.head(x))


class FakeEncoder(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.emb = nn.Embedding(50, dim)

    def forward(self, input_ids, attention_mask):
        return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))


def _calls():
    rng = np.random.default_rng(0)
    return [[rng.integers(1, 50, 6).tolist() for _ in range(3)] for _ in range(2)]


def test_single_call_top_is_unchanged():
    torch.manual_seed(0)
    top = hier.HierModel(8).eval()
    model = e2e.E2E(FakeEncoder(), top, pad_id=0).eval()
    cur, _ = _calls()
    v = model.chunk_vectors(cur).unsqueeze(0)
    pad = torch.zeros(1, v.shape[1], dtype=torch.bool)
    assert torch.allclose(model(cur), top(v, pad)[0])


@pytest.mark.parametrize("variant", ["diff", "concat"])
def test_previous_call_gets_no_gradient_by_default(variant):
    cur, prev = _calls()

    def grads(prev_grad):
        torch.manual_seed(0)
        model = e2e.E2E(FakeEncoder(), pair.PairModel(8, variant), pad_id=0).eval()
        model(cur, prev=prev, prev_grad=prev_grad).sum().backward()
        return model.encoder.emb.weight.grad

    light, full = grads(False), grads(True)
    only_prev = sorted({t for c in prev for t in c} - {t for c in cur for t in c})
    assert only_prev
    assert light[only_prev].abs().sum() == 0      # tokens seen only in the previous call
    assert full[only_prev].abs().sum() > 0


def test_predict_pairs_each_call_with_its_previous_call():
    torch.manual_seed(0)
    model = e2e.E2E(FakeEncoder(), pair.PairModel(8, "diff"), pad_id=0).eval()
    toks = _calls()
    prev = np.array([-1, 0])
    out = e2e.predict(model, toks, [1], prev=prev)[0]
    with torch.no_grad():
        want = model.top.combine(model.call_vector(toks[1]), model.call_vector(toks[0]))
    assert torch.allclose(out, want, atol=1e-6)
    assert e2e.predict(model, toks, [1], vectors=True).shape == (1, 256)
