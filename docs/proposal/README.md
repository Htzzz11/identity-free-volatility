# Original proposal for Same Company, Different Quarter

**Isolating call-specific volatility signal in earnings call transcripts**
COMS 4705 (NLP), Columbia, Fall 2026 · Yanshengtian Dong · Songhan Wu · Tianzhi Hou
Requested mentor: Tianyi Lorena Yan

This archive records the [original project proposal](COMS4705_Proposal_Dong_Wu_Hou.pdf).
Sections 1–9 describe the initial plan. Section 10 records early observations
from DEC. For the current setup and experiments, see the [project README](../../README.md).

---

## 1. Background and motivation

**The task** (Qin & Yang, 2019): given the transcript of a quarterly earnings
call, predict the stock's log volatility over the next 3, 7, 15 and 30 trading
days. Scored by mean squared error (MSE) at each horizon. The original datasets
(EC: 576 calls; MAEC: 3,443 calls) have only about two calls per company.

**The problem** (Yu, Liu & He, ACL Findings 2025): with their dense dataset DEC
(90 tickers × 20 consecutive quarters, 2019–2023) they show:

- **STPEV**, a training-free baseline that predicts a company's mean past
  post-earnings volatility, beats every transcript model they test, including
  LLM embeddings and GPT-4o prompting.
- Replacing each transcript embedding with **one random vector per ticker** gives
  the same accuracy as the real embeddings. Model predictions correlate 0.72–0.95
  with STPEV.
- Conclusion: transcript embeddings act as a **company ID**. Models learn
  "which company is this" and output its usual volatility.
- They also show that EC/MAEC labels ignore whether a call was before the market
  open or after the close, so about two thirds of older labels are shifted by one
  trading day.

**The tool** (Elazar & Goldberg, 2018): an encoder can be trained with an
adversary that tries to recover an unwanted attribute, connected through a
gradient reversal layer (Ganin et al., 2016). The adversary falls to chance
during training, yet a **fresh probe trained afterwards** on the frozen
representation still recovers the attribute well above chance. Lesson: adversarial
removal must be verified with an independent post-hoc probe. A non-adversarial
alternative is iterative nullspace projection (INLP; Ravfogel et al., 2020).

**Our question:** after company identity is removed from the transcript
representation, how much incremental volatility signal does the call itself
carry? And does identity-removal training recover signal that standard training
hides behind the identity shortcut?

A positive answer and a near-zero answer are both new results: either one tells
practitioners whether reading the call adds anything beyond knowing the company.

---

## 2. Goal and hypotheses

The goal is to **measure the incremental text signal after identity removal,
with error bars**, not to beat a leaderboard. A near-zero result with a verified
identity-free representation is a valid outcome.

| | Hypothesis | Where identity is removed |
|---|---|---|
| **H1** | A neural model trained on a **residual target** (volatility minus the ticker's historical mean) retains predictive power beyond STPEV. | In the **target** |
| **H2** | **Domain-adversarial training** (ticker as the domain) lowers post-hoc probe accuracy for the ticker, **without raising** the error on the residual target. | In the **representation** |
| **H3** | Representations of the **change between consecutive calls** of the same company carry more call-specific signal than a single call. | In the **input** |

**Stretch goals:**
- Linear nullspace projection (INLP) on frozen embeddings.
- Breaking down the signal into prepared remarks vs. analyst Q&A.

---

## 3. Task definition

- **Input:** full text of one earnings call for ticker *c* at quarter *q*, plus
  the ticker's past post-earnings volatility values.
- **Output:** four real numbers, the log volatility of daily returns over the next
  τ ∈ {3, 7, 15, 30} trading days, where day *t* is the first trading session
  after the release.
- **Example (from Yu et al.):** Target's Q3 2017 call was released at 8:00 AM ET
  on 15 Nov 2017 (before the open), so the 3-day window is 15–17 Nov and
  v₃ = −2.726.
- **Main model:** predicts the residual v − STPEV_c. The final prediction adds the
  historical mean back.

> Note: the proposal writes v = log √Σᵢ₌₀^τ (rᵢ − r̄)². The formula that actually
> reproduces DEC's labels includes a 1/τ and uses τ returns. See Section 10.

---

## 4. Data

### Primary: STRUX transcripts
- 11,950 Motley Fool transcripts, 869 NASDAQ and S&P 500 companies, 2017–2024
  (released with the NAACL 2025 STRUX paper, **CC BY-NC-ND 4.0**).
- Already split into participants, prepared remarks and Q&A, with speaker names.
  About 10,200 tokens per call.
- Keep only tickers with **at least 20 calls**, so every test call has a company
  history. Report the resulting counts in the milestone.
- **No labels included:** compute them from adjusted daily closes downloaded with
  `yfinance`, cached in week one.
- **No before/after-market flag:** recover the release time from the transcript
  header where present, and validate the label pipeline against DEC.

### Secondary: DEC
- 1,800 calls, 90 tickers, 2019–2023, with labels, the market-timing flag and the
  rolling split.
- Two roles: **external test set**, and **ground truth for our label code**.

### Preprocessing
1. Sentence splitting.
2. **Masking** company, product and executive names (otherwise identity leaks
   trivially).
3. Chunking into 512-token windows.

**Data policy:** transcript text stays out of any public repository. Both
sources forbid redistribution. Everything lives under the git-ignored `data/`.

---

## 5. Methods

### Backbone: hierarchical encoder (in the style of HTML, Yang et al. 2020)

```
call (~10k tokens)
  ├─ chunk 1 (512) ─→ DeBERTa-v3-base ─→ vector 1
  ├─ chunk 2 (512) ─→ DeBERTa-v3-base ─→ vector 2
  │   ...
  └─ chunk N (512) ─→ DeBERTa-v3-base ─→ vector N
                                  │
            2-layer transformer over the chunk vectors
                                  │
                          one call vector
                                  │
             linear head ─→ [v3, v7, v15, v30]
```

We implement the chunking, the document transformer, the heads and the training
loop ourselves, and download only the pretrained encoder weights.

### M1: residual target
- The head predicts v − STPEV_c, with STPEV computed from **training-period calls
  only**.
- This is a one-way fixed-effects transform: subtracting each company's mean
  removes the lookup-table solution from the objective.

### M2: differencing
- The call vector is the **difference** between the current call and the previous
  call of the same ticker, or a **cross-attention** between them.
- Static company style (CEO's speaking style, jargon, products) cancels out, and
  what remains is what changed this quarter.
- Supported by Choi et al. (2025): the change between a firm's consecutive
  documents predicts returns better than the document itself.

### M3: domain-adversarial training
- A ticker classifier is attached to the call vector through a **gradient
  reversal layer**. The encoder is trained to make it fail.
- The reversal weight (how hard identity is suppressed) is tuned on validation.
- **M3 can be stacked on M1 or M2.**

### Verification: post-hoc probe
- After training, freeze the call vectors and train a **fresh logistic-regression
  probe** to predict the ticker, as Elazar & Goldberg require.
- The training-time adversary's accuracy is not trusted as evidence.

### Stretch
- **INLP on the released DEC embeddings**, which isolates identity removal from
  encoder fine-tuning.
- **LLM per-call summaries** as an alternative input, since Yu et al. found
  summaries the strongest text input. Prompting an LLM to predict volatility
  directly is a baseline, not the method.

---

## 6. Evaluation

### Metrics

| Metric | What it measures | Why |
|---|---|---|
| **MSE** per horizon and averaged | Prediction error | Primary metric. Computed on the **DEC rolling-by-quarter** protocol, so it's comparable to Yu et al.'s published table. |
| **Spearman** between predicted and true residuals | Whether the model ranks calls correctly (which will be more or less volatile than usual) | MSE on a residual target can look good by predicting zero, which is the same as STPEV. Spearman of a constant prediction is zero. |
| **Post-hoc ticker probe accuracy** on frozen call vectors | How much identity remains | Chance is 1/\|tickers\| (≈1.1% on DEC's 90 tickers). |

- **Three seeds per configuration**, reporting mean ± standard deviation.
- **Rolling-by-quarter:** train on earlier quarters, test on the next quarter, and
  slide forward. The model never sees the future.

### Qualitative evaluation
1. Correlation of each model's predictions with STPEV, as in Yu et al. A high
   correlation means the model is acting as a company lookup table.
2. Error broken down by sector, and by prepared remarks vs. Q&A.
3. Inspecting the calls where the identity-free model moves furthest from the
   historical mean.

### Baselines

| Baseline | Description | Question it answers |
|---|---|---|
| **PEV** | Training-free post-earnings volatility baseline (Yu et al.) | History-only reference point |
| **STPEV** | Mean of the same ticker's past post-earnings volatility | Can text beat knowing the company? **The bar that matters.** |
| **Random(Ticker)** | One random vector per ticker, fed to the same head | How far does pure identity get you? |
| **TF-IDF + ridge** | Non-neural text model | Is a neural model needed at all? |
| **Frozen-embedding MLP** | On Yu et al.'s released OpenAI embeddings, using their code | Does our pipeline reproduce their results? |
| **Standard fine-tuning** | Our backbone on the raw target, without M1–M3 | **The key ablation:** what does identity removal change? |
| HTML, ECC Analyzer, KeFVP | Published scores on EC | **Context only:** their labels have the market-timing error |

**The comparison that matters:** identity-free models against STPEV, together with
the probe accuracy that shows whether they really are identity-free.

### How to read the results

| Outcome | Interpretation |
|---|---|
| Standard model ≈ STPEV, high probe accuracy, ~0.95 correlation with STPEV | Company lookup table (confirms Yu et al.) |
| M1 Spearman consistently > 0 across seeds, probe near chance | The call text carries real call-specific signal |
| M1 Spearman ≈ 0, probe near chance | Text adds nothing beyond the company: a clean null result |
| M3 adversary at chance but post-hoc probe high | The Elazar & Goldberg failure mode: identity hidden, not removed |

### Justification (course requirements)
- **Relevance:** transformer encoders for long text, representation learning and
  probing (lectures 3–8 and the interpretability lecture).
- **Technical component:** hierarchical encoder, two new objectives, gradient
  reversal adversary, probe and training loop, all implemented by us.
- **Language data:** full English earnings call transcripts.
- **Feasibility:** public datasets, labels from free price data, the backbone
  fine-tunes in under two hours per run on one A100.
- **Novelty:** not required. We replicate Yu et al.'s baselines and extend their
  analysis with identity-removal training they did not run.

---

## 7. Roles (as written in the proposal)

All three write the report, each drafting the sections closest to their code.

### Songhan Wu (sw4252): data and baselines
- Download STRUX and DEC.
- Cache prices (`yfinance`).
- Build and validate labels, including the before/after-market timing fix.
- Baselines: **STPEV** (and PEV), **Random(Ticker)**, **TF-IDF + ridge**,
  **frozen-embedding MLP**, **LLM-summary** baseline.

### Yanshengtian Dong (yd2920): training pipeline
- Chunk encoding (DeBERTa-v3-base over 512-token chunks).
- The document transformer.
- **Standard fine-tuning** (the ablation).
- **M1** (residual target) and **M2** (differencing / cross-attention).

### Tianzhi Hou (th3258): identity removal and evaluation
- **M3** (domain-adversarial training with gradient reversal).
- The **post-hoc ticker probe**.
- **Nullspace projection** (INLP, stretch).
- **Spearman** metric and plots.
- **Error analysis** (by sector, remarks vs. Q&A, largest departures from the
  historical mean).

### Dependencies between roles

```
Songhan: data + labels ──┬──→ baselines
                         │
                         └──→ Yanshengtian: backbone ──→ standard, M1, M2
                                                │
                                                └──→ Tianzhi: M3, probe on trained
                                                     models, error analysis
```

Tianzhi's work that does **not** wait on the backbone: the metrics code, the
rolling-split iterator, the probe and INLP on DEC's released OpenAI embeddings,
and a GRL prototype on those embeddings.

---

## 8. Compute and budget

- DeBERTa-v3-base: 184M parameters.
- Encoding all STRUX chunks once: about 1 GPU-hour.
- One full fine-tuning run on the filtered set: about 2 hours.
- 8 configurations × 3 seeds ≈ **50 GPU-hours**: about **$185** on-demand A100,
  or **under $80** on spot instances. Covered by per-student GCP credits (amount
  TBA).
- **Fallback if credits run short:** switch to L4 instances and drop M3 to one
  seed.
- LLM API calls for summaries: about **$30**.

## 9. Timeline

| Date | Deliverable |
|---|---|
| 16 Nov | Data downloaded, prices cached, labels validated against DEC |
| **23 Nov** | **Milestone:** all baselines and the standard fine-tuning ablation on DEC, plus the probe on frozen embeddings (so the identity result is in hand) |
| 7 Dec | M1–M3 on STRUX and DEC, three seeds |
| 14 Dec | Analysis, plots, report draft |
| 17 Dec | Final report |

---

## 10. Notes from inspecting DEC (added after the proposal)

DEC is downloaded under `data/raw/` (git-ignored):

| File | Contents |
|---|---|
| `data/raw/dec_repo/SameCompanySameSignal/dataset/DEC.csv` | 1,800 calls × 251 columns: metadata, daily returns, labels, 19 rolling folds, STPEV |
| `data/raw/dec_drive/DEC.json` | Full transcript text, keyed by `<id>.txt` |
| `data/raw/dec_drive/Embeddings/DEC.npz` | OpenAI embeddings `(1800, 3072)` + `ids`, same row order as the CSV |

Source: [github.com/piqueyd/Same-Company-Same-Signal](https://github.com/piqueyd/Same-Company-Same-Signal)
(transcripts and embeddings via the Google Drive link in its README).

**Findings that affect the plan:**

1. **Label formula.** This reproduces every DEC label to ~1e-12:
   v_τ = ln √( (1/τ) Σᵢ₌₁^τ (rᵢ − r̄)² ), using the τ daily returns starting at
   the first session after the release. The proposal's formula lacks the 1/τ and
   sums τ+1 terms. Use the corrected version for STRUX labels.
2. **Ready-made columns.** `lv{3,7,15,30}_future_{τ}` are the labels.
   `stpev_mean_lv*` is STPEV, verified to be the mean of the ticker's *earlier*
   labels only (missing for each ticker's first call).
   `rolling_test_on_{year}_{quarter}_cate` gives 19 folds: one test quarter (90
   calls), earlier quarters randomly split ~2:1 into train/val, later quarters
   `none`.
3. **`p_past_*` / `p_future_*` are daily returns, not prices.** `lv*_past_*` are
   pre-call volatility features, not previous calls' labels.
4. **Transcripts are plain `Speaker: text` turns**, with no section split and no
   release-time header. The remarks vs. Q&A breakdown needs a heuristic (e.g. the
   Operator's first "question" line). The timing flag is in the CSV.
5. **Names are not masked** (the AAPL call says "Apple" 39 times), so masking is
   required.
6. **Calls are long:** median ~9,400 words (≈12k tokens, ≈24 chunks), max ~28k
   words. Budget GPU estimates accordingly.
7. **`quarter` is the calendar quarter of the call date**, not the fiscal quarter.
8. **Coverage:** 90 tickers × 20 calls, 11 sectors, 1,255 before-market and 545
   after-market calls.
9. **Not downloaded:** `DEC2RandomTicker.npz` and `DECRandomAll.npz` (Google
   Drive throttled them). Random(Ticker) is being reimplemented anyway.

### Open items for the milestone report
- Define **PEV** (named but not defined in the proposal).
- Add the missing **KeFVP** citation.
- Correct the label formula.

---

## References

1. Qin & Yang. *What you say and how you say it matters.* ACL 2019.
2. Li et al. *MAEC.* CIKM 2020.
3. Yu, Liu & He. *Same Company, Same Signal.* Findings of ACL 2025.
4. Elazar & Goldberg. *Adversarial removal of demographic attributes from text data.* EMNLP 2018.
5. Ganin et al. *Domain-adversarial training of neural networks.* JMLR 2016.
6. Ravfogel et al. *Null it out (INLP).* ACL 2020.
7. Choi et al. *From text to alpha.* 2025.
8. Lu et al. *STRUX.* NAACL 2025.
9. Yang et al. *HTML: Hierarchical transformer-based multi-task learning for volatility prediction.* WWW 2020.
10. Cao et al. *ECC Analyzer.* ICAIF 2024.
