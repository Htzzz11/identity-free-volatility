# Final report

Draft of the COMS 4705 final report, on the branch `final-report`. Everyone (and
everyone's agent) works on this branch. Built from the official template.

**Deadline:** 17 December, 23:59 according to Shawn. Confirm on Gradescope/Ed.

## Rules from the template

- 6 to 8 pages including title, abstract, figures and tables. Page 9 onward is not graded.
  References and team contributions do not count. No appendix.
- The PDF must use this template. One submission per team, tag all members.
- Code goes to Gradescope as a zip of at most 1 MB, without data or checkpoints.
- A qualitative analysis is required (Section 6).
- The report should show that we used the mentor's feedback on the proposal and the milestone.
- Reports are posted on the course website unless we opt out in a private Ed post.

## How to work here

1. `git fetch && git switch final-report && git pull --rebase` before you start.
2. One file per section in `sections/`. Edit your own files, commit small, push often.
   Tell the others before you edit a file you do not own.
3. Open items are `\todo{Owner}{...}` and `\tbd` (red in the PDF). List them with
   `grep -rnE '\\(todo|tbd)' report/sections`. Delete the macro when the item is done.
4. Only write numbers that come from a saved prediction file or a script in this repo. Never
   fill a gap with an estimate. DEC numbers: `uv run python report/numbers/make_numbers.py`.
5. Never commit transcript text, or anything under `data/` or `results/`. This repo is public.
6. Build: `cd report && tectonic main.tex` (or upload the folder to Overleaf). The PDF is not in git.

## Open items

Owners follow the split in the proposal. Change them if that is wrong.

| Owner | Item | File |
|:--|:--|:--|
| Shawn | End-to-end M2 and its control: 3 seeds on 4 test quarters, running until 15 December | `05_results`, `07` |
| Shawn | Architecture diagram (optional) | `03_approach` |
| Tianzhi | M3 results over lambda: probes, residual MSE, ticker R2, whether H2 holds | `05_results` |
| Tianzhi | Standard model on the final probe split | `05_results` |
| Tianzhi | M3 training details | `03_approach`, `04_experiments` |
| Tianzhi | Error analysis: sector, example calls, the 2022 quarters | `06_analysis` |
| Songhan | Abstract, introduction, final pass on length and wording | `00`, `01` |
| All | Conclusion, own line in team contributions | `07`, `08` |

Promised in the milestone but not in the draft yet. Do them or say in one line why not:
probe control task and MDL, unseen-company split, Diebold-Mariano tests (the draft has
intervals from resampling companies instead). Name masking: the TF-IDF run with a shared
vocabulary is a partial answer.

## Correction to the milestone

The milestone said that end-to-end training beat the frozen model in "9 of 10 quarters". That count
was wrong. On those 10 quarters it is 7 with the same seed (2021), or 5 against the 3-seed mean of the
frozen model. The final number, with 3 seeds each, is **7 of 12**. The MSE values were right.

## Where the numbers come from

| Numbers | Source |
|:--|:--|
| Table 1, Figure 1, intervals, quarter counts | `report/numbers/make_numbers.py` |
| End-to-end M1 and frozen M1 (Table 1), ticker share of the predicted residual | `report/numbers/make_numbers.py` |
| Frozen M2 and its control (Table 1), TF-IDF follow-up | `docs/results_m1_m2_tfidf.md` (PR #8) |
| Table 2, our frozen model on STRUX | `scripts/run_hier.py --corpus strux` |
| Shrunk STPEV with the weight chosen on validation | `report/numbers/stpev_shrink_val.py` |
| Table 2 (STRUX) | `scripts/run_baselines.py --corpus strux` |
| Table 3 (M1 and M2, ridge) | `scripts/analysis/m2.py openai` |
| Table 4 (erasure) | `scripts/analysis/erasure.py`, PR #5 |
| Table 4 (77.3% and 83.3%) | `scripts/probe_ticker.py`, PR #3 |
| Ticker R2 of the true labels | `scripts/analysis/r2.py` |
