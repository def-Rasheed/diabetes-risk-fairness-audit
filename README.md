# Resume & Candidate Shortlisting Audit Tool

Course project for **Applied Ethics in AI System Development**. The tool trains a model that recommends which candidates to interview, measures how it treats people by gender and age group, applies seven bias mitigations, and explains the result in a web app.

> **Academic use only.** The default data is synthetic. The tool is not validated for real recruitment, and nothing here is legal or hiring advice. Do not use it to make decisions about people.

## Quick start

You need Python 3.10 to 3.12. Run everything from the project folder.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                          # tests
python -m src.experiments.run_benchmark   # data, charts, all models, winner (about a minute)
streamlit run app/streamlit_app.py        # web app
```

After installation no internet connection is needed. If the app says the saved models cannot be opened, press its button to run the benchmark again: saved scikit-learn models only open reliably in the version that made them.

## What it does

**Data (Stage A).** `src/data/generate_dataset.py` creates 5,000 candidates with seed 42, of whom 20% are shortlisted. The bias is deliberate and written out in that file: women and people aged 45+ are under-represented, and past recruiters shortlisted them less often than equally qualified others. Career gaps, referrals and promotions also differ by group, so they act as stand-ins for gender. The file keeps an unbiased `audit_true_qualified` column, which no model is trained, tuned or chosen on.

**Baseline and metrics (Stage B).** The data is split 50/25/25 into train, validation and test, stratified by outcome, gender and age group. The baseline is logistic regression (`--model hgb` switches to gradient boosting). It never receives gender or age. `src/metrics/fairness.py` holds the utility, fairness and cost metrics.

**Mitigations (Stage C).** Every method except the raw baseline gets its cutoff tuned on validation. "Baseline, tuned cutoff" is the control: anything it achieves is not due to a mitigation.

| Tier | Method | File |
| --- | --- | --- |
| Pre | SMOTE for mixed data, overall or inside each group | `src/mitigations/pre_smote.py` |
| Pre | Reweighing (Kamiran & Calders) | `src/mitigations/pre_reweighing.py` |
| In | Cost-sensitive, group-aware sample weights | `src/mitigations/in_cost_sensitive.py` |
| In | Logistic regression with a fairness penalty in the loss | `src/mitigations/in_cost_sensitive.py` |
| Post | Group cutoffs for equalized odds (or FNR parity) and for demographic parity | `src/mitigations/post_thresholds.py` |

**App (Stage D).** *Evaluate a candidate* shows the baseline and mitigated decision, the cutoff, the reasons, and whether another gender or age label would change the outcome. *Audit dashboard* compares all methods. *Batch CSV audit* scores a file and exports the report.

## How the winner is chosen

1. The train and validation rows are re-split 20 times. Each time every method is trained, tuned and scored on separate parts, and the results are averaged. Test rows are never used.
2. **Gate:** the average impact ratio must reach 0.80 for gender and for age.
3. **Score:** among those that pass, the highest `(1 - w) * utility + w * fairness` wins, with `w = 0.5`. The formulas are in `src/models/select_winner.py`.

This rule was revised during development, after test results had been seen, and the report should say so. The first version used a single validation split and no gate. Its winner led by 0.004, failed the four-fifths rule on the test set, and raised the cutoff for women aged 45+ on the evidence of about five people. With averaging alone, the unmitigated model led by 0.002 while still failing the four-fifths rule, so the gate was added.

Try other priorities without retraining:

```bash
python -m src.models.select_winner --fairness-weight 0.7
python -m src.models.select_winner --min-impact-ratio 0      # no gate
```

## Useful options

```bash
python -m src.experiments.run_benchmark --fn-cost 1 --fp-cost 1   # both errors cost the same
python -m src.experiments.run_benchmark --model hgb               # gradient boosting
python -m src.experiments.run_benchmark --synthetic               # ignore data/raw/
python -m src.experiments.run_benchmark --smote-backend imblearn  # SMOTENC from imbalanced-learn
python -m src.experiments.run_benchmark --help
python -m src.data.eda                                            # Stage A only
python -m src.models.baseline                                     # Stage B only
```

The default cost is 5 for missing a good candidate and 1 for a wasted interview. A missed candidate loses the opportunity and nobody notices the mistake; a wasted interview costs some time. This is a value judgment, and `artifacts/cost_framings.csv` shows what changes under other choices.

## Using a real dataset

Put a CSV in `data/raw/` and run the benchmark. It needs a yes/no outcome, a gender column, an age or age group column, and at least one feature. Each audited attribute needs at least two groups of 160 or more people. Common names such as `HiringDecision` or `ExperienceYears` are recognized. For other names or coded values, add `data/raw/column_mapping.json`:

```json
{"columns": {"Applicant Sex": "gender", "Outcome": "shortlisted"},
 "values": {"gender": {"0": "Male", "1": "Female"}}}
```

Check the codes against the dataset's own documentation. Columns known only after screening, such as an interview score, are dropped and logged. Without the unbiased truth column, chart 17 is skipped.

## Slides and report

`artifacts/report_sections.md` has tables and text for the report, filled in from the last run. `artifacts/slide_table.md` is the main results table. One possible order for the 12 slides:

| Slide | Content | Source |
| --- | --- | --- |
| 1-2 | Problem, stakeholders, why a missed candidate costs more | this README |
| 3 | Data and class imbalance | charts 01, 02 |
| 4 | Past bias by gender and age together | charts 03, 04 |
| 5 | Why hiding gender is not enough | charts 06, 15 |
| 6 | Baseline: fair on one metric, unfair on another | `report_sections.md` |
| 7 | Methods and the control | mitigation table above, chart 12 |
| 8 | Main results | `slide_table.md`, chart 10 |
| 9 | Cost against fairness | charts 07, 16 |
| 10 | Winner and why | charts 11, 17, "Winner" in `report_sections.md` |
| 11 | App demo | Streamlit |
| 12 | Limitations | next section |

## Limitations

- **The data is synthetic.** The size of every effect follows from numbers we chose. The results show how the methods behave, not how biased real recruiters are.
- **The labels are biased.** Accuracy, recall and equalized odds treat past decisions as correct, so a model that copies old bias can look good on them.
- **The winner still falls short on the test set.** Its gender impact ratio averages 0.82 over the resamples but is 0.77 on the test set.
- **Small groups are noisy.** The test set has 64 women aged 45+, of whom 5 were shortlisted. Do not draw conclusions from their individual rates.
- **The top methods are nearly tied.** Other costs, weights or random splits can change the winner.
- **Better recall costs interviews.** With the default costs the winner shortlists 45% of candidates; past recruiters shortlisted 20%. A team with few interview slots needs a different cost setting or a fixed quota.
- **Group cutoffs may be unlawful.** They treat people differently by gender and age. US law, for example, restricts adjusting employment test cutoffs by sex. The app warns about this, and a real deployment would need legal advice.
- **The four-fifths rule is a rule of thumb**, not proof of fairness or a legal safe harbor.
- **Two attributes only.** The synthetic data has two gender values and leaves out disability, ethnicity and others.

## Project layout

```text
app/streamlit_app.py            web app
src/config.py                   paths, seed, costs, column names
src/data/                       generator, loader, exploratory analysis
src/metrics/fairness.py         all metrics
src/mitigations/                pre-, in- and post-processing
src/models/                     baseline, training, winner, explanations
src/experiments/                benchmark, charts, report text
src/service.py                  what the app calls
notebooks/                      end-to-end walkthrough
tests/                          test suite
artifacts/                      created by the benchmark (not in git)
```
