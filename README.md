# Student Performance Studio

[![Automated verification](https://github.com/Ahmed-Mohamed-610/student-performance-studio/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ahmed-Mohamed-610/student-performance-studio/actions/workflows/ci.yml)

A Streamlit educational machine-learning studio for fictional study routines, model comparisons and transparent hold-out evaluation.

**Original project:** [Ahmed Khater — smart](https://github.com/hamedxx420-rgb/smart) (commit `1ea5771340daa24f3475b37b8fbd0a5b784e18e8`). This repository is an independently tested portfolio revision of that project, not a claim of sole authorship or independent production deployment. The original upstream files and dataset remain separate.

## Interface preview

![Actual Student Performance Studio interface](docs/actual-interface.jpg)

*Historical capture on the original educational dataset, showing aggregate held-out results and fictional scenario inputs. The public demo uses independently generated fictional data; its metrics differ.*

[Explore the full portfolio](https://ahmed-mohamed-610.github.io/portfolio/#projects).

## Features

- Interactive fictional study-routine inputs, score-estimate comparison and neighbor share.
- Linear regression and 5-neighbor KNN, preserving the original model families.
- Fixed feature list, identical feature vectors grouped into the same partition, train-only imputation, scaling and categorical encoding.
- Hold-out metrics, baseline comparisons, scatter plot and confusion matrix.
- Dark responsive UI, explicit methods and limits; no real student information, uploads, or account data.

## Quick start

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows: alternatively double-click `START_HERE.bat`.

The demo starts with the **640-row fictional dataset** in `data/demo_student_performance.csv`. Generate it again with `python generate_demo_data.py`. It is independently generated with a fixed random seed and a documented illustrative equation, not copied, sampled or derived from student records.

## Verify

```bash
python -m unittest test_model test_app -v
```

Optional local report: `python -m pip install matplotlib`, then `python render_evaluation.py` to produce a chart and JSON from the demo fixture. The tests include the real Streamlit entry point, repeated seeded partitioning, feature-group isolation, train-only preprocessing, scenario input validation and a slider interaction that changes the model output.

## Historical evaluation (not the public demo fixture)

The previous private portfolio revision was evaluated on the original supplied dataset. This historical experiment used a fixed first fold of stratified grouped five-fold splitting (seed 42); 6,607 source rows, one out-of-range exam score excluded, 5,285 training and 1,321 held-out rows. It reported:

| Metric | Model | Naive baseline |
| --- | ---: | ---: |
| Linear regression MAE | 1.342 points | 2.906 points |
| KNN balanced classification accuracy | 83.66% | 50.00% |

Regression RMSE was 2.620 and R² was 0.560; standard classification accuracy was 83.95%. These are in-dataset, retrospective results on a particular supplied dataset, not real-world performance, not results of the synthetic fixture, and not an external validation. The real-source dataset and notebook are intentionally **not** redistributed because its acquisition rights, license and reuse context were not independently verified. Reproducing the historical run would require lawfully obtaining the exact source file with confirmed permission and invoking `train_models(path_to_licensed_data)` locally. Do not upload such data to this public repository.

## Responsible use

Educational fictional scenarios only. The original illustrative 67-point classification threshold is not any school's grading policy. Models describe associations, not causal effect, fairness, a probability of passing, or evidence for grading, admissions, triage, or intervention. No real learner should be evaluated using this tool. Sensitive/background fields are intentionally excluded but that does not establish fairness.

The synthetic fixture is part of this revision; no license or permissions for the original dataset or original upstream code are asserted. Public package excludes raw source data, notebook, previous student results and any credentials.

### Input robustness
Nonfinite numeric inputs are treated as missing before train-only imputation. Validation fails explicitly if a grouped partition cannot represent both illustrative classes, instead of reporting misleading metrics. Regression tests cover nonfinite features.

### Current demo captures
Actual local Chromium renderings, 2026-12-28, using only fictional/synthetic data. All non-loopback requests were blocked during testing.

![Desktop demonstration](docs/current-demo-desktop.jpg)

[Mobile demonstration](docs/current-demo-mobile.jpg)
