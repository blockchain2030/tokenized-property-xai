# Multimodal fusion and explainability on a synthetic tokenized-property benchmark

Code, data and results for the manuscript *Evaluating Multimodal Fusion and Explainability for
Tokenized Property Investment Decisions on a Synthetic Benchmark* (IAENG International Journal of
Computer Science, manuscript IJCS_260614Xs).

Every number in `results/` and every figure in `figures/` is produced by the scripts in
`experiments/`, run on the workbook in `data/`.

## Data

`data/tokenized_property_benchmark.xlsx` holds the Multimodal Tokenized Property Benchmark
Dataset: 1,250 **synthetic** records dated 2024-01-01 to 2025-12-31, with 1,049 cases labeled
suitable and 201 unsuitable. The `Master_Dataset` sheet is the model input. The workbook does not
document how the values were generated.

The benchmark provides features for each data type, not raw data. There are no documents, images
or transaction graphs.

| Modality   | Inputs (36 after one-hot encoding) |
|------------|------------------------------------|
| Numerical  | property value, token price, total tokens, annual rent, rental yield, occupancy rate, liquidity ratio, volatility index, trading volume, market momentum |
| Textual    | document length, whitepaper risk score, document type, disclosure sentiment, dominant risk clause |
| Visual     | image count, property condition score |
| Blockchain | token holders, monthly transactions, holder concentration, transaction-graph density, average gas fee, wallet age, network |

Location, platform and source fields are excluded.

## Protocol

* **Cross-validation:** 5 x 5 repeated stratified cross-validation (seed 42). Features are
  standardized inside each fold.
* **Models:** a majority-class reference; four single-modality logistic regressions; early fusion
  (logistic regression, gradient boosting, MLP); stacked late fusion; intermediate fusion without
  attention; and the proposed self-attention fusion, written in JAX.
* **Significance:** Nadeau-Bengio corrected resampled t-test on fold-level ROC-AUC, Holm-adjusted.
* **Ablation:** leave-one-modality-out, with each configuration retrained from scratch.
* **Temporal hold-out:** train on 2024, test on 2025. Missing modalities are tested at inference.
* **Explanations:** SHAP permutation explainer, deletion and insertion curves against random
  orderings, and stability across explainer seeds and retrained models.
* **Tuning:** the two neural fusion models were tuned on an inner validation split of one
  preliminary five-fold split, and the settings were then fixed for all folds.
* **MLP baseline fix:** the early-fusion MLP first used sklearn's accuracy-based early stopping,
  which collapsed to the majority class on about half the folds. It was rerun without early
  stopping, and only that run is reported.

## Main results (mean over 25 folds)

| Model | ROC-AUC | Balanced accuracy |
|-------|---------|-------------------|
| Best single modality (textual) | 0.829 | 0.582 |
| Early fusion: logistic regression | **0.983** | **0.881** |
| Intermediate fusion without attention | 0.976 | 0.865 |
| Self-attention fusion (proposed) | 0.799 | 0.624 |

The proposed attention model is significantly worse than logistic regression, gradient boosting,
late fusion and the same network without attention (Holm-adjusted p < 0.05). The other results are
in `results/`:

* **Tests:** `cv_tests.csv`
* **Ablation:** `ablation_summary.csv`
* **Temporal hold-out:** `temporal_holdout.csv`
* **Missing modalities:** `missing_modality.csv`
* **Explanation checks:** `faithfulness.csv`, `stability_misc.json`

## Reproduce

```
pip install -r requirements.txt
cd experiments
python run_cv.py        # cv_folds.csv, ablation_folds.csv            (~7 min on 2 CPU cores)
python summarise.py     # cv_summary.csv, cv_tests.csv, ablation_summary.csv
python run_xai.py       # temporal hold-out, missing modality, SHAP, faithfulness, stability
python run_curves.py    # faithfulness_curves.json and the LR top-5 overlap
python make_figures.py  # figures/fig1-fig6 at 600 dpi
```

## `src/`

`src/` is a PyTorch sketch of the raw-data encoders (BERT, ResNet-50, GAT) that the framework
would use on real documents, images and transaction graphs. **It has not been trained or
evaluated, and no reported number comes from it.**

## Repository history

Earlier commits contained `validate_manuscript_results.py`, `run_all.py` and a `results/` folder.
Those files reproduced numbers from earlier manuscript versions by typing them in and constructing
fold scores; they did not come from experiments. They also included placeholder figures. All of
these have been removed and replaced by the experiments above.
