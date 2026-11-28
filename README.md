# Loan Approval with KNN

![tests](https://github.com/Aranya2801/Loan-Approval-KNN/actions/workflows/tests.yml/badge.svg)

A small but careful study of k-nearest neighbours on a loan approval dataset: 226 applications, two features (number of existing loans, credit score) and a yes/no label for whether the loan was given.

The dataset is tiny, which is exactly why I found it interesting. With only two features you can plot everything and actually see what the model is doing, and with only 226 rows the usual "just run cross-validation" habits start giving misleading numbers. The questions I wanted to answer:

1. How much does feature scaling matter for KNN here, compared to choosing k?
2. The data has lots of repeated rows. Does that make standard cross-validation over-optimistic?
3. After tuning properly, is KNN actually better than simpler models, or does it just look that way?

I also wrote KNN from scratch in numpy (`loanknn/knn.py`) and test it against scikit-learn's implementation, mostly to make sure I understood the details (tie handling, distance weighting with exact matches, Minkowski p).

![data](figures/data_scatter.png)

## TL;DR

- **Scaling is the single biggest decision.** Unscaled KNN peaks at 0.818 accuracy, min-max/standard/robust scaling all reach 0.931. Credit score ranges over ~800 points and existing loans over 3, so without scaling the distance basically ignores the number of loans.
- **42% of rows are duplicates of another row's features** (130 unique points for 226 rows), and 8 points appear with both labels. With ordinary KFold, ~60% of test rows have an identical twin in the training fold. For k ≥ 3 this inflates accuracy by 1–2.4 points. All results below use grouped CV so the same applicant profile never appears on both sides of a split.
- **Tuned KNN (nested CV) gets 0.920**, essentially tied with logistic regression (0.920) and random forest (0.924). A corrected resampled t-test finds no significant difference between them (p > 0.78). KNN is clearly better than unscaled KNN, naive Bayes and a depth-3 tree.
- The best any model could possibly do on this exact data is **0.951** (because of the conflicting duplicates), so the good models are within ~3 points of the ceiling. Most remaining errors are in the 400–460 score band with no existing loans, where the labels are genuinely mixed.

## The data

`data/raw/Loan_Approval_KNN.xlsx` is the original workbook. `data/loans.csv` is the cleaned copy everything runs on.

| column | values | |
|---|---|---|
| `existing_loans` | 0–3 | number of loans the applicant already has |
| `credit_score` | 84–900 | |
| `loan_given` | 0 / 1 | target, 39.8% approved |

A few things came up while checking the workbook (`loanknn/data.py::audit`, numbers in `results/data_audit.json`):

- Sheets 1 and 3 are identical. Sheet 2 ("Loan Distribution") looks like an older working copy: its "Credit Score" column is actually the score on a different scale (5,000–50,000, correlation 0.99999 with the real one), 24 values in it are missing, it has 223 rows instead of 226, and some labels disagree with sheet 1. I use sheet 1 only.
- Only 130 distinct (loans, score) pairs. 96 rows repeat an earlier row's features.
- 8 of those pairs have both labels (e.g. score 439 with no loans appears 9 times: 2 approved, 7 rejected).

The pattern is easy to see in the scatter plot: with no loans you need roughly 450+, with one loan about 600+, with two about 830+, and nobody with three loans was approved.

## Method

Everything is in `experiments/run_all.py` and is seeded, so the numbers here should reproduce exactly.

**Evaluation.** Stratified *grouped* 5-fold CV repeated 10 times (50 folds), where the group is the (loans, score) pair. The same 50 splits are reused for every model so comparisons are paired.

**Hyper-parameter tuning.** Nested CV. The inner loop (grouped 5-fold) picks scaler ∈ {min-max, standard, none}, k ∈ {1, 3, …, 31}, weights ∈ {uniform, distance} and p ∈ {1, 2}; the outer loop only scores. Reporting the inner-loop best score instead would be biased upward.

**Statistics.** For comparing models I use the Nadeau & Bengio corrected resampled t-test. A plain paired t-test over CV folds is far too confident because training folds overlap; the correction inflates the variance by (1/J + n_test/n_train).

**Metrics.** Accuracy (main), balanced accuracy, ROC-AUC and Brier score (for probability quality).

## Results

### 1. Duplicates and cross-validation leakage

| k | row-level KFold | grouped KFold | difference |
|---|---|---|---|
| 1 | 0.912 | 0.931 | −0.018 |
| 3 | 0.937 | 0.926 | +0.011 |
| 5 | 0.938 | 0.918 | +0.020 |
| 9 | 0.895 | 0.871 | +0.024 |
| 15 | 0.883 | 0.860 | +0.023 |

(min-max scaled KNN, uniform weights)

For k ≥ 3 the usual KFold overstates accuracy by 1–2.4 points because the model gets to "look up" an identical training row. k=1 goes the other way, which surprised me at first. My reading is that the duplicated points are concentrated in the noisy 400–460 band, so copying the label of an exact twin is close to copying a coin flip, while with grouped splits the nearest *different* point is usually on the right side of the boundary. Either way, the row-level numbers are not trustworthy here.

### 2. Scaling vs. choice of k

![k curves](figures/k_vs_accuracy_by_scaler.png)

| | best k | accuracy |
|---|---|---|
| no scaling, uniform | 27 | 0.818 |
| no scaling, distance | 31 | 0.777 |
| min-max / standard / robust | 1 | 0.931 |

All three scalers give practically the same curve, so *which* scaler doesn't matter much; scaling at all does. Distance weighting helps a lot at large k (it stops far-away neighbours from outvoting near ones) but doesn't change the best result.

Small k wins on scaled data. That makes sense once you look at the plot: the classes are separated by a step-shaped boundary and the clusters at 1–3 loans are small, so a big neighbourhood at those levels pulls in points from the 0-loan row.

### 3. How much should "existing loans" count?

To make the scaling result more concrete I added a weight `w` on the existing-loans axis after min-max scaling (`KNN(feature_weights=[w, 1])`). `w = 1` is plain min-max; `w ≈ 0.004` is mathematically the same as using the raw unscaled features.

![weight](figures/existing_loans_weight.png)

Accuracy climbs steeply between w = 0.01 and w = 0.2 and then flattens out. Once one extra loan counts for roughly 50–200 points of credit score, the neighbourhoods stop crossing between loan levels and adding more weight changes nothing. This also explains why every scaler works equally well: they all put w well inside the plateau.

### 4. Model comparison

Grouped 5-fold × 10 repeats. p-values are corrected resampled t-tests against nested-CV KNN.

| model | accuracy | balanced acc. | ROC-AUC | Brier | p vs tuned KNN |
|---|---|---|---|---|---|
| Random forest | 0.924 ± 0.062 | 0.914 | 0.941 | 0.069 | 0.79 |
| **KNN, nested-CV tuned** | **0.920 ± 0.064** | 0.912 | 0.922 | 0.073 | – |
| Logistic regression | 0.920 ± 0.046 | 0.907 | 0.960 | 0.081 | 0.98 |
| KNN k=5, min-max | 0.918 ± 0.064 | 0.909 | 0.941 | 0.071 | 0.89 |
| SVM (RBF) | 0.877 ± 0.061 | 0.858 | 0.956 | 0.091 | 0.18 |
| Logistic + one-hot loans | 0.864 ± 0.062 | 0.849 | 0.939 | 0.102 | 0.09 |
| Decision tree (depth 3) | 0.842 ± 0.069 | 0.846 | 0.891 | 0.127 | 0.01 |
| KNN k=5, unscaled | 0.810 ± 0.072 | 0.803 | 0.863 | 0.147 | <0.001 |
| Gaussian NB | 0.789 ± 0.068 | 0.764 | 0.866 | 0.160 | <0.001 |
| Majority class | 0.602 ± 0.006 | 0.500 | 0.500 | 0.398 | <0.001 |

![comparison](figures/model_comparison.png)

Inside the nested CV, the inner search chose min-max scaling 18/20 times, Manhattan distance (p=1) 20/20, uniform weights 17/20 and k ∈ {1, 3} in 19/20 folds (`results/nested_cv_selected_params.json`), so the tuning is quite stable.

Honest take: on this data KNN is as good as anything else I tried, but not better. Logistic regression has the best ROC-AUC (0.960) and much lower fold-to-fold variance, and it's one line of maths you can explain to someone. Logistic regression doing well with a straight-line boundary also tells you the step-shaped rule in the data is close enough to linear for 226 points. KNN's advantage is that it needs no assumption about that shape, and it gives slightly better calibrated probabilities (Brier 0.073 vs 0.081).

### 5. Decision boundaries

![boundaries](figures/decision_boundaries.png)

This is the figure that made the scaling issue click for me. Unscaled KNN draws almost vertical boundaries – it's effectively a credit-score-only model and approves people with one or two loans and a score of ~550. After min-max scaling, the boundary steps up with each extra loan, which is what the data actually shows. The depth-3 tree misses the 1-loan and 2-loan steps because it spends its splits elsewhere.

## Limitations

- 226 rows and 2 features. The conclusions are about this dataset; I wouldn't claim KNN is or isn't good for credit scoring in general from this.
- I don't know where the data originally came from or how labels were decided, so I can't tell whether the conflicting duplicates are label noise or real applicants with information that isn't in these two columns.
- The ± values are standard deviations over the 50 folds, not confidence intervals. Fold scores are correlated, which is why I rely on the corrected t-test rather than on overlapping error bars.
- A real lending model would need fairness checks, monotonicity constraints (a higher score shouldn't ever lower your chances) and far more features. None of that is in scope here.

## Running it

```bash
git clone https://github.com/Aranya2801/Loan-Approval-KNN.git
cd Loan-Approval-KNN
pip install -r requirements.txt

python -m pytest -q                 # 40 tests, ~2 s
python experiments/run_all.py       # all experiments, ~2 min; writes results/ and figures/
```

`make test`, `make experiments` and `make quick` (fewer repeats, used in CI) do the same.

Using the classifier on its own:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from loanknn import KNN, load, xy

X, y = xy(load())
model = make_pipeline(MinMaxScaler(), KNN(k=3, p=1)).fit(X, y)
model.predict([[0, 620], [2, 600]])   # -> [1, 0]
```

## Project layout

```
loanknn/
  knn.py            KNN from scratch (sklearn-compatible, optional per-feature weights)
  data.py           loading, validation, duplicate groups, workbook audit
  evaluation.py     repeated grouped CV, corrected t-test, noise ceiling
  plots.py          figures
experiments/
  run_all.py        every experiment in this README
notebooks/
  01_exploration.ipynb   EDA, duplicate analysis, error analysis
tests/              pytest suite (incl. equivalence with sklearn's KNeighborsClassifier)
data/               raw workbook + clean CSV
results/            JSON outputs of run_all.py
figures/            PNGs used above
```

## References

- C. Nadeau and Y. Bengio. *Inference for the Generalization Error.* Machine Learning 52, 2003. (corrected resampled t-test)
- S. Varma and R. Simon. *Bias in error estimation when using cross-validation for model selection.* BMC Bioinformatics 7, 2006. (why nested CV)
- T. Cover and P. Hart. *Nearest neighbor pattern classification.* IEEE Trans. Information Theory, 1967.

## License

MIT – see [LICENSE](LICENSE).
