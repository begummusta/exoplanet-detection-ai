# Exoplanet Detection with AI

Classifying Kepler Objects of Interest (KOI) as **Confirmed exoplanets** or **False Positives** with five machine learning algorithms (Naive Bayes, SVM, KNN, Random Forest, Decision Tree),.

## Background

The Kepler telescope found planets with the **transit method**: when a planet passes in front of its star, the star's brightness drops slightly and periodically. The depth, spacing and duration of these dips give the planet's radius and orbit. Eclipsing binaries and background stars can imitate this signal, so every candidate must be vetted. Machine learning can help separate real planets from false alarms.

## Data

`data/cumulative.csv` is the Kepler Cumulative KOI table (NASA Exoplanet Archive, also on Kaggle). `data/Kepler_Cumulative_Data.xlsx` is the same table in Excel format.

| Class | Objects |
|---|---|
| Confirmed | 2,293 |
| Candidate | 2,248 |
| False Positive | 5,023 |
| **Total** | **9,564** (50 columns) |

## Method

1. **Labels:** only Confirmed (1) and False Positive (0) are used. Candidates have no final label and are excluded, leaving 7,316 objects.
2. **Leakage control:** `koi_pdisposition`, `koi_score` and all `koi_fpflag_*` columns are removed because they reveal the label almost directly (switch with `USE_FPFLAGS` in the script). Identifier and text columns and fully empty columns are dropped as well. 36 numeric features remain.
3. **Preprocessing:** median imputation for all models, plus standard scaling for Naive Bayes, SVM and KNN.
4. **Split:** stratified 80/20 train-test split (`random_state=42`); the test set has 1,464 objects (1,005 False Positive, 459 Confirmed). 5-fold stratified cross-validation is run on the training set.
5. **Models:**
   - Naive Bayes: `GaussianNB`
   - SVM: RBF kernel, `C=1.0`
   - KNN: `n_neighbors=5`
   - Random Forest: 300 trees
   - Decision Tree: `max_depth=8`

## Results

Positive class = Confirmed. Full table: `results/model_sonuclari.csv`.

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.9395 | 0.9413 | 0.9268 | 0.8824 | 0.9040 | 0.9805 |
| Decision Tree | 0.9111 | 0.9208 | 0.8871 | 0.8562 | 0.8714 | 0.9337 |
| KNN | 0.8917 | 0.9016 | 0.8234 | 0.8736 | 0.8478 | 0.9466 |
| SVM | 0.9117 | 0.9078 | 0.8876 | 0.8083 | 0.8461 | 0.9676 |
| Naive Bayes | 0.7027 | 0.7097 | 0.5196 | 0.9804 | 0.6792 | 0.8196 |

- Random Forest performs best overall.
- Naive Bayes finds almost every planet (recall 0.98) but accepts 416 of 1,005 false positives (41%), so its precision is low.
- The top Random Forest features are the uncertainty terms of stellar temperature (`koi_steff_err1`, `koi_steff_err2`), followed by planet radius (`koi_prad`) and transit duration terms. The model may partly learn measurement quality rather than planet physics; removing the uncertainty columns and re-testing would check this.

Figures: `figures/model_karsilastirma.png`, `figures/confusion_matrices.png`, `figures/feature_importance.png`.

## Run it

```bash
pip install -r requirements.txt
python exoplanet_ml.py
```

Run from the repository root. The script reads `data/cumulative.csv` and writes `results/model_sonuclari.csv` and the three figures into `figures/`. Re-running reproduces the reported results.

## Metrics in brief

- **Accuracy:** (TP+TN) / all predictions
- **Precision:** TP / (TP+FP), how many predicted planets are real
- **Recall:** TP / (TP+FN), how many real planets were found
- **F1:** 2PR / (P+R), balance of precision and recall
- **ROC-AUC:** area under the ROC curve; 1.0 is perfect, 0.5 is random

## Repository structure

```
exoplanet_ml.py   Training and evaluation script
requirements.txt  Python dependencies
data/             Kepler cumulative KOI table (CSV and XLSX)
results/          Model comparison table (CSV)
figures/          Model comparison, confusion matrices, feature importance
```

## Future work

Remove uncertainty columns and re-test, tune hyperparameters, score the 2,248 unresolved Candidates, and evaluate on TESS data.
