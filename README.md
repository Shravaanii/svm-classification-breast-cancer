# Breast Cancer Classification with SVM

Comparing a linear SVM and an RBF (non-linear) SVM on the Breast Cancer Wisconsin dataset, with all 30 features and with the top 8 picked by mutual information. C and gamma are tuned with cross validation.

**Tools used:** Python, Shell, Batch, pandas, scikit-learn, matplotlib, seaborn, Jupyter

Dataset: Breast Cancer Wisconsin (Diagnostic), 569 tumours, 30 features, 212 malignant (1) and 357 benign (0). Same dataset as my logistic regression project, this one is about SVMs.

## What I did

- one stratified 80/20 split, saved to `data/train.csv` and `data/test.csv`, used by every script
- ranked the features with mutual information on the **training set only** (so the feature choice never sees the test data)
- built a scaler + SVM pipeline (scaling matters a lot for SVM: without it RBF accuracy drops from 0.97 to 0.90 in my quick test)
- tuned C for the linear SVM and C + gamma for the RBF SVM with 5-fold grid search on the training set
- trained 4 models: linear / RBF x all 30 features / top 8 features, and tested each once on the test set
- drew the decision boundary and margins on a 2D PCA view

## Results (test set, 114 tumours, 42 malignant)

| model | best params | CV ROC-AUC | accuracy | precision | recall | ROC-AUC | support vectors |
|---|---|---|---|---|---|---|---|
| linear SVM, all 30 | C=0.1 | 0.994 | **0.982** | 1.000 | **0.952** | 0.996 | 52 |
| RBF SVM, all 30 | C=100, gamma=0.001 | 0.996 | 0.974 | 1.000 | 0.929 | 0.996 | 43 |
| linear SVM, top 8 | C=1 | 0.986 | 0.974 | 1.000 | 0.929 | 0.998 | 67 |
| RBF SVM, top 8 | C=10, gamma=0.01 | 0.985 | 0.956 | 0.974 | 0.905 | 0.997 | 77 |

- all four models are very close (ROC-AUC 0.996-0.998), the differences are 1-3 tumours out of 114
- the **linear SVM with all features** did best: only 2 missed cancers and no false alarms. The RBF kernel didn't add anything, which means the two classes are almost linearly separable
- the tuned RBF ended up with a tiny gamma (0.001), which makes it behave almost like a linear model anyway
- using only the top 8 features was slightly worse but still 97% accurate with almost 4x fewer features
- the top 8 features are all about tumour size and concave points (radius, perimeter, area worst/mean, concave points)

![roc curves](images/roc_curves.png)

![decision boundaries](images/decision_boundaries_pca.png)

The boundary plot uses PCA to squash 30 features into 2 just so it can be drawn, the real models use all the features.

## What C and gamma do (from `notebooks/experiments.ipynb`)

- **C**: how much the SVM is punished for misclassified training points. Small C = wider margin, more mistakes allowed (simpler model). Big C = narrow margin, tries to classify every training point
- **gamma** (RBF only): how far one training point's influence reaches. With gamma = 1 the model got 100% on training data but only 63% on test, a clear case of overfitting

![feature ranking](images/feature_mi_ranking.png)

## Files

```
data/breast_cancer.csv          original data
data/train.csv, data/test.csv   the split (made by prepare_data.py)
src/prepare_data.py             checks, encoding, train/test split
src/feature_selection.py        mutual information ranking (train set only)
src/model.py                    grid search, 4 SVM models, plots
src/run_all.py                  runs everything in order
run_all.sh                      one-click run for mac / linux / git bash
run_all.bat                     one-click run for windows
notebooks/experiments.ipynb     quick tests: scaling, gamma
images/                         charts
results/                        test_metrics.csv, results.json, feature_mi_ranking.csv
```

## How to run

Windows: double click `run_all.bat` (or type `run_all.bat` in Command Prompt)

Mac / Linux / Git Bash:
```
bash run_all.sh
```

Both create a virtual environment, install the requirements and run everything. Or manually:
```
pip install -r requirements.txt
python src/run_all.py
```
