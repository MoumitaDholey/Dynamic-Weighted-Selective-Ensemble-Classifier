# Dynamic Weighted Selective Ensemble Classifier

Official implementation of **"Dynamic Weighted Selective Ensemble Classifier for Radiomics-Based Early
Response Prediction in [¹⁸F]-FDG PET/CT Breast Cancer Imaging"**, published in *Pattern Recognition and
Machine Intelligence* (PReMI), Springer Nature Switzerland, 2026, pp. 658–668.

**Authors:** Moumita Dholey, Shwet Makadiya, Ritesh J. M. Santosham, Soumendranath Ray, Jayanta Das,
Sanjoy Chatterjee, Rosina Ahmed, Jayanta Mukherjee

**Paper:** [https://doi.org/10.1007/978-3-032-18480-1_67](https://doi.org/10.1007/978-3-032-18480-1_67)

---

## Overview

The classifier combines **global** and **local** fusion of heterogeneous base classifiers.

1. **Base classifiers.** Support Vector Machine, Gaussian Naive Bayes, Decision Tree, K-Nearest
   Neighbours and Logistic Regression are trained on the training set.
2. **Global fusion: trust-based weights.**
   - A Dempster–Shafer trust value is computed for each base classifier from its correct and incorrect
     predictions (belief, uncertainty and trust).
   - The trust values are normalised and transformed with a **modified hyperbolic tangent (MTanh)**
     into ensemble weights.
3. **Local fusion: dynamic ensemble selection.** For every test sample, **META-DES** selects the base
   classifiers that are competent for that sample.
4. **Final prediction.** Weighted soft voting over the selected classifiers:
   C = argmaxₖ Σᵢ Wᵢ · p(k | Tᵢ, x) / Σᵢ Wᵢ.

The method was validated on 15 UCI benchmark datasets and applied to early metabolic response prediction
(CMR vs NCMR) from [¹⁸F]-FDG PET/CT radiomic features of the HYPORT and HYPORT-B studies
(Tata Medical Center, Kolkata).

## Repository structure

```
DWSE-Classifier/
├── DynamicWeightedSelectiveEnsemble.py   # full method and experiment script
├── requirements.txt
└── README.md
```

## Requirements

The script uses internal functions of DESlib that changed after version 0.3.5, and DESlib 0.3.5 needs
NumPy older than 1.24. The tested environment is:

| Package | Version |
|---|---|
| Python | 3.10 |
| numpy | 1.23.5 |
| pandas | 2.3.3 |
| scikit-learn | 1.2.2 |
| deslib | 0.3.5 |
| matplotlib | any recent version |

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data

Each dataset is a CSV file with one row per sample, the feature columns first and the class label in the
**last** column. Every experiment uses a pair of files:

- **Training file:** class-balanced synthetic data (generated with SMOTE/ADASYN), in `./data/synthetic/`.
- **Test file:** the original (imbalanced) data, in `./data/original/`.

```
data/
├── synthetic/
│   ├── HYPORT-A_CT.csv
│   ├── HYPORT-A_PET.csv
│   ├── HYPORT-A_COMBINE.csv
│   ├── HYPORT-B_CT.csv
│   ├── HYPORT-B_PET.csv
│   └── HYPORT-B_COMBINE.csv
└── original/
    ├── HYPORT-A_CT.csv
    ├── HYPORT-A_PET.csv
    ├── HYPORT-A_Combine.csv
    ├── HYPORT-B_CT6.csv
    ├── HYPORT-B_PET6.csv
    └── HYPORT-B_Combine6.csv
```

The radiomic features were extracted with LIFEx (81 PET and 66 CT features per lesion) and reduced
with hybrid feature selection before being saved in this format. The HYPORT and HYPORT-B data are
not included in this repository.

To use your own data, edit `TRAIN_DIR`, `TEST_DIR`, `train_paths` and `test_paths` at the bottom of
`DynamicWeightedSelectiveEnsemble.py`. `train_paths[i]` and `test_paths[i]` form one experiment.

## Running

```bash
mkdir -p results
python DynamicWeightedSelectiveEnsemble.py
```

For each dataset pair, the script starts seven threads, one per evaluation metric. Each thread runs the
full experiment for every weighting method and records its metric.

| Thread (`MODE`) | Metric |
|---|---|
| 0 | accuracy |
| 1 | balanced accuracy |
| 2 | F1 score |
| 3 | precision |
| 4 | recall |
| 5 | AUC |
| 6 | Cohen's kappa |

### Weighting methods

The methods are listed in `WEIGHTMETHOD`; the paper reports the first three.

| ID | Name in results | Description |
|---|---|---|
| 0 | `DS` | normalised Dempster–Shafer trust values |
| 1 | `TanH` | DS + Tanh |
| 32 | `Prop17Norm` | **DS + MTanh (proposed)** |
| 31, 33, 34 | `Prop17`, `Prop18`, `Prop18Norm` | additional transformations that were also explored |

### Output

Results are appended to `./results/classification_result_<training dataset>-<MODE>.csv`, one row per
weighting method. The file has no header row; the columns are:

```
DATASET, CLASS, WEIGHT, SVC, GNB, DTREE, KNN, LGR, DES, PROPOSED, VOTING, BAGGING, BOOSTGRAD, BOOSTADAPT, W
```

- **Base classifiers:** `SVC`, `GNB`, `DTREE`, `KNN` and `LGR`.
- **META-DES alone:** `DES`.
- **The proposed ensemble:** `PROPOSED`.
- **Baselines:**
  - `VOTING`: soft voting
  - `BAGGING`: random forest
  - `BOOSTGRAD`: gradient boosting
  - `BOOSTADAPT`: AdaBoost
- **Weights:** `W`, the weights assigned to the five base classifiers.

The console shows each base classifier's score on the selected metric. It also prints accuracy,
precision, recall, AUC and F1 for the proposed ensemble and the four baselines.

## Results

Balanced accuracy of the proposed DS + MTanh ensemble reported in the paper:

| Dataset | PET | CT | Combined |
|---|---|---|---|
| HYPORT | 98.72% | 98.38% | 100% |
| HYPORT-B | 98.86% | 98.86% | 100% |

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{dholey2026dynamic,
  author    = {Dholey, Moumita and Makadiya, Shwet and Santosham, Ritesh J. M. and Ray, Soumendranath and
               Das, Jayanta and Chatterjee, Sanjoy and Ahmed, Rosina and Mukherjee, Jayanta},
  editor    = {Mitra, Sushmita and Saha, Sriparna and Panigrahi, Bijaya Ketan and Sarkar, Sudeep and
               Chaudhury, Santanu},
  title     = {Dynamic Weighted Selective Ensemble Classifier for Radiomics-Based Early Response
               Prediction in [$^{18}$F]-FDG PET/CT Breast Cancer Imaging},
  booktitle = {Pattern Recognition and Machine Intelligence},
  year      = {2026},
  pages     = {658--668},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  isbn      = {978-3-032-18480-1},
  doi       = {10.1007/978-3-032-18480-1_67}
}
```

## Acknowledgements

- **Dynamic ensemble selection** uses [DESlib](https://github.com/scikit-learn-contrib/DESlib):
  R. M. O. Cruz, L. G. Hafemann, R. Sabourin and G. D. C. Cavalcanti, "DESlib: A Dynamic ensemble
  selection library in Python", *Journal of Machine Learning Research* 21(8), 2020.
- **META-DES:** R. M. O. Cruz, R. Sabourin, G. D. C. Cavalcanti and T. I. Ren, "META-DES: A dynamic
  ensemble selection framework using meta-learning", *Pattern Recognition* 48(5), 1925–1935, 2015.
- **The Dempster–Shafer trust model** follows P. Roy, C. Chowdhury, M. Kundu, D. Ghosh and
  S. Bandyopadhyay, "Novel weighted ensemble classifier for smartphone based indoor localization",
  *Expert Systems with Applications* 164, 113758, 2021.
- **Libraries and data:** base classifiers and baselines use [scikit-learn](https://scikit-learn.org/),
  and the benchmark datasets come from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/).
- **Clinical data:** the in-house PET/CT data were collected at Tata Medical Center, Kolkata, under
  institutional ethics approval.
