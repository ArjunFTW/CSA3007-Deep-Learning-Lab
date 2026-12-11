# CSA3007 – Deep Learning Lab (Experiments before CAT-1)

**Name:** Arjun Jain | **Reg No:** 24BAI10437 | **Programme:** B.Tech CSE (AI & ML), VIT Bhopal University

Five Artificial Neural Network (ANN) experiments built with TensorFlow/Keras on Google Colab. This repository holds the notebooks (with outputs), every dataset used, the trained models, the results and the complete Word lab record.

## Repository structure

```
CSA3007-Deep-Learning-Lab/
├── notebooks/      5 Colab notebooks, executed (graphs and outputs visible on GitHub)
├── datasets/       all 5 datasets used in the experiments
├── models/         trained models (.keras) + fitted preprocessors (.pkl)
├── results/        metrics (JSON/CSV) and all output figures
└── lab_record/     Word lab record (Aim, Theory, Algorithm, Program, Output, Result)
```

## Experiments

| # | Experiment | Dataset | Notebook | Result |
|---|---|---|---|---|
| 1 | Handwritten Digit Recognition Using ANN | MNIST | [Exp1](notebooks/Exp1_MNIST_Digit_Recognition_ANN.ipynb) | 97.52% test accuracy |
| 2 | Email Spam Classification Using ANN | SMS Spam Collection | [Exp2](notebooks/Exp2_Spam_Classification_ANN.ipynb) | 98.03% accuracy, 0.944 precision, 0.906 recall |
| 3 | House Price Prediction Using ANN | California Housing | [Exp3](notebooks/Exp3_House_Price_Prediction_ANN.ipynb) | MAE 0.348 (≈ $34.8k), RMSE 0.522 (≈ $52.2k), R² 0.792 |
| 4 | Multiclass Flower Classification Using ANN | Iris | [Exp4](notebooks/Exp4_Iris_Multiclass_ANN.ipynb) | 96.67% test accuracy |
| 5 | Effect of Hidden Layers and Hyperparameters on ANN Performance | Breast Cancer Wisconsin | [Exp5](notebooks/Exp5_Hyperparameter_Study_ANN.ipynb) | 23 configurations compared; underfit / good fit / overfit identified ([summary](results/exp5_summary.csv)) |

## Datasets

| Folder | File | Description |
|---|---|---|
| `datasets/mnist/` | `mnist.npz` | 70,000 grayscale 28×28 handwritten digits (60k train / 10k test). Keys: `x_train`, `y_train`, `x_test`, `y_test`. |
| `datasets/sms_spam/` | `SMSSpamCollection.tsv` | 5,572 SMS messages labelled `ham` / `spam` (tab-separated: label, message). Source: UCI ML Repository. |
| `datasets/california_housing/` | `california_housing.csv` | 20,640 districts, 8 features; target `MedHouseVal` in units of $100,000. |
| `datasets/iris/` | `iris.csv` | 150 flowers, 4 features, 3 species. |
| `datasets/breast_cancer/` | `breast_cancer_wisconsin.csv` | 569 tumour samples, 30 features; `target` 0 = malignant, 1 = benign. |

## Trained models

| File | Experiment | Input → Output |
|---|---|---|
| `models/exp1_mnist_ann.keras` | Exp 1 | 784 pixels (scaled 0–1) → 10 digit probabilities |
| `models/exp2_spam_ann.keras` + `exp2_tfidf_vectorizer.pkl` | Exp 2 | TF-IDF vector (3,000) → spam probability |
| `models/exp3_house_price_ann.keras` + `exp3_scaler.pkl` | Exp 3 | 8 standardised features → price ($100k) |
| `models/exp4_iris_ann.keras` + `exp4_scaler.pkl` | Exp 4 | 4 standardised features → 3 species probabilities |
| `models/exp5_breast_cancer_best_ann.keras` + `exp5_scaler.pkl` | Exp 5 | 30 standardised features → probability of benign |

### Using a saved model

```python
!git clone https://github.com/ArjunFTW/CSA3007-Deep-Learning-Lab.git
%cd CSA3007-Deep-Learning-Lab
import numpy as np, pickle, keras

# Exp 1 – digit recognition
model = keras.models.load_model("models/exp1_mnist_ann.keras")
d = np.load("datasets/mnist/mnist.npz")
pred = model.predict(d["x_test"][:5].reshape(-1, 784) / 255.0).argmax(axis=1)
print(pred, d["y_test"][:5])

# Exp 4 – iris (scaler must be applied first)
iris_model = keras.models.load_model("models/exp4_iris_ann.keras")
scaler = pickle.load(open("models/exp4_scaler.pkl", "rb"))
print(iris_model.predict(scaler.transform([[5.1, 3.5, 1.4, 0.2]])))
```

### Loading the datasets

```python
import numpy as np, pandas as pd
mnist   = np.load("datasets/mnist/mnist.npz")
sms     = pd.read_csv("datasets/sms_spam/SMSSpamCollection.tsv", sep="\t", header=None, names=["label", "message"])
housing = pd.read_csv("datasets/california_housing/california_housing.csv")
iris    = pd.read_csv("datasets/iris/iris.csv")
cancer  = pd.read_csv("datasets/breast_cancer/breast_cancer_wisconsin.csv")
```

## How to run the notebooks

1. Open [Google Colab](https://colab.research.google.com) → **File → Open notebook → GitHub** → paste this repo's URL and pick a notebook (or upload the `.ipynb`).
2. **Runtime → Run all.** Each notebook downloads its own data, trains the model and saves it to `models/` and its metrics to `results/`.

Results vary slightly between runs because training starts from random weights.

## Lab record

[`lab_record/CSA3007_Deep_Learning_Lab_Record_24BAI10437.docx`](lab_record/CSA3007_Deep_Learning_Lab_Record_24BAI10437.docx): cover page, index, and for each experiment Aim, Software, Dataset, Theory, Algorithm, Program, Output (confusion matrix, graphs, metrics) and Result.

## Dataset sources

- MNIST – Y. LeCun, C. Cortes, C. Burges (via `keras.datasets.mnist`)
- SMS Spam Collection – T. A. Almeida & J. M. Gómez Hidalgo, UCI Machine Learning Repository
- California Housing – R. K. Pace & R. Barry, 1997 (via `sklearn.datasets`)
- Iris – R. A. Fisher, 1936 (via `sklearn.datasets`)
- Breast Cancer Wisconsin (Diagnostic) – W. H. Wolberg et al., UCI (via `sklearn.datasets`)
