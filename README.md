# Statistical and Machine Learning Approaches to Anomaly Detection and Classification in a Medical Dataset

## Project Overview

This project explores statistical and machine learning techniques for analysing medical data, identifying unusual patient measurements and predicting existing heart attack outcome labels.

The work is divided into two main tasks:

1. **Anomaly Detection:** Identifying potentially unusual patient records using the Interquartile Range (IQR) method and Isolation Forest.
2. **Supervised Classification:** Predicting positive or negative outcome labels using Logistic Regression and Random Forest.

The project also includes data inspection, exploratory data analysis, feature distribution analysis and model evaluation.

> **Note:** This project is intended for educational and analytical purposes. The detected anomalies and classification predictions are not medical diagnoses or clinically validated results.

## Objectives

- Explore and understand the structure of the medical dataset.
- Perform data quality checks and exploratory data analysis.
- Identify potential statistical outliers using IQR.
- Apply Isolation Forest for unsupervised anomaly detection.
- Compare statistical and machine learning-based anomaly detection results.
- Develop binary classification models using Logistic Regression and Random Forest.
- Evaluate model performance using standard classification metrics.
- Understand the limitations of machine learning when applied to medical datasets.

## Dataset Description

The project uses the **Heart Attack Dataset**, collected at Zheen Hospital in Erbil, Iraq, between January 2019 and May 2019.

**Dataset Reference:** 

Rashid, Tarik A.; Hassan, Bryar (2022), *Heart Attack Dataset*, Mendeley Data, Version 1.

**Source:** https://doi.org/10.17632/wmhctcrt5v.1

### Dataset Information

| Property | Description |
|---|---|
| Total records | 1,319 |
| Total features | 9 |
| Target column | Result |
| Classification type | Binary classification |
| Target classes | Positive and Negative |

### Features

| Feature | Description |
|---|---|
| Age | Patient age |
| Gender | Gender (Male = 1, Female = 0) |
| Heart rate | Recorded heart rate |
| Systolic blood pressure | Systolic blood pressure |
| Diastolic blood pressure | Diastolic blood pressure |
| Blood sugar | Recorded blood sugar value |
| CK-MB | Cardiac biomarker |
| Troponin | Cardiac biomarker |
| Result | Existing positive/negative outcome label |

The `Result` column is used as the target for supervised classification. It is not used as a ground-truth anomaly label.

## Technologies Used

- **Python** – Programming language
- **Jupyter Notebook** – Development environment
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine learning algorithms and evaluation

## Project Structure

```text
medical-anomaly-detection/
│
├── medicaldataset.csv
├── README.md
├── requirements.txt
│
├── notebooks/
│   └── medical_anomaly_detection.ipynb
│
└── results/
    └── plots/
```

## Methodology

### 1. Data Inspection and Preprocessing

The dataset was loaded using Pandas and examined to understand its structure and quality.

The following checks were performed:

- Dataset dimensions and column information.
- Data types of individual features.
- Missing value analysis.
- Duplicate record detection.
- Descriptive statistical analysis.

No missing values or duplicate rows were identified.

Unusually high values in certain features, including Heart rate, Blood sugar, CK-MB and Troponin, were identified for further investigation.

### 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand feature distributions, variability and potential outliers.

Boxplots were generated for numerical features to examine medians, interquartile ranges and observations outside the whisker boundaries.

Logarithmic scales were used for CK-MB and Troponin to make their highly skewed distributions easier to visualize.

### 3. IQR-Based Outlier Detection

The Interquartile Range method was used as a statistical baseline for identifying potential outliers.

The boundaries were calculated using:

- IQR = Q3 - Q1
- Lower Boundary = Q1 - 1.5 × IQR
- Upper Boundary = Q3 + 1.5 × IQR

Observations outside these boundaries were flagged as potential outliers.

A record-level anomaly flag was also created. A record was marked as an IQR anomaly if at least one selected numerical feature exceeded its corresponding boundaries.

**Results:**

The combined IQR rule flagged 530 records out of 1,319.

### 4. Isolation Forest

Isolation Forest was implemented as an unsupervised machine learning approach to identify unusual patterns across multiple features.

Unlike IQR, which examines features independently, Isolation Forest considers combinations of features when identifying unusual observations.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Algorithm | Isolation Forest |
| Number of estimators | 200 |
| Contamination | 0.05 |
| Random state | 42 |

The model uses the following prediction labels:

- `1` – Normal observation
- `-1` – Anomalous observation

An 80:20 train-test split was used for a separate holdout experiment.

**Holdout Test Results:**

| Category | Count |
|---|---:|
| Total testing records | 264 |
| Normal records | 253 |
| Anomalous records | 11 |
| Anomaly percentage | 4.17% |

The anomaly percentage represents the proportion of test records flagged by the model, not model accuracy.

### 5. IQR and Isolation Forest Comparison

Both anomaly detection methods were compared using the same 1,319 records.

| IQR Flag | Isolation Forest Anomaly (-1) | Isolation Forest Normal (1) |
|---|---:|---:|
| 0 | 0 | 789 |
| 1 | 66 | 464 |

**Observations:**

- 789 records were considered normal by both methods.
- 66 records were identified as anomalies by both methods.
- 464 records were flagged only by IQR.
- No records were flagged exclusively by Isolation Forest.

The difference highlights how statistical outlier detection and multivariate machine learning approaches can identify unusual observations differently.

Neither method was treated as ground truth because verified anomaly labels were unavailable.

### 6. Supervised Classification

Two supervised classification algorithms were implemented to predict the existing `Result` label.

The models were evaluated using an 80:20 train-test split, with 264 records in the testing set.

#### Logistic Regression

Logistic Regression was selected as a baseline binary classification model because of its simplicity and interpretability.

**Results:**

| Metric | Score |
|---|---:|
| Accuracy | 0.7992 |
| Precision | 0.8263 |
| Recall | 0.8519 |
| F1-score | 0.8389 |
| ROC-AUC | 0.8882 |

**Confusion Matrix:**

```text
[[ 73  29]
 [ 24 138]]
```

#### Random Forest

Random Forest was selected to explore more complex relationships between features through an ensemble of decision trees.

**Results:**

| Metric | Score |
|---|---:|
| Accuracy | 0.9848 |
| Precision | 0.9877 |
| Recall | 0.9877 |
| F1-score | 0.9877 |
| ROC-AUC | 0.9969 |

**Confusion Matrix:**

```text
[[100   2]
 [  2 160]]
```

#### Classification Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 79.92% | 82.63% | 85.19% | 83.89% | 88.82% |
| Random Forest | 98.48% | 98.77% | 98.77% | 98.77% | 99.69% |

Random Forest achieved better performance across all reported metrics on the available test split.

However, the high classification scores require further validation. In particular, feature relationships with the existing outcome labels and generalization to independent datasets should be investigated.

## Overall Observations

- The dataset contained no missing values or duplicate records.
- CK-MB and Troponin showed comparatively high numbers of IQR-flagged observations.
- The combined IQR method flagged 530 records.
- Isolation Forest identified 11 potential anomalies in the holdout test dataset.
- The full-dataset comparison showed agreement between both methods on 66 anomalous records.
- Random Forest outperformed Logistic Regression on the available classification test split.

## Limitations

- The dataset does not contain verified anomaly labels, so the true performance of unsupervised anomaly detection cannot be measured using conventional classification metrics.
- IQR-identified outliers are not necessarily incorrect or medically abnormal observations.
- The dataset contains records from a single hospital and may not represent other patient populations.
- The high Random Forest classification performance requires further validation using cross-validation and independent datasets.
- The dataset does not contain timestamps or repeated patient measurements, so longitudinal analysis is outside the current scope.
- Model predictions should not be used for medical decision-making.

## Future Improvements

- Perform cross-validation to obtain more reliable classification performance estimates.
- Investigate feature importance and possible dependence on individual biomarkers.
- Evaluate additional anomaly detection algorithms such as Local Outlier Factor and One-Class SVM.
- Experiment with different contamination settings for Isolation Forest.
- Test the models using independent medical datasets.
- Consult domain experts to investigate flagged observations and their clinical relevance.

## Conclusion

This project demonstrates the use of statistical analysis and machine learning for exploring medical data through both anomaly detection and supervised classification.

IQR and Isolation Forest provided two different approaches to identifying potentially unusual patient measurements, while Logistic Regression and Random Forest were used to predict the existing outcome labels.

The results highlight the usefulness of combining statistical methods with machine learning techniques while also emphasizing the importance of careful evaluation, data quality and domain-specific validation.

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/navnt-KG/medical-anomaly-detection.git
cd medical-anomaly-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/medical_anomaly_detection.ipynb
```

Run the notebook cells sequentially to reproduce the analysis.

---

**Author:** Navaneeth K G

**Project:** Medical Dataset Analysis and Anomaly Detection Using Machine Learning
