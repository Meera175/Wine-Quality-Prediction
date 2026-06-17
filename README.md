# 🍷 Wine Quality Prediction

## Internship Details
| Field | Details |
|-------|---------|
| **Name** | Meera Rani Jyotishi |
| **Intern ID** | CITS2078 |
| **Company** | Codtech IT Solutions Private Limited |
| **Domain** | Artificial Intelligence |
| **Mentor** | Neela Santhosh Kumar |
| **Duration** | 4 Weeks |
| **Task** | Wine Quality Prediction |

---

## 📌 Project Overview

This project builds a **Machine Learning model** to predict the quality of wine based on its physicochemical properties (like acidity, sugar, alcohol, etc.). The dataset contains various chemical measurements of red wine samples, and the goal is to classify wine quality as **Good** or **Bad**.

---

## 📂 Project Structure

```
wine-quality-prediction/
│
├── wine_quality_prediction.py   # Main Python script
├── winequality-red.csv          # Dataset (Red Wine)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 📊 Dataset Description

- **Source:** UCI Machine Learning Repository – Wine Quality Dataset
- **File:** `winequality-red.csv`
- **Rows:** 1,599 samples
- **Target:** `quality` score (0–10), converted to binary: Good (≥7) / Bad (<7)

### Features:
| Feature | Description |
|---------|-------------|
| fixed acidity | Tartaric acid concentration |
| volatile acidity | Acetic acid – too much leads to vinegar taste |
| citric acid | Adds freshness and flavor |
| residual sugar | Sugar remaining after fermentation |
| chlorides | Salt content |
| free sulfur dioxide | Prevents microbial growth |
| total sulfur dioxide | Total SO2 (free + bound) |
| density | Density of wine |
| pH | Acidity level |
| sulphates | Antimicrobial additive |
| alcohol | Alcohol percentage |
| **quality** | **Target variable (0–10 score)** |

---

## 🛠️ Technologies Used

- **Language:** Python 3.14.5
- **Libraries:**
  - `pandas` – Data loading and manipulation
  - `numpy` – Numerical operations
  - `matplotlib` & `seaborn` – Data visualization
  - `scikit-learn` – ML models and evaluation

---

## ⚙️ How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/[YOUR_GITHUB_USERNAME]/wine-quality-prediction.git
cd wine-quality-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Script
```bash
python wine_quality_prediction.py
```

---

## 🤖 ML Models Used

| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline linear classifier |
| Random Forest Classifier | Ensemble tree-based model ✅ Best |
| Support Vector Machine | Margin-based classifier |

---

## 📈 Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~74% |
| Random Forest | ~88% |
| SVM | ~76% |

> ✅ **Random Forest Classifier** achieved the best accuracy of approximately **88%**.
