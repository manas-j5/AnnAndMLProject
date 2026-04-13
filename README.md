# 🧠 ML Pipeline Studio

An **end-to-end interactive Machine Learning pipeline dashboard** built with Streamlit, featuring a beautiful dark UI with 10 sequential pipeline steps for both Classification and Regression problems.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange?logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-blue?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🚀 Features

### 10-Step Interactive Pipeline

| Step | Name | Description |
|------|------|-------------|
| 0 | **Problem Type** | Choose Classification or Regression |
| 1 | **Input Data** | Upload CSV or use built-in datasets · PCA 2D/3D · Scree plot |
| 2 | **EDA** | Distributions, QQ-plots, Correlation heatmap, Target analysis, Missing values |
| 3 | **Data Engineering** | Imputation (Mean/Median/Mode) · Impossible zeros · Outlier detection (IQR, Isolation Forest, DBSCAN, OPTICS) · Encoding |
| 4 | **Feature Selection** | Manual · Variance Threshold · Correlation · Mutual Information |
| 5 | **Data Split** | Train/test split with stratification + StandardScaler |
| 6 | **Model Selection** | Logistic Regression, SVM (kernel options), Random Forest, KNN |
| 7 | **Training & K-Fold** | Configurable K-fold cross-validation with fold-by-fold visualisation |
| 8 | **Performance Metrics** | Confusion matrix, classification report, overfitting/underfitting diagnostic, feature importance |
| 9 | **Hyperparameter Tuning** | GridSearch / RandomSearch with before-after comparison |

---

## 🖼️ Screenshots

> Dark glassmorphism UI with purple/cyan accent palette and fully interactive Plotly charts.

---

## 🛠️ Installation & Running Locally

### Prerequisites
- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/manas-j5/ml-pipeline-studio.git
cd ml-pipeline-studio

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 📦 Built-in Sample Datasets

- 🌸 **Iris** (Classification)
- 🔬 **Breast Cancer** (Classification)
- 🏠 **California Housing** (Regression)
- 💊 **Diabetes** (Regression)

---

## 🧰 Tech Stack

| Library | Purpose |
|---------|---------|
| `streamlit` | Web dashboard framework |
| `pandas` | Data manipulation |
| `numpy` | Numerical computing |
| `plotly` | Interactive visualisations |
| `scikit-learn` | ML algorithms, preprocessing, evaluation |
| `scipy` | Statistical tests (QQ-plot) |

---

## 📁 Project Structure

```
ml-pipeline-studio/
│
├── app.py              # Main Streamlit application (all pipeline steps)
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── .gitignore          # Git ignore rules
```

---

## 💡 How to Use

1. **Select Problem Type** — Classification or Regression
2. **Load Data** — Upload a CSV or pick a sample dataset
3. **Explore** — Run EDA to understand your data
4. **Clean** — Handle missing values, outliers, encoding
5. **Select Features** — Pick the best features for your model
6. **Split** — Create train/test sets
7. **Choose Model** — Pick and configure your algorithm
8. **Train** — Train with K-Fold cross-validation
9. **Evaluate** — Check performance metrics and overfitting
10. **Tune** — Optimise hyperparameters with Grid/Random Search

---

## 📄 License

MIT License — free to use, modify and distribute.

---

Made with ❤️ using Streamlit & Python
