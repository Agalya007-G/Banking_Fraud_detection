# 💳 Credit Card Fraud Detection using Machine Learning

## 📌 Project Overview

Credit card fraud is a major challenge in the banking and financial sector. This project uses Machine Learning techniques to detect whether a credit card transaction is legitimate or fraudulent.

The project focuses on analyzing transaction data, handling highly imbalanced data using SMOTE, training multiple Machine Learning classification models, comparing their performance, selecting the best-performing model, and providing a Streamlit-based dashboard for fraud prediction.

---

## 🎯 Project Objectives

- Analyze credit card transaction data.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Visualize legitimate and fraudulent transactions.
- Handle class imbalance using SMOTE.
- Train multiple Machine Learning classification models.
- Compare model performance using evaluation metrics.
- Select the best-performing Machine Learning model.
- Save the trained model and data scaler for future predictions.
- Develop an interactive Streamlit dashboard for fraud detection.

---

## 🔄 Project Workflow

The project follows the following Data Science workflow:

1. Dataset Collection
2. Data Loading
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis (EDA)
5. Data Visualization
6. Handling Imbalanced Data using SMOTE
7. Train-Test Data Splitting
8. Feature Scaling
9. Machine Learning Model Training
10. Model Evaluation and Comparison
11. Best Model Selection
12. Model Saving
13. Fraud Prediction
14. Interactive Dashboard Creation

---

## 🤖 Machine Learning Models

The following Machine Learning models were used:

- Logistic Regression
- Random Forest
- XGBoost

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score

The model comparison results are available in:

`model_comparison.csv`

---

## 📊 Data Analysis and Visualization

The project includes visualizations for:

- Distribution of Legitimate and Fraudulent Transactions
- Transaction Amount Analysis
- Confusion Matrix
- ROC Curve Comparison

The generated visualizations are stored in the `images` folder.

---

## ⚖️ Handling Imbalanced Data

Credit card fraud datasets are highly imbalanced because fraudulent transactions are much fewer than legitimate transactions.

To address this issue, the project uses **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the training dataset before model training.

This helps the Machine Learning models learn better patterns from the minority fraud class.

---

## 🏆 Model Selection

After training and evaluating the Machine Learning models, their performance is compared using different evaluation metrics.

The project compares Logistic Regression, Random Forest, and XGBoost models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

Based on the evaluation results, the best-performing model is selected and saved for future fraud prediction.

The trained model and scaler are stored in the `models` folder.

---

## 📂 Dataset

This project uses the **Credit Card Fraud Detection** dataset from Kaggle.

The dataset contains credit card transactions made by European cardholders. The target variable is `Class`, which indicates whether a transaction is legitimate or fraudulent.

- `Class = 0` → Legitimate Transaction
- `Class = 1` → Fraudulent Transaction

The dataset is highly imbalanced, with fraudulent transactions representing a very small proportion of the total transactions.

### Dataset Source

**Credit Card Fraud Detection Dataset – Kaggle**

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset is not included in this GitHub repository because the CSV file is approximately 144 MB in size and exceeds the standard GitHub file size limit.

To run this project locally:

1. Download the dataset from the Kaggle link above.
2. Extract the downloaded file.
3. Place `creditcard.csv` inside the `data` folder.
4. Make sure the file path is:

```text
data/creditcard.csv
```

---

## 🖥️ Interactive Dashboard

A Streamlit dashboard is developed to provide an interactive interface for the fraud detection system.

The dashboard allows users to:

- View project information.
- View transaction statistics.
- View data analysis and visualizations.
- View Machine Learning model performance.
- Upload transaction data for prediction.
- Predict whether a transaction is legitimate or fraudulent.
- View the fraud probability.

The dashboard can be launched using:

```bash
streamlit run dashboard.py
```

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Joblib
- Streamlit
- Jupyter Notebook
- Visual Studio Code
- GitHub

---

## 📁 Project Structure

```text
Fraud_Detection_BankingSys/
│
├── data/
│   └── creditcard.csv
│
├── images/
│   ├── class_distribution.png
│   ├── transaction_amount.png
│   ├── confusion_matrix.png
│   └── roc_curve_comparison.png
│
├── models/
│   ├── fraud_detection_model.pkl
│   └── scaler.pkl
│
├── fraud_detection.py
├── dashboard.py
├── model_comparison.csv
├── README.md
└── requirements.txt
```

---

## 📦 Installation

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Navigate to the Project Directory

```bash
cd Fraud_Detection_BankingSys
```

### 3. Install the Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded `creditcard.csv` file inside:

```text
data/creditcard.csv
```

---

## ▶️ Running the Project

### Run the Machine Learning Pipeline

```bash
python fraud_detection.py
```

The `fraud_detection.py` script performs:

- Data loading
- Data preprocessing
- Exploratory Data Analysis
- Data visualization
- Feature scaling
- SMOTE-based class balancing
- Machine Learning model training
- Model evaluation
- Model comparison
- Best model selection
- Model saving
- Sample fraud prediction

### Run the Streamlit Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your web browser.

---

## 📈 Project Output

The project generates:

- Data analysis results
- Legitimate vs fraudulent transaction distribution
- Transaction amount analysis
- Confusion matrix
- ROC curve comparison
- Machine Learning model comparison
- Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics
- Saved trained Machine Learning model
- Saved feature scaler
- Fraud prediction results
- Interactive Streamlit dashboard

---

## 🚀 Future Enhancements

- Deploy the Streamlit dashboard online.
- Add real-time transaction monitoring.
- Integrate the system with banking APIs.
- Add user authentication.
- Improve fraud detection using advanced Machine Learning and Deep Learning techniques.
- Add real-time alerts for suspicious transactions.
- Implement real-time fraud detection for live transactions.
- Explore advanced anomaly detection techniques.

---

## 👩‍💻 Developed By

**Agalya G**

---

## 📜 License

This project is developed for educational and project purposes.