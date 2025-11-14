# Fake News Detection using DVC, MLflow, Logistic Regression & Random Forest

This project implements a reproducible Machine Learning workflow for detecting Fake News using:

- **DVC** for dataset versioning and pipelines  
- **MLflow** for experiment tracking & model registry  
- **Scikit-learn** for model development  
- **Logistic Regression & Random Forest** as primary models  
- **Flask** for model inference API & simple frontend  

The goal is to build a fully reproducible pipeline where:

1. Raw data is tracked with DVC  
2. Cleaned data is generated using a preprocessing script  
3. Two ML models are trained (LR & RF)  
4. Best model is selected & logged to MLflow  
5. Best model is registered in MLflow Model Registry  
6. Flask loads the model from registry & makes predictions  

---

## 🚀 Project Structure

```
project/
│
├── data/
│   ├── raw/               <- raw dataset (DVC-tracked)
│   ├── processed/         <- cleaned dataset (generated)
│   └── models/            <- local saved model.pkl
│
├── src/
│   ├── preprocess_data.py  <- cleaning script
│   └── train.py            <- trains LR + RF & registers best model
│
├── app/
│   ├── app.py              <- Flask inference app
│   └── templates/
│       └── index.html      <- simple model UI
│
├── dvc.yaml                <- DVC pipeline
├── requirements.txt
└── README.md
```

---

## 🔧 1. Setup Instructions

### Clone the repo
```bash
git clone <your-repo-url>
cd fake-news-detection
```

### Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📦 2. DVC Setup

### Initialize DVC
```bash
dvc init
```

### Track raw data
```bash
dvc add data/raw/data.csv
git add data/raw/data.csv.dvc .gitignore
git commit -m "Track raw dataset"
```

### Run preprocessing
```bash
python src/preprocess_data.py
```

### Track processed dataset
```bash
dvc add data/processed/clean_news.csv
git add data/processed/clean_news.csv.dvc
git commit -m "Track processed dataset"
```

(Optional) push data to remote:
```bash
dvc remote add -d gdrive gdrive://<folder-id>
dvc push
```

---

## 🤖 3. Training Models with MLflow

The training script trains **two models**:

### ✔ 1. Logistic Regression
### ✔ 2. Random Forest

Both models are evaluated on the same test split.

MLflow tracks:
- parameters
- metrics (accuracy, F1-score)
- confusion matrices
- model artifacts

### Run training:
```bash
python src/train.py
```

### What happens during training?
- LR and RF are trained
- Metrics are logged to MLflow
- Best model is selected by **F1-score (then accuracy)**
- Best model saved locally → `data/models/model.pkl`
- Best model registered in MLflow Model Registry under: `FakeNewsDetector`
- The selected model version is moved to **Production** stage

---

## 🧪 4. Running MLflow Tracking Server

To view experiments and registered models:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --artifacts-destination ./mlartifacts \
              --host 127.0.0.1 --port 5000
```

UI is available at:
```
http://127.0.0.1:5000
```

---

## 🌐 5. Running the Flask App

Set environment variables (optional):
```bash
set MLFLOW_TRACKING_URI=http://127.0.0.1:5000
set MODEL_NAME=FakeNewsDetector
```

Run Flask:
```bash
python app/app.py
```

Access UI:
```
http://127.0.0.1:8000
```

Enter any headline/article text to classify as **Fake** or **Real**.

---

## 📰 6. Example Fake & Real News (Exactly Matching Training Format)

Your model was trained on:
- ✔ **title**
- ✔ **full article text (merged title + content)**

So below are sample inputs formatted exactly like training data.

---

### ❌ Fake News Examples

#### **Fake Example 1**

**Title:**  
`Scientists claim secret NASA mission discovered a second moon orbiting Earth`

**Full Article Text:**  
`A viral social media post alleges that NASA has confirmed the discovery of a second hidden moon that has been orbiting Earth for centuries. According to the post, the "shadow moon" was kept secret from the public to avoid panic. The article includes unverified images and quotes from anonymous researchers. NASA has made no official statement and experts say such an object would have already been detected decades ago.`

---

#### **Fake Example 2**

**Title:**  
`Government approves mandatory microchip implants for all citizens starting next year`

**Full Article Text:**  
`A widely shared article claims the federal government has passed a hidden law requiring all citizens to receive microchip implants by next year. The article references unnamed officials and contains fabricated legal documents. Government representatives have publicly denied the claim, calling it a baseless conspiracy theory with no factual support.`

---

### ✅ Real News Examples

#### **Real Example 1**

**Title:**  
`WHO launches new initiative to expand global access to essential vaccines`

**Full Article Text:**  
`The World Health Organization has announced a major global initiative aimed at increasing access to essential vaccines in developing countries. The program includes financial support, improved distribution systems, and partnerships with regional health ministries. Officials say the initiative could save millions of lives and significantly strengthen disease prevention efforts worldwide.`

---

#### **Real Example 2**

**Title:**  
`Pakistan's central bank updates monetary policy for the upcoming quarter`

**Full Article Text:**  
`The State Bank of Pakistan released its updated monetary policy on Thursday, adjusting key interest rates in response to inflation trends and global economic shifts. The bank stated that the new measures are intended to stabilize financial markets and support long-term growth. Economists welcomed the announcement, noting the central bank's balanced approach.`

---

## 📄 7. Reproducing the Entire Pipeline

### 1. Clone repo + install dependencies
```bash
git clone <url>
cd project
pip install -r requirements.txt
```

### 2. Run DVC pipeline
```bash
dvc repro
```

### 3. Start MLflow server
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
              --artifacts-destination ./mlartifacts \
              --host 127.0.0.1 --port 5000
```

### 4. Train models
```bash
python src/train.py
```

### 5. Run Flask app
```bash
python app/app.py
```

---

## 🎉 8. Final Notes

- The project fulfills the requirement of training **two ML models (LR, RF)**
- Best model is selected using MLflow metrics
- Best model is registered and loaded from MLflow Model Registry
- Flask frontend serves predictions through a clean interface
- Entire pipeline is fully reproducible with DVC

This completes the assignment with proper MLOps structure and deliverables.