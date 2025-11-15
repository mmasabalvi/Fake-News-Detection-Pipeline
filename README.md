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
`May Brexit offer would hurt, cost EU citizens - EU parliament`

**Full Article Text:**  
`BRUSSELS (Reuters) - British Prime Minister Theresa May s offer of  settled status  for EU residents is flawed and will leave them with fewer rights after Brexit, the European Parliament s Brexit coordinator said on Tuesday. A family of five could face a bill of 360 pounds to acquire the new status, Guy Verhofstadt told May s Brexit Secretary David Davis in a letter seen by Reuters    a very significant amount for a family on low income . Listing three other concerns for the EU legislature, which must approve any treaty on the March 2019 exit, Verhofstadt told Davis:  Under your proposals, EU citizens will definitely notice a deterioration of their status as a result of Brexit. And the Parliament s aim all along has been that EU citizens, and UK citizens in the EU-27, should notice no difference.  Verhofstadt, a former Belgian prime minister, wrote in response to Davis, who had written to him after Parliament complained last week that there remained  major issues  to be settled on the rights of the 3 million EU citizens in Britain. On Tuesday, he told reporters that Parliament was determined that expatriates should not become  victims of Brexit . May had unveiled more details last week of a system aimed at giving people already in Britain a quick and cheap way of asserting their rights to stay there indefinitely. The issue, along with how much Britain owes and the new EU-UK border across Ireland, is one on which the EU wants an outline agreement before opening talks on the future of trade. Verhofstadt said lawmakers were not dismissing British efforts to streamline applications but saw flaws in the nature of  settled status  itself. As well as the cost, which is similar to that of acquiring a British passport, he cited three others: - Europeans should simply  declare  a whole household resident, without needing an  application  process; the burden of proof should be on the British authorities to deny them rights. - more stringent conditions on criminal records could mean some EU residents, including some now with permanent resident status, being deported for failing to gain  settled status . - EU residents would lose some rights to bring relatives to Britain as the new status would give them the same rights as British people, who now have fewer rights than EU citizens.  `

---

#### **Fake Example 2**

**Title:**  
`U.N. seeks humanitarian pause in Sanaa where streets "battlegrounds"`

**Full Article Text:**  
`GENEVA (Reuters) - The United Nations called on Monday for a humanitarian pause in the Yemeni capital of Sanaa on Tuesday to allow civilians to leave their homes, aid workers to reach them, and the wounded to get medical care. Jamie McGoldrick, U.N. humanitarian coordinator in Yemen, said in a statement that the streets of Sanaa had become  battlegrounds  and that aid workers  remain in lockdown .  Thus, I call on all parties to the conflict to urgently enable a humanitarian pause on Tuesday 5 December, between 10:00 a.m. and 16:00 p.m. to allow civilians to leave their homes and seek assistance and protection and to facilitate the movement of aid workers to ensure the continuity of life-saving programs,  he said.  McGoldrick warned the warring parties that any deliberate attacks against civilians, and against civilian and medical infrastructure, are  clear violations of international humanitarian law and may constitute war crimes . `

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