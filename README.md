# 🤖 AI-Powered Resume–Job Description Matching System using Transformer Models

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-Deployment-green.svg)
![NLP](https://img.shields.io/badge/Domain-NLP-orange.svg)

## 📌 Project Overview

This project presents an **AI-powered Resume Screening and Job Description Matching System** developed as part of the **Hero Vired AI/ML Specialization Capstone Project**.

The objective is to automate the initial resume screening process by comparing resumes against a job description and classifying candidates into one of three categories:

- ✅ Good Fit
- 🟡 Potential Fit
- ❌ No Fit

The solution combines **semantic similarity**, **Transformer-based deep learning**, **threshold tuning**, and a **FastAPI deployment** to build an end-to-end recruitment assistance system.

---

# 🎯 Business Problem

Recruiters often receive hundreds or even thousands of resumes for a single job opening. Manual screening is:

- Time-consuming
- Inconsistent across recruiters
- Difficult to scale
- Prone to human error

This project aims to assist recruiters by automatically predicting candidate-job fit while reducing manual effort and improving consistency.

---

# 🎯 Project Objectives

- Automate resume screening using NLP.
- Compare resumes with job descriptions using semantic understanding.
- Classify candidates into:
  - Good Fit
  - Potential Fit
  - No Fit
- Compare baseline and advanced Transformer models.
- Improve classification performance using threshold tuning.
- Deploy the trained model through FastAPI.

---

# 📂 Dataset

**Dataset Name**

Resume-JD Match Dataset

**Source**

https://huggingface.co/datasets/facehuggerapoorv/resume-jd-match

### Dataset Features

- Resume Text
- Job Description Text
- Fit Label

Target Classes

- Good Fit
- Potential Fit
- No Fit

---

# 📊 Exploratory Data Analysis

The dataset was analyzed for:

- Missing values
- Duplicate records
- Label distribution
- Resume length
- Job description length
- Data quality

### Key Observations

- Missing values were checked before model development.
- Duplicate records were identified and handled.
- The dataset is moderately imbalanced with **No Fit** being the dominant class.
- Resume and Job Description texts were preserved with minimal preprocessing to retain semantic information.

---

# 🧹 Data Preprocessing

The following preprocessing steps were performed:

- Removed unnecessary white spaces
- Cleaned special characters where required
- Combined Resume and Job Description into model input
- Train–Validation–Test split
- Tokenization using Hugging Face Tokenizer
- Maximum sequence length: **512**
- Padding and truncation applied

---

# 🤖 Models Developed

## 1️⃣ Baseline Model

### Sentence Transformer (Sentence-BERT)

Model Used:

```
all-MiniLM-L6-v2
```

Methodology:

- Generated sentence embeddings
- Calculated cosine similarity
- Classified resumes based on similarity score

### Baseline Performance

| Metric | Score |
|---------|------:|
| Accuracy | **50.00%** |
| Macro F1 | **0.26** |
| Weighted F1 | **0.35** |

Although the baseline achieved higher overall accuracy, it showed bias towards the majority class and struggled to distinguish borderline candidates.

---

## 2️⃣ Advanced Model

### Fine-Tuned BERT Classifier

Model:

```
bert-base-uncased
```

Architecture

```
Resume

        +

Job Description

        │

        ▼

Tokenizer

        │

        ▼

BERT Encoder

        │

        ▼

Classification Head

        │

        ▼

Softmax

        │

        ▼

Prediction
```

### Training Configuration

| Parameter | Value |
|------------|-------|
| Model | bert-base-uncased |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 3 |
| Max Sequence Length | 512 |
| Weight Decay | 0.01 |

---

### Advanced Model Performance

| Metric | Score |
|---------|------:|
| Accuracy | **48.61%** |
| Macro F1 | **0.29** |
| Weighted F1 | **0.37** |

The advanced Transformer model demonstrated improved contextual understanding over the baseline but was still affected by class imbalance.

---

# 🎯 Threshold Tuning

Instead of retraining the model with different hyperparameters, probability threshold tuning was performed on the model outputs.

This approach helped improve minority class prediction without retraining the model.

### Final Threshold-Tuned Performance

| Metric | Score |
|---------|------:|
| Accuracy | **40.36%** |
| Macro F1 | **0.32** |
| Weighted F1 | **0.37** |

Although overall accuracy decreased, **Macro F1 improved**, indicating better performance across all three classes and a more balanced classifier.

---

# 📈 Model Comparison

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|---------:|---------:|------------:|
| Sentence-BERT Baseline | **50.00%** | 0.26 | 0.35 |
| Fine-Tuned BERT | 48.61% | 0.29 | 0.37 |
| Threshold Tuned BERT | 40.36% | **0.32** | 0.37 |

---

# 🔍 Error Analysis

Model predictions were analyzed to understand common failure cases.

Major observations:

- Class imbalance affected minority class prediction.
- Several borderline resumes were confused between **Potential Fit** and **No Fit**.
- Similar experience described using different vocabulary reduced semantic matching.
- Manual inspection of the dataset revealed some resume–JD pairs that appeared to have inconsistent labels (for example, Potential Fit cases labelled as No Fit). Such label noise can introduce incorrect supervision during training and reduce the model's ability to learn accurate decision boundaries.

---

# 🚀 Deployment

The final model was deployed using **FastAPI**.

### API Input

- Resume Text
- Job Description Text

### API Output

- Predicted Class
- Confidence Score
- Class Probabilities

Example Output

```json
{
  "prediction": "Potential Fit",
  "confidence": 45.48,
  "probabilities": {
    "No Fit": 53.95,
    "Potential Fit": 45.48,
    "Good Fit": 0.57
  }
}
```

Interactive API documentation is available using Swagger UI after starting the FastAPI server.

---

# 📁 Repository Structure

```
Resume-JD-Matching/

│
├── Dataset Loading & Understanding and EDA.ipynb
├── Preprocessing and Model Training_test with sentence embedding.ipynb
├── Advanced Transformer model.ipynb
├── Threshold_tuning_experiment.ipynb
│
├── bert_resume_classifier/
│
├── dataset/
│
├── app.py
├── test.py
├── requirements.txt
│
├── Capstone Project Presentation.pdf
├── Problem Statement.pdf
│
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
```

Navigate to the project

```bash
cd <repository-name>
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the FastAPI Application

Start the API

```bash
uvicorn app:app --reload
```

Open your browser

```
http://127.0.0.1:8000/docs
```

Swagger UI will open where you can test predictions interactively.

---

# 🧪 Testing the Model

Run

```bash
python test.py
```

This script loads the saved model and performs inference on sample Resume–JD inputs.

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Scikit-learn
- FastAPI
- Uvicorn
- Matplotlib
- Google Colab
- VS Code

---

# ⚠️ Limitations

- Performance is dependent on the quality of the training dataset.
- Class imbalance affected prediction of minority classes.
- Some manually inspected records appeared to contain inconsistent labels.
- The model may struggle when resumes and job descriptions describe similar experience using very different terminology.
- This system is intended to assist recruiters and **should not be used as the sole basis for hiring decisions**.

---

# 🔮 Future Enhancements

- Improve dataset quality and balance.
- Perform systematic hyperparameter optimization.
- Incorporate skill extraction and skill-gap analysis.
- Support PDF and DOCX resume uploads.
- Rank multiple resumes for a single job description.
- Develop a Streamlit-based recruiter dashboard.
- Deploy the application on a cloud platform.

---

# 👩‍💻 Author

**Neema Hamza**

AI/ML Specialization Capstone Project

Hero Vired – AI/ML Specialization

---

## ⭐ Acknowledgements

- Hero Vired
- Hugging Face
- PyTorch
- FastAPI
- Sentence Transformers
