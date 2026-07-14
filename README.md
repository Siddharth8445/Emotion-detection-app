# 😊 Emotion Detection App

A Streamlit web app that detects the emotion behind a piece of text using classic NLP techniques — TF-IDF vectorization paired with Logistic Regression and Naive Bayes classifiers.

## 🔍 Overview

Given any short piece of text, the app predicts one of six emotions:

😢 Sadness &nbsp;|&nbsp; 😠 Anger &nbsp;|&nbsp; ❤️ Love &nbsp;|&nbsp; 😲 Surprise &nbsp;|&nbsp; 😨 Fear &nbsp;|&nbsp; 😄 Joy

You can switch between two trained models from the sidebar and see live confidence scores for every emotion class.

## 🧠 How It Works

1. **Preprocessing** — input text is lowercased, stripped of punctuation, digits, non-ASCII characters, and stopwords.
2. **Vectorization** — cleaned text is transformed using a TF-IDF vectorizer (13,361 features) fitted on the training data.
3. **Prediction** — the vector is passed to the selected model (Logistic Regression or Naive Bayes) to produce a predicted emotion and class probabilities.

## 📸 Screenshots

**Home Page**
![Home Page](images/Emotion_detection_app.png)

**Prediction**
![Prediction](imagess/prediction.png)

## 📊 Model Performance

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 86.3%    |
| Naive Bayes         | 72.8%    |

Trained and evaluated on a dataset of ~16,000 labeled text samples ([`train.txt`](https://github.com/dair-ai/emotion_dataset) format: `text;emotion`).

## 📁 Project Structure

```
├── app.py                    # Streamlit application
├── lr_model.pkl               # Trained Logistic Regression model
├── nb_model.pkl                # Trained Naive Bayes model
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
├── requirements.txt            # Python dependencies
├── assets/
│   ├── homepage.png             # Screenshot: home page
│   └── prediction.png           # Screenshot: prediction result
└── README.md
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9+

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## 🛠️ Tech Stack

- **Python**
- **scikit-learn** — TF-IDF vectorization, Logistic Regression, Naive Bayes
- **Streamlit** — web app interface
- **Pandas / NLTK** — data cleaning and preprocessing (during model training)

## 👨‍💻 Developed by

**Siddharth Kumar**
