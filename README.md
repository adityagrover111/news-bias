# News Bias Detector

An end-to-end machine learning system that automatically classifies news articles as **Left**, **Center**, or **Right** leaning — built with Python, scikit-learn, and Streamlit.

> Associated research paper: _Automated Detection of Political Bias in News Media: A Machine Learning Approach Using TF-IDF and Classical Classifiers_ (2025)

---

## Problem

Political bias in news media is pervasive but often invisible to readers. This project builds a system that takes any news article or headline as input and predicts its political orientation — helping users become more aware of the bias in what they read.

---

## Project Structure

```
news-bias-detector/

 data/               # Raw and cleaned datasets
 models/             # Saved trained models
 src/
    preprocess.py   # Data cleaning and preparation
    train.py        # Model training and comparison
    predict.py      # CLI prediction script
 app.py              # Streamlit web application
 README.md
 requirements.txt
```

---

## Dataset

- **Source:** [Qbias Dataset](https://github.com/irgroup/Qbias) — 21,747 real news articles from AllSides.com
- **Labels:** Left, Center, Right (annotated by expert reviewers)
- **Features:** Full article text, vectorized using TF-IDF

| Label  | Count  | Share |
| ------ | ------ | ----- |
| Left   | 10,273 | 47.2% |
| Right  | 7,222  | 33.2% |
| Center | 4,252  | 19.6% |

---

## Approach

1. **Preprocessing** — Load raw articles, drop nulls, retain text and label columns
2. **Feature Extraction** — TF-IDF vectorization (top 5,000 features)
3. **Model Training** — Train and compare 3 classifiers
4. **Evaluation** — Accuracy on 20% held-out test set
5. **Deployment** — Streamlit app for real-time prediction

---

## Results

| Model                   | Accuracy  |
| ----------------------- | --------- |
| Multinomial Naive Bayes | 48.3%     |
| Logistic Regression     | 49.5%     |
| Random Forest           | **50.5%** |
| Majority Class Baseline | 47.2%     |

All models outperform the majority-class baseline. Accuracy reflects the intrinsic difficulty of political bias classification — a well-documented challenge in NLP research — rather than a limitation of the pipeline itself.

**Key finding:** The model associates terms like _"climate"_ and _"equity"_ with left-leaning content, and terms like _"border"_ and _"security"_ with right-leaning content — consistent with real-world ideological language patterns.

---

## Run It Yourself

### 1. Clone the repo

```bash
git clone https://github.com/adityagrover111/news-bias-detector.git
cd news-bias-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Preprocess data

```bash
python src/preprocess.py
```

### 4. Train models

```bash
python src/train.py
```

### 5. Run the app

```bash
streamlit run app.py
```

---

## Demo

Paste any news headline or article into the Streamlit app and get an instant prediction:

```
Input:  "Government announces new border security measures"
Output: RIGHT
```

---

## Tech Stack

| Tool         | Purpose                            |
| ------------ | ---------------------------------- |
| Python       | Core language                      |
| pandas       | Data loading and cleaning          |
| scikit-learn | TF-IDF, model training, evaluation |
| joblib       | Model serialization                |
| Streamlit    | Web interface                      |

---

## Limitations

- Dataset is U.S.-centric; may not generalise to other countries
- Labels are source-level, not article-level
- TF-IDF does not capture word order or context
- Class imbalance skews predictions toward left-leaning content

---

## Future Work

- Fine-tune BERT or RoBERTa for higher accuracy (literature reports ~70%+)
- Incorporate article-level human annotations
- Add explainability layer showing which words drove the prediction
- Extend to non-English news sources

---

## Research Paper

A full academic write-up of this project is available in the repository:
`News_Bias_Detection_Research_Paper.pdf`

---

## Author

**Aditya** — [@adityagrover111](https://github.com/adityagrover111)
