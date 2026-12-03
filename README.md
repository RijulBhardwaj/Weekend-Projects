<div align="center">

<img src="assets/logo.svg" alt="Weekend Projects logo" width="120" />

# Weekend Projects

**Small, self-contained ML and web experiments, built end to end over weekends.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/github/license/RijulBhardwaj/Weekend-Projects)

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Weekend Projects spam detection pipeline: UCI SMS data, TF-IDF, Naive Bayes and Logistic Regression, Streamlit UI. Logistic Regression accuracy 0.974." width="900">

</div>

## Features

Project gallery (status as verified on 2026-12-03):

| | Project | What it does | Key real result | Status |
|---|---|---|---|---|
| 📩 | [Spam_Detection](Spam_Detection/) | SMS spam classifier, TF-IDF + Naive Bayes / Logistic Regression, Streamlit UI | 97.3% / 97.4% accuracy, spam precision 1.00, recall about 0.80 (1,115 test messages) | Working, UI verified |
| 🎨 | [RNN image filters](Action%20filters%20for%20images%20using%20RNNs%20via%20Tensorflow%20%26%20Keras/) | 7 OpenCV filter presets plus a BiLSTM row-sequence model, Streamlit app | None measured; no trained weights | Code complete, not run (needs TensorFlow 2.13) |
| 🎬 | [Movie recommendation (KNN)](Movie%20Recommendation%20using%20KNN%20via%20Scikit%20Learn%2C%20Seaborn/) | KNN recommender | n/a | Placeholder, empty `main.py` |
| 🎯 | [cat-platform](cat-platform/) | Static JS exam-practice prototype | n/a | Partial, does not run |

## Architecture

Spam detection, the verified project:

```mermaid
flowchart LR
  A[UCI SMS data] --> B[TF-IDF]
  B --> C[Naive Bayes]
  B --> D[Logistic Regression]
  C --> E[Streamlit predict UI]
  D --> E
```

The RNN filter app applies one of seven OpenCV presets, or an (untrained) Bidirectional-LSTM that reads the image row by row.

## Tech stack

Python, scikit-learn, pandas, TensorFlow/Keras, OpenCV, Streamlit, seaborn, vanilla JavaScript.

## Quickstart

```bash
# Spam detection (verified)
cd Spam_Detection
pip install -r requirements.txt
python evaluate.py              # prints the metrics below
streamlit run spam_detector.py  # opens the UI

# RNN image filters (Python 3.9-3.11)
cd "Action filters for images using RNNs via Tensorflow & Keras"
pip install -r requirements.txt
streamlit run image_filter_app.py
```

## Results

Spam detection, measured with `python evaluate.py` (80/20 stratified split, `random_state=42`, scikit-learn 1.9.1):

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.973 | 1.000 | 0.799 | 0.888 |
| Logistic Regression | 0.974 | 1.000 | 0.805 | 0.892 |

No ham was flagged as spam in this split, but about 20% of spam is missed. The RNN filters have no benchmarks.

## Roadmap

- Implement the movie recommender and add a Streamlit demo
- Benchmark the RNN filter model on a real image set
- Finish or remove `cat-platform`

## Notes

- `.claude/` holds personal agent configuration, unrelated to the projects.
- Licensed MIT (see `LICENSE`).
