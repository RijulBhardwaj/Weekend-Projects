<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon coffee mug with steam, holding a wrench and a screwdriver, wearing a SAT SUN label."></td>
<td>
<h1>Weekend Projects</h1>
<b>Small, self-contained ML and web experiments.</b><br>
<b>Built end to end, over weekends.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<a href="#results"><img src="https://img.shields.io/badge/SPAM_ACCURACY-97.4%25-F59E0B?style=for-the-badge&labelColor=0D1117" alt="SPAM ACCURACY: 97.4%"></a>
<img src="https://img.shields.io/badge/PYTHON-3.9%2B-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.9+">
<a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-16A34A?style=for-the-badge&labelColor=0D1117" alt="LICENSE: MIT"></a>
<img src="https://img.shields.io/badge/STACK-SCIKIT--LEARN_%2B_STREAMLIT-FF4B4B?style=for-the-badge&labelColor=0D1117" alt="STACK: SCIKIT-LEARN + STREAMLIT">
</p>
<p align="center">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white" alt="OpenCV">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=flat&logo=javascript&logoColor=black" alt="JavaScript">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=python+evaluate.py;streamlit+run+spam_detector.py" alt="Animated terminal line typing: python evaluate.py ; streamlit run spam_detector.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: a coffee mug worries unfinished weekend ideas die, builds a TF-IDF spam classifier, and Logistic Regression reaches 97.4% accuracy with no ham flagged as spam.">

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Weekend Projects spam detection pipeline: UCI SMS data, TF-IDF, Naive Bayes and Logistic Regression, Streamlit UI. Logistic Regression accuracy 0.974." width="900">

</div>

## Live app / Run locally

The Scam Shield, Movie Night and Photo Studio projects are served from one Streamlit hub (`streamlit_app.py`).

```bash
pip install -r requirements.txt && streamlit run streamlit_app.py
```

To deploy: push to GitHub, then on [share.streamlit.io](https://share.streamlit.io) create an app with main file `streamlit_app.py` (Python 3.13).

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README polish and small fixes (PR #2).
- **2026-11-15**: CAT exam-practice platform: work in progress (PR #1).
- **2025-12-02**: Repository created; spam detector and RNN image filters uploaded.


## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README polish and small fixes (PR #2).
- **2026-11-15**: CAT exam-practice platform: work in progress (PR #1).
- **2025-12-02**: Repository created; spam detector and RNN image filters uploaded.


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
