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
<p align="center">
<a href="https://github.com/RijulBhardwaj/Weekend-Projects/actions/workflows/ci.yml"><img src="https://github.com/RijulBhardwaj/Weekend-Projects/actions/workflows/ci.yml/badge.svg?branch=ccr-89469e25-qxfhkm" alt="CI"></a>
<a href="https://share.streamlit.io/deploy?repository=RijulBhardwaj/Weekend-Projects&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Deploy to Streamlit"></a>
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=python+evaluate.py;streamlit+run+spam_detector.py" alt="Animated terminal line typing: python evaluate.py ; streamlit run spam_detector.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: a coffee mug worries unfinished weekend ideas die, builds a TF-IDF spam classifier, and Logistic Regression reaches 97.4% accuracy with no ham flagged as spam.">

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Weekend Projects spam detection pipeline: UCI SMS data, TF-IDF, Naive Bayes and Logistic Regression, Streamlit UI. Logistic Regression accuracy 0.974." width="900">

</div>

## Screenshots

**Live app:** [https://weekend-ml-lab.streamlit.app/](https://weekend-ml-lab.streamlit.app/)

| Scam Shield | Movie Night | Photo Studio |
|---|---|---|
| <img src="docs/screenshots/scam-shield.png" width="320" alt="Scam Shield flagging a fake KYC SMS as spam"> | <img src="docs/screenshots/movie-night.png" width="320" alt="Movie Night recommender"> | <img src="docs/screenshots/photo-studio.png" width="320" alt="Photo Studio auto-enhance before and after"> |

## Quick start

The Scam Shield, Movie Night and Photo Studio projects are served from one Streamlit hub (`streamlit_app.py`).

```bash
git clone https://github.com/RijulBhardwaj/Weekend-Projects && cd Weekend-Projects
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy

One tap: [![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/Weekend-Projects&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py)
(Python 3.13, main file `streamlit_app.py`, no secrets needed; details under "Deploy (Streamlit Community Cloud)" below).

## Tests

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q      # 60 tests pass (checked locally)
```

### Who it is for and business value

- **Scam Shield**: anyone (or a family member or small-bank support desk) who gets UPI / OTP / KYC / parcel-fee /
  "digital arrest" texts. It explains which pattern fired and which link looks fake, so people learn to spot them.
- **Movie Night**: a small streaming or community site that needs a cold-start-capable recommender with honest
  offline numbers, not just a demo.
- **Photo Studio**: sellers and students who need a clean receipt scan or a product cut-out without installing software.

### Upgrade pass (v2): what changed and measured results

All numbers below were produced in this repo; none are estimates.

**Fix.** A cold deep link to `/movie-night` (first visit on a fresh server) flashed "Page not found". Cause: a root
`pages/` directory makes Streamlit run legacy page discovery before `st.navigation`. Renamed to `views/`.

**Scam Shield** (`weekend_apps/scam_signals.py`): India-focused rules (OTP/PIN requests, UPI PIN-to-receive, KYC threats,
electricity cut-offs, parcel fees, digital arrest, remote-access apps, lottery, task jobs; English, Hinglish, Devanagari)
and URL heuristics. Final risk = max(rule score, damped model probability).

| Test set | Scorer | Precision | Recall | F1 |
|---|---|---|---|---|
| 81 hand-written modern messages (42 scam / 39 legit; `weekend_apps/data/modern_scams_eval.csv`) | word model only (before) | 0.684 | 0.619 | 0.650 |
| same | model + rules (after) | 0.894 | 1.000 | 0.944 |
| UCI SMS held-out 1,115 messages | word model only (before) | 1.000 | 0.960 | |
| same | model + rules (after) | 0.993 | 0.953 | |

Frozen held-out set (`weekend_apps/data/frozen_eval.csv`, 44 messages: 24 genuine bank / OTP / delivery / telecom / government
notices with sender ids, 20 new scams; written before the genuine-notice logic, not used for tuning):

| Scorer | Precision | Recall | F1 |
|---|---|---|---|
| word model only | 0.458 | 0.550 | 0.500 |
| model + rules, before genuine-notice logic | 0.690 | 1.000 | 0.816 |
| after, sender not given | 0.800 | 1.000 | 0.889 |
| after, sender given | 1.000 | 1.000 | 1.000 |

The set is small (n = 44) so a perfect score is indicative only. The tuning set after the change: precision 0.977, recall 1.000, F1 0.988.
The optional sender field helps because banks and couriers use registered DLT headers (e.g. `AX-HDFCBK-S`) while scammers mostly use phone
numbers; a header is weak evidence alone since it can be imitated.

Caveat: the modern set was written by the developer alongside the rules and the model-damping factor was tuned on
it, so the "after" row is optimistic; it is a regression guard, not an independent benchmark. A transformer was
rejected for the 1 GB budget.

**Movie Night** (`weekend_apps/movies.py`, `weekend_apps/movie_eval.py`): hybrid collaborative + genre-content blend,
genre cold start (Bayesian-average rating), diversity and novelty metrics, MMR variety slider, offline evaluation tab.
Offline protocol: per-user random 80/20 split of MovieLens ml-latest-small, 586 evaluable users, k = 10, relevant =
held-out rating >= 4 (mean of 5 seeds, seeds 1-5):

| Method | Precision@10 | Recall@10 | Diversity | Novelty |
|---|---|---|---|---|
| Popularity | 0.119 | 0.118 | 0.735 | 1.66 |
| Collaborative KNN (before) | 0.119 | 0.132 | 0.739 | 3.12 |
| Hybrid, content weight 0.2 (after, default) | 0.130 | 0.143 | 0.616 | 3.15 |

The gain (about +0.01) is roughly one standard deviation across splits (std 0.006-0.010), so it is small. Popularity
is as accurate as collaborative filtering on this small dataset. The hybrid trades some genre diversity for it; the
Variety slider restores it.

**Photo Studio**: new "Remove background" tab (OpenCV GrabCut, no new dependency; best on a centred subject on a plain backdrop).

### Deploy (Streamlit Community Cloud)

1. Push the branch `ccr-89469e25-qxfhkm` to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io) create an app: branch `ccr-89469e25-qxfhkm`, main file `streamlit_app.py`, Python 3.13.
3. No secrets are needed. MovieLens (about 1 MB) is downloaded at first run into `data_cache/`.

### Development

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q && bandit -q -r weekend_apps views streamlit_app.py -ll
```
CI: `.github/workflows/ci.yml` (Python 3.13, ruff, bandit, pytest).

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
