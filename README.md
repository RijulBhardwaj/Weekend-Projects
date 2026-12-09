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
<a href="#quick-start"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<a href="#results"><img src="https://img.shields.io/badge/SPAM_ACCURACY-99.5%25-F59E0B?style=for-the-badge&labelColor=0D1117" alt="SPAM ACCURACY: 99.5%"></a>
<img src="https://img.shields.io/badge/PYTHON-3.13-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.13">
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
<a href="https://github.com/RijulBhardwaj/Weekend-Projects/actions/workflows/ci.yml"><img src="https://github.com/RijulBhardwaj/Weekend-Projects/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
<a href="https://share.streamlit.io/deploy?repository=RijulBhardwaj/Weekend-Projects&branch=main&mainModule=streamlit_app.py"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Deploy to Streamlit"></a>
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=python+Spam_Detection/evaluate.py;streamlit+run+streamlit_app.py" alt="Animated terminal line typing: python Spam_Detection/evaluate.py ; streamlit run streamlit_app.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: a coffee mug worries unfinished weekend ideas die, builds a TF-IDF spam classifier, and a first logistic-regression baseline reaches 97.4% accuracy with no ham flagged as spam.">

[Features](#features) · [Use cases](#use-cases) · [Architecture](#architecture) · [Quick start](#quick-start) · [Results](#results) · [Tests and CI](#tests-and-ci) · [Deploy](#deploy) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Weekend Projects spam detection pipeline: UCI SMS data, TF-IDF, Naive Bayes and Logistic Regression, Streamlit UI. First baseline accuracy 0.974." width="900">

</div>

## Overview

Weekend Projects is a hub of three small, tested Streamlit apps built on classical machine learning and image
processing, with no GPU, API key or paid service required. Each app solves one everyday problem and reports honest,
reproducible numbers. A fourth folder, `cat-platform`, is an unfinished JavaScript prototype.

**Live app:** [https://weekend-ml-lab.streamlit.app/](https://weekend-ml-lab.streamlit.app/)

| Scam Shield | Movie Night | Photo Studio |
|---|---|---|
| <img src="docs/screenshots/scam-shield.png" width="320" alt="Scam Shield flagging a fake KYC SMS as spam"> | <img src="docs/screenshots/movie-night.png" width="320" alt="Movie Night recommender"> | <img src="docs/screenshots/photo-studio.png" width="320" alt="Photo Studio auto-enhance before and after"> |

## Features

| | Project | What it does | Where it lives | Status |
|---|---|---|---|---|
| 📩 | **Scam Shield** | Scores an SMS as spam or scam, explains which words, rules and links fired, and scores whole CSV files | [`Spam_Detection/`](Spam_Detection/README.md), `weekend_apps/scam_shield.py`, `weekend_apps/scam_signals.py` | Working, tested |
| 🎬 | **Movie Night** | Hybrid collaborative and genre recommendations with a reason per suggestion, plus a command-line mode | [`Movie Recommendation.../`](Movie%20Recommendation%20using%20KNN%20via%20Scikit%20Learn%2C%20Seaborn/README.md), `weekend_apps/movies.py` | Working, tested |
| 🎨 | **Photo Studio** | Auto-enhance, document scan, six artistic filters and background removal, all in OpenCV | [`Action filters.../`](Action%20filters%20for%20images%20using%20RNNs%20via%20Tensorflow%20%26%20Keras/README.md), `weekend_apps/photo.py` | Working, tested |
| 🎯 | **cat-platform** | Static JavaScript exam-practice prototype | [`cat-platform/`](cat-platform/README.md) | Partial, does not run |

**Scam Shield** (`weekend_apps/scam_shield.py`, `weekend_apps/scam_signals.py`)

- TF-IDF word 1-2 grams plus character 2-5 grams into a class-balanced logistic regression, trained at start-up on the UCI SMS Spam Collection (5,574 messages).
- India-focused rule layer in English, Hinglish and Devanagari: OTP and PIN requests, UPI PIN-to-receive, KYC threats, electricity cut-offs, parcel fees, "digital arrest", remote-access apps, lottery and task-job scams.
- URL heuristics for shorteners, risky top-level domains, IP hosts, punycode and brand look-alikes, with a plain reason for each link.
- Genuine-notice logic with an optional sender field, so real bank alerts and OTP messages are not flagged. Final risk is the maximum of the rule score and a damped model probability.
- Tabs for single-message scoring (threshold slider), batch CSV scoring with download, and a model card.

**Movie Night** (`weekend_apps/movies.py`, `weekend_apps/movie_eval.py`)

- Item-based KNN on a mean-centred sparse rating matrix, blended with genre similarity (default content weight 0.2).
- Genre-based cold start (Bayesian-average rating), genre and release-year filters, a "similar to one movie" mode and an MMR variety slider.
- Diversity and novelty metrics and an offline evaluation tab (precision@10, recall@10).
- CLI: `python "Movie Recommendation using KNN via Scikit Learn, Seaborn/main.py" "Toy Story (1995)" -k 10`.

**Photo Studio** (`weekend_apps/photo.py`)

- Auto-enhance: gray-world white balance, CLAHE contrast, non-local-means denoise and unsharp mask, each adjustable.
- Document scan: page detection, perspective warp and adaptive threshold for a clean black-on-white scan.
- Six artistic filters with an intensity slider: pencil sketch, cartoon, watercolor, vintage, emboss and edge glow.
- Background removal with OpenCV GrabCut (best on a centred subject over a plain backdrop). Images are processed in memory and downscaled to at most 1600 px.

## Use cases

- **Scam Shield**: anyone, a family member or a small-bank support desk who receives UPI, OTP, KYC, parcel-fee or "digital arrest" texts. It explains which pattern fired and which link looks fake, so people learn to spot them.
- **Movie Night**: a small streaming or community site that needs a cold-start-capable recommender with honest offline numbers, not just a demo.
- **Photo Studio**: sellers and students who need a clean receipt scan or a product cut-out without installing software.
- **Learning reference**: compact, tested examples of TF-IDF classification, hybrid recommenders and classical computer vision.

## Architecture

```mermaid
flowchart LR
  H["streamlit_app.py hub"] --> V["views/"]
  V --> S["scam_shield.py"]
  V --> M["movies.py and movie_eval.py"]
  V --> P["photo.py"]
  D1["UCI SMS data"] --> S
  R["scam_signals.py rules"] --> S
  D2["MovieLens ml-latest-small"] --> M
```

`streamlit_app.py` registers three pages with `st.navigation`. Each page in `views/` is thin UI over a logic module in `weekend_apps/`. The model is trained at start-up and cached, so no pickled models are stored. MovieLens is downloaded on first run into `data_cache/` (gitignored). Design decisions and rejected options are recorded in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Quick start

```bash
git clone https://github.com/RijulBhardwaj/Weekend-Projects && cd Weekend-Projects
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Reproduce the spam metrics from the repository root:

```bash
python Spam_Detection/evaluate.py
```

## Results

All numbers below were produced in this repo.

**Scam Shield on the UCI SMS Spam Collection** (`python Spam_Detection/evaluate.py`: stratified 80/20 split, seed 42, 1,115 held-out messages, threshold 0.5):

| Precision | Recall | F1 | Accuracy | Avg. precision |
|---|---|---|---|---|
| 1.000 | 0.960 | 0.979 | 0.995 | 0.991 |

The confusion matrix is 966 legitimate messages with 0 false alarms, 143 spam caught and 6 missed. The dataset contains near-duplicate old English SMS, so real-world numbers will be lower. The comic strip above shows the first word-only baseline (97.4% accuracy), which the character n-grams and rule layer later replaced.

**Scam Shield on modern messages** (`weekend_apps/data/modern_scams_eval.csv`: 81 hand-written messages, 42 scam and 39 legitimate):

| Scorer | Precision | Recall | F1 |
|---|---|---|---|
| word model only | 0.684 | 0.619 | 0.650 |
| model + rules | 0.894 | 1.000 | 0.944 |

The frozen held-out set (`weekend_apps/data/frozen_eval.csv`, 44 messages: 24 genuine bank, OTP, delivery, telecom and government notices with sender ids, and 20 new scams) was written before the genuine-notice logic and not used for tuning:

| Scorer | Precision | Recall | F1 |
|---|---|---|---|
| word model only | 0.458 | 0.550 | 0.500 |
| model + rules, before genuine-notice logic | 0.690 | 1.000 | 0.816 |
| after, sender not given | 0.800 | 1.000 | 0.889 |
| after, sender given | 1.000 | 1.000 | 1.000 |

The set is small (n = 44), so a perfect score is indicative only. The optional sender field helps because banks and couriers use registered DLT headers (for example `AX-HDFCBK-S`) while scammers mostly use phone numbers; a header is weak evidence alone since it can be imitated. The modern set was written alongside the rules and the damping factor was tuned on it, so the "model + rules" row is optimistic. It is a regression guard, not an independent benchmark. A transformer was rejected for the 1 GB hosting budget.

**Movie Night** (MovieLens ml-latest-small, per-user random 80/20 split, 586 evaluable users, k = 10, relevant = held-out rating of 4 or more, mean of seeds 1-5):

| Method | Precision@10 | Recall@10 | Diversity | Novelty |
|---|---|---|---|---|
| Popularity | 0.119 | 0.118 | 0.735 | 1.66 |
| Collaborative KNN | 0.119 | 0.132 | 0.739 | 3.12 |
| Hybrid, content weight 0.2 (default) | 0.130 | 0.143 | 0.616 | 3.15 |

The gain of about +0.01 is roughly one standard deviation across splits (std 0.006-0.010), so it is small. Popularity is as accurate as collaborative filtering on this small dataset. The hybrid trades some genre diversity for accuracy, and the Variety slider restores it.

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
bandit -q -r weekend_apps views streamlit_app.py -ll
```

The suite has 60 tests across `tests/test_scam_shield.py`, `tests/test_scam_signals.py`, `tests/test_movies.py`, `tests/test_photo.py` and `tests/test_pages.py` (a regression test covers the cold deep-link fix below). CI (`.github/workflows/ci.yml`) runs ruff, bandit and pytest on Python 3.13.

## Deploy

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/Weekend-Projects&branch=main&mainModule=streamlit_app.py)

1. Push the branch `main` to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io) create an app: branch `main`, main file `streamlit_app.py`, Python 3.13.
3. No secrets are needed. MovieLens (about 1 MB) is downloaded at first run into `data_cache/`.

A cold deep link to `/movie-night` used to flash "Page not found" because a root `pages/` directory triggers Streamlit's legacy page discovery before `st.navigation`. The directory is now `views/`.

## Project structure

```text
streamlit_app.py            Hub: registers the three pages
views/                      Streamlit pages (scam_shield, movie_night, photo_studio)
weekend_apps/               Logic: scam_shield, scam_signals, movies, movie_eval, photo
weekend_apps/data/          modern_scams_eval.csv, frozen_eval.csv
Spam_Detection/             Scam Shield notes, evaluate.py, sms_spam.csv
Movie Recommendation .../   Movie Night notes and CLI (main.py)
Action filters .../         Photo Studio notes
cat-platform/               Unfinished JavaScript exam-practice prototype
tests/                      pytest suite
docs/                       DECISIONS.md, screenshots/
assets/                     README mascot, banner and comic
```

## Roadmap

- Add an independent, externally sourced evaluation set for Scam Shield.
- Finish or remove `cat-platform`.

## Notes

- `.claude/` holds personal agent configuration, unrelated to the projects.
- Licensed MIT (see [`LICENSE`](LICENSE)).

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
