# Upgrade decisions (elephant / goldfish review)

Elephant = what we know about the repo (data, limits, past bugs, Streamlit Community Cloud: ~1 GB RAM, CPU only,
cold starts). Goldfish = would a first-time user get value in 10 seconds?

Note on research: no web research was run in this pass; choices rest on prior knowledge of the domain and on
measurements made here. Techniques are named as ideas, not as verified state of the art.

| Item | Elephant | Goldfish | Verdict |
|---|---|---|---|
| Cold deep link `/movie-night` shows "Page not found" | Root-level `pages/` dir triggers Streamlit's legacy page discovery, which does not know the `url_path`s on the very first run | Looks broken on first visit | IMPROVE: renamed `pages/` to `views/` (regression test added) |
| Scam Shield TF-IDF model | Trained on 2000s English SMS; held-out 20% looks great but modern text is out of domain | "97% accurate" is meaningless for a UPI scam | KEEP, label its limits |
| Scam Shield India / Hinglish / Hindi rules (UPI, OTP, KYC, delivery, digital arrest, task jobs) | Pure regex, no RAM or download cost | Explains *why* in plain words | ADD |
| URL reputation heuristics (shorteners, risky TLDs, IP hosts, punycode, brand look-alikes) | Offline, no API key or network | Clear reasons per link | ADD |
| Transformer classifier | Torch + weights are hundreds of MB and slow cold starts; no labelled modern data in the repo | Not visible to the user | CUT (does not fit the 1 GB budget with margin) |
| Movie Night item KNN | Beats nothing on this dataset: popularity is as good (see README) | Fine | KEEP as the collaborative part |
| Hybrid collaborative + genre content blend | Content helps rarely-rated items; weight chosen on 5 seeds | Slider with plain wording | ADD |
| Cold start from genres | Needed: a new user has no favourites | Obvious first step | ADD |
| Diversity / novelty metrics + MMR variety slider | Cheap, matrices already in memory | Lists no longer ten sequels | ADD |
| Offline eval (precision@10 / recall@10, held-out split) | Honest numbers, 3 s runtime | A "How good is it?" tab builds trust | ADD |
| Photo Studio OCR | Needs onnxruntime/Tesseract binaries, not pip-light | Receipts to text is attractive | CUT |
| Photo Studio background removal (GrabCut) | Already in OpenCV, no new dependency | Plain-backdrop product shots work | ADD (limits stated in UI) |
| Photo Studio enhance / scan / filters | Tested, classical | Works | KEEP |
