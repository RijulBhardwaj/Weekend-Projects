# Upgrade decisions (elephant / goldfish review)

Elephant = what we know about the repo (data, limits, past bugs, Streamlit Community Cloud: ~1 GB RAM, CPU only,
cold starts). Goldfish = would a first-time user get value in 10 seconds?

## Research (4 searches, run after the first build)

Secondary sources only; original RBI / CERT-In / TRAI documents were not opened, so confirm exact wording and dates there.

- RBI cautions against KYC-update frauds and tells people never to share account details, KYC copies or OTPs with unknown
  parties; names the UPI "collect request" PIN trick and malicious APKs sent by SMS that steal OTPs.
  [RBI press release 52216](https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=52216),
  [RBI press release 53185](https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=53185).
  -> backs the OTP/PIN, UPI-PIN-to-receive, KYC and remote-app/APK rules.
- CERT-In advisory (Oct 2024, as reported) on online scams incl. "digital arrest" (agencies do not demand money over
  WhatsApp/video calls); CERT-In alerts on smishing links imitating bank portals and on OTP/KYC fraud.
  [Deccan Herald](https://deccanherald.com/amp/story/india%2Fscammers-blackmail-people-using-digital-arrest-online-scams-cyber-advisory-3251120),
  [Free Press Journal](https://www.freepressjournal.in/amp/mumbai/otp-kyc-identity-theft-frauds-cert-in-issues-alert-warning-for-citizens-more-details-inside),
  [CERT-In awareness booklet, Oct 2025](https://www.csk.gov.in/documents/CERT-In-NCSAM-Book_2025-10-01.pdf).
  -> backs the digital-arrest rule and the "banks do not ask for sensitive data by SMS" principle.
- TRAI DLT sender headers: since May 2025 operators append a type suffix (S service, T transactional, G government,
  P promotional) to the registered header; the operator adds it, senders do not. Only a vendor summary was found, not TRAI
  itself, and it did not confirm any specific header such as AX-HDFCBK.
  [Zoho community summary](https://help.zoho.com/portal/en/community/topic/important-update-trai-mandates-new-sms-header-format).
  -> `sender_info()` checks the header *format* only; headers can be imitated, so it is weak evidence.
- Google Messages: on-device ML spam filtering, URL checks, and separate on-device Scam Detection of conversations.
  [Google blog](https://blog.google/security/new-ai-powered-scam-detection-features/),
  [Google support](https://support.google.com/messages/answer/9327903?hl=en).
  -> confirms the layered design (patterns + URL checks + on-device model). Truecaller's SMS filter returned no
  usable result, so it is not covered.

## Genuine-notice fix (added after review)

Flagging real bank alerts and OTPs is the costliest failure. `assess_transactional` scores evidence (DLT header, masked
XX1234 account, "never share" wording or OTP hand-over, routine transaction vocabulary, only official links) and needs
>= 2 points and no disqualifier (suspicious link, urgent pay/click/verify/call request). Then the model score is x0.25
and weak pattern hits are ignored; strong scam patterns are never suppressed. Tuned on `weekend_apps/data/modern_scams_eval.csv` only;
`weekend_apps/data/frozen_eval.csv` (44 messages) was written before the change and not used for tuning, though I had seen the pre-change
list of its errors before designing the rules.

| Item | Elephant | Goldfish | Verdict |
|---|---|---|---|
| Cold deep link `/movie-night` shows "Page not found" | Root-level `pages/` dir triggers Streamlit's legacy page discovery, which does not know the `url_path`s on the very first run | Looks broken on first visit | IMPROVE: renamed `pages/` to `views/` (regression test added) |
| Genuine-notice evidence + sender field | Wrong alarms on real bank alerts erode trust fastest | Optional sender box with plain explanation | ADD |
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
