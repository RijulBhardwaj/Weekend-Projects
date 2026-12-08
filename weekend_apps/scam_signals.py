"""Scam Shield rule layer: modern scam patterns (India-focused, English / Hinglish / Hindi) and
URL reputation heuristics. Pure module, no model, no network.

These rules complement the TF-IDF model, which was trained on 2000s English SMS and knows
nothing about UPI, KYC, OTP-sharing, digital-arrest or Hinglish scams.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

URL_FINDER = re.compile(r"(?:https?://|www\.)[^\s<>\"']+|\b(?:bit\.ly|tinyurl\.com|cutt\.ly|rb\.gy|is\.gd|t\.me)/\S+",
                        re.I)

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "rb.gy", "is.gd", "tiny.cc", "shorturl.at",
              "goo.gl", "ow.ly", "buff.ly", "t.ly", "s.id", "v.gd"}
RISKY_TLDS = {"xyz", "top", "icu", "click", "live", "info", "biz", "tk", "ml", "ga", "cf", "gq", "buzz",
              "vip", "work", "site", "online", "link", "cc", "club", "rest", "shop", "loan", "apk"}
# brand keyword -> registered domains that really belong to it (or suffixes for government sites)
BRANDS = {
    "sbi": {"sbi.co.in", "onlinesbi.sbi", "sbicard.com", "sbi.bank.in"}, "hdfc": {"hdfcbank.com", "hdfc.com"},
    "icici": {"icicibank.com", "icicidirect.com"}, "axis": {"axisbank.com"}, "kotak": {"kotak.com"},
    "pnb": {"pnbindia.in"}, "paytm": {"paytm.com"}, "phonepe": {"phonepe.com"}, "gpay": {"pay.google.com"},
    "npci": {"npci.org.in"}, "irctc": {"irctc.co.in"}, "amazon": {"amazon.in", "amazon.com"},
    "flipkart": {"flipkart.com"}, "dhl": {"dhl.com"}, "fedex": {"fedex.com"}, "bluedart": {"bluedart.com"},
    "indiapost": {"indiapost.gov.in"}, "incometax": {"incometax.gov.in"}, "uidai": {"uidai.gov.in"},
    "aadhaar": {"uidai.gov.in"}, "netflix": {"netflix.com"}, "jio": {"jio.com"}, "airtel": {"airtel.in"},
    "epfo": {"epfindia.gov.in"}, "parivahan": {"parivahan.gov.in"},
}
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "nic", "edu"}


def registered_domain(host: str) -> str:
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _is_trusted_gov(host: str) -> bool:
    return host.endswith((".gov.in", ".nic.in"))


@dataclass
class UrlReport:
    url: str
    host: str
    score: float
    reasons: list[str]


def analyze_url(url: str) -> UrlReport:
    """Heuristic reputation of one URL (0 = no concerns, 1 = very suspicious). Not a blocklist lookup."""
    raw = url.strip().rstrip(".,;)")
    parsed = urlparse(raw if "://" in raw else "http://" + raw)
    host = (parsed.hostname or "").lower()
    reasons: list[str] = []
    pts = 0.0
    if not host:
        return UrlReport(raw, host, 0.0, [])
    reg = registered_domain(host)
    tld = host.rsplit(".", 1)[-1]
    if reg in SHORTENERS:
        reasons.append("link shortener hides the real destination")
        pts += 0.45
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        reasons.append("raw IP address instead of a domain name")
        pts += 0.6
    if "xn--" in host:
        reasons.append("punycode (look-alike unicode) domain")
        pts += 0.5
    if "@" in parsed.netloc:
        reasons.append("'@' in the address can disguise the real host")
        pts += 0.5
    if tld in RISKY_TLDS and not _is_trusted_gov(host):
        reasons.append(f"'.{tld}' is a domain ending frequently used in throwaway scam sites")
        pts += 0.35
    if host.count("-") >= 2 or sum(ch.isdigit() for ch in host) >= 4:
        reasons.append("many hyphens or digits in the domain")
        pts += 0.2
    label_text = reg.split(".")[0] + " " + host
    for brand, official in BRANDS.items():
        if re.search(rf"(?<![a-z]){brand}", label_text) and reg not in official and not _is_trusted_gov(host):
            reasons.append(f"mentions '{brand}' but the domain is {reg}, not an official {brand} site")
            pts += 0.6
            break
    if parsed.scheme == "http":
        reasons.append("not encrypted (http, not https)")
        pts += 0.1
    return UrlReport(raw, host, min(1.0, pts), reasons)


def analyze_urls(text: str) -> list[UrlReport]:
    seen, out = set(), []
    for m in URL_FINDER.findall(text):
        rep = analyze_url(m)
        if rep.host and rep.url not in seen:
            seen.add(rep.url)
            out.append(rep)
    return out


# ------------------------------------------------------------------------- text patterns
@dataclass(frozen=True)
class Pattern:
    name: str
    weight: float     # standalone scam likelihood contributed by this signal
    explain: str
    regex: re.Pattern


def _p(name, weight, explain, rx):
    return Pattern(name, weight, explain, re.compile(rx, re.I | re.S))


_URG = r"(?:immediately|today|tonight|now|urgent|within \d+ ?(?:hours?|hrs?|mins?)|24 ?hours|abhi|turant|jaldi|aaj)"
PATTERNS = [
    _p("OTP / PIN / CVV request", 0.92, "Banks never ask you to share an OTP, PIN or CVV. Anyone who does is stealing it.",
       r"(?:(?:share|send|tell|forward|give|provide|enter|batao|bataiye|bhejo|bhejiye)\W+(?:\w+\W+){0,4}?"
       r"(?:otp|pin|cvv|password)\b|(?:otp|pin|cvv)\W+(?:\w+\W+){0,3}?(?:batao|bataiye|bhejo|share karein)"
       r"|ओटीपी\s*(?:भेजें|बताएं|बताओ)|(?:अपना|अपनी)\s*(?:ओटीपी|पिन))"),
    _p("UPI PIN to receive money", 0.95, "You never need a UPI PIN to RECEIVE money. Entering it sends money out.",
       r"(?:enter|put|type)\W+(?:\w+\W+){0,3}?(?:upi )?pin\W+(?:\w+\W+){0,5}?(?:receive|accept|claim|credit|refund|cashback)"
       r"|(?:scan|open)\W+(?:\w+\W+){0,4}?(?:qr|collect request)\W+(?:\w+\W+){0,8}?(?:receive|accept|claim|refund|reward|cashback|payment)"
       r"|(?:receive|accept|refund|cashback|subsidy)\W+(?:\w+\W+){0,10}?(?:enter|put)\W+(?:\w+\W+){0,3}?pin"),
    _p("KYC / PAN / Aadhaar update threat", 0.7, "Fake 'your account will be blocked unless you update KYC' messages are the most common bank phishing.",
       r"(?:kyc|e-kyc|pan|aadhaar|aadhar|केवाईसी|पैन)\W+(?:\w+\W+){0,8}?(?:expire|expired|pending|update|updat|block|suspend|verify|verif|deactivat|अपडेट|बंद)"
       r"|(?:update|verify|complete)\W+(?:\w+\W+){0,4}?(?:kyc|pan\b|aadhaar|aadhar)"),
    _p("Account block / suspension threat", 0.55, "Threatening to freeze or close an account is a pressure tactic.",
       r"(?:account|a/c|card|sim|number|connection|खाता|अकाउंट)\W+(?:\w+\W+){0,6}?(?:blocked?|suspend\w*|frozen?|freez\w*|deactivat\w*|disconnect\w*|cut|band|बंद|kat jayega|ban)"
       r"|(?:block|ho gaya)\W+(?:\w+\W+){0,3}?(?:account|khata)"),
    _p("Utility disconnection threat", 0.8, "Electricity-disconnection texts that ask you to call an 'officer' are a known scam.",
       r"(?:electricity|bijli|power|बिजली)\W+(?:\w+\W+){0,8}?(?:disconnect\w*|cut|kat|band|बंद|कट)"),
    _p("Parcel / customs fee request", 0.65, "Real couriers do not hold parcels for a small UPI or card 'fee' sent by link.",
       r"(?:parcel|package|courier|consignment|shipment|delivery)\W+(?:\w+\W+){0,10}?(?:held|hold|on hold|failed|pending|undelivered|incomplete|customs|clearance|return|redelivery)"
       r"(?:\W+\w+){0,12}?\W+(?:pay|fee|charge|confirm|address|link|click)"),
    _p("Digital arrest / authority impersonation", 0.93, "No police, CBI, customs or TRAI officer arrests or fines people over a phone or video call.",
       r"(?:cbi|police|customs|narcotics|trai|cyber ?crime|cyber police|enforcement directorate|court)\W+(?:\w+\W+){0,12}?"
       r"(?:arrest|illegal|drugs|warrant|case|fine|disconnect\w*|notice|clearance)"),
    _p("Remote-access app request", 0.9, "Installing AnyDesk, TeamViewer or an APK gives the caller control of your phone and bank apps.",
       r"(?:anydesk|team ?viewer|quick ?support|rustdesk|\.apk\b|install\W+(?:\w+\W+){0,3}?app)"),
    _p("Lottery / prize claim", 0.8, "You cannot win a lottery you did not enter. Prize 'claims' ask for fees or bank details.",
       r"(?:kbc|kaun banega|lucky draw|lottery|lotery|लॉटरी|जीत|jeet\w*)\W+(?:\w+\W+){0,12}?(?:won|win|winner|prize|claim|crore|lakh|lucky|रुपये|इनाम|jeete|aapne)"
       r"|(?:you (?:have )?won|congratulations)\W+(?:\w+\W+){0,10}?(?:rs\.?|₹|inr|lakh|crore|iphone|prize|trip)"),
    _p("Work-from-home / task job lure", 0.8, "Unrealistic daily pay for liking videos or rating products is an advance-fee or task scam.",
       r"(?:earn|income|salary|कमाएं)\W+(?:\w+\W+){0,4}?(?:rs\.?|₹|inr)?\s?\d[\d,]*\W+(?:\w+\W+){0,6}?(?:daily|per day|a day|every day|hour|weekly)"
       r"|(?:part[- ]?time|work from home|online task|task job|simple tasks|like youtube)"),
    _p("Upfront fee for loan / refund / gift", 0.7, "Legitimate lenders and refunds do not require a processing fee first.",
       r"(?:loan|refund|subsidy|gift|reward|prize|iphone)\W+(?:\w+\W+){0,12}?(?:processing fee|shipping fee|pay (?:rs|₹|inr)|fee of)"
       r"|(?:pay|send)\W+(?:rs\.?|₹|inr)\s?\d+\W+(?:\w+\W+){0,8}?(?:to receive|to claim|to release|shipping|processing|redelivery)"),
    _p("Reward points / cashback expiry", 0.6, "'Points expire today, redeem now' is bait for phishing links.",
       r"(?:reward|points|cashback)\W+(?:\w+\W+){0,8}?(?:expir\w+|redeem|claim)\W+(?:\w+\W+){0,6}?(?:today|now|abhi|immediately|aaj|link|http)"),
    _p("Pending challan / tax refund link", 0.6, "Traffic fines and tax refunds are not collected or paid through texted links.",
       r"(?:challan|income tax|tax refund|e-?challan)\W+(?:\w+\W+){0,10}?(?:pending|pay|refund|claim|notice)"),
]
# Warnings like "never share your OTP" are legitimate bank text; they must not trigger OTP rules.
SAFE_OTP_WARNING = re.compile(
    r"(?:do not|don't|dont|never|not to|kisi (?:ko|ke saath) (?:na|mat))\W+(?:\w+\W+){0,3}?(?:share|disclose|tell|give)"
    r"|(?:share|disclose)\W+(?:\w+\W+){0,3}?(?:na|mat) kar|never ask", re.I)
# Legit ride-hailing / delivery handover: "Share your OTP 4421 with the driver"
HANDOVER = re.compile(r"(?:share|give|tell)\W+(?:your\W+)?otp\W+\d{3,8}\W+(?:with|to)\W+(?:the\W+)?(?:driver|rider|agent|partner|delivery)", re.I)
OTP_PATTERN_NAME = "OTP / PIN / CVV request"


@dataclass
class Signal:
    name: str
    weight: float
    explain: str
    evidence: str


def text_signals(text: str) -> list[Signal]:
    out = []
    safe_otp = bool(SAFE_OTP_WARNING.search(text) or HANDOVER.search(text))
    for p in PATTERNS:
        if p.name == OTP_PATTERN_NAME and safe_otp:
            continue
        m = p.regex.search(text)
        if m:
            out.append(Signal(p.name, p.weight, p.explain, re.sub(r"\s+", " ", m.group(0))[:90]))
    return out


# ------------------------------------------------------------ genuine transactional notices
# TRAI DLT sender headers look like "AX-HDFCBK-S": 2-letter operator/circle prefix, a 3-6 char brand header and,
# since 2025, a type suffix added by the operator (S service, T transactional, G government, P promotional).
DLT_HEADER = re.compile(r"^[A-Z]{2}-[A-Z0-9]{3,8}(?:-([STPG]))?$")
MASKED_ACCOUNT = re.compile(r"(?:\b(?:a/c|acct?|account|card|upi)\W{0,3}(?:no\.?\W{0,2})?)?\bX{1,}\d{3,4}\b|\bx{2,}\d{3,4}\b"
                            r"|\*{2,}\d{3,4}\b", re.I)
SAFETY_PHRASE = re.compile(r"(?:do not|don't|never)\W+share\b|never ask|not you\?|if not (?:done by )?you", re.I)
TXN_VOCAB = re.compile(r"\b(?:debited|credited|avl\.? ?(?:bal|lmt|limit)|available (?:bal|limit)|balance|ref(?:erence)? ?no|"
                       r"pnr|awb|consignment|dispatched|out for delivery|delivered|nav|sip|premium|appointment|"
                       r"recharge(?:d)?|validity|shipped|order|received|status)\b", re.I)
URGENT_DEMAND = re.compile(
    r"\b(?:pay|click|verify|update|install|call|send|share)\b[^.]{0,60}\b(?:now|immediately|today|tonight|urgent\w*|within \d+)\b"
    r"|\b(?:urgent\w*|immediately|act now|final notice)\b", re.I)


def _is_official(host: str) -> bool:
    reg = registered_domain(host)
    return _is_trusted_gov(host) or any(reg in official for official in BRANDS.values())


@dataclass
class SenderInfo:
    dlt: bool
    suffix: str | None
    note: str


def sender_info(sender: str | None) -> SenderInfo:
    """Interpret an SMS sender id. Only a *format* check: DLT headers can be imitated, so it is weak evidence."""
    s = (sender or "").strip().upper()
    if not s:
        return SenderInfo(False, None, "no sender given")
    m = DLT_HEADER.match(s)
    if m:
        suf = m.group(1)
        if suf == "P":
            return SenderInfo(True, "P", "registered header, promotional category")
        return SenderInfo(True, suf, "DLT-style registered header" + (f" (-{suf})" if suf else ""))
    if re.fullmatch(r"\+?\d[\d ]{8,13}", s):
        return SenderInfo(False, None, "ordinary phone number: banks and couriers send alerts from registered headers")
    return SenderInfo(False, None, "unrecognised sender format")


@dataclass
class LegitAssessment:
    points: float
    reasons: list[str]
    blocked_by: list[str]

    @property
    def likely(self) -> bool:
        return self.points >= 2 and not self.blocked_by


def assess_transactional(text: str, sender: str | None = None, urls: list[UrlReport] | None = None) -> LegitAssessment:
    """Evidence that a message is a genuine bank / OTP / delivery / telecom notice.

    Needs two kinds of evidence AND no disqualifier (a suspicious link, or an urgent request to pay,
    click, verify or call).
    """
    urls = analyze_urls(text) if urls is None else urls
    pts, why, blocked = 0.0, [], []
    si = sender_info(sender)
    if si.dlt and si.suffix != "P":
        pts += 1.0 if si.suffix else 0.5
        why.append(si.note)
    if MASKED_ACCOUNT.search(text):
        pts += 1.0
        why.append("masked account / card number (XX1234 style)")
    if SAFETY_PHRASE.search(text) or HANDOVER.search(text):
        pts += 1.0
        why.append("'never share' safety wording or OTP hand-over to a delivery partner")
    if TXN_VOCAB.search(text):
        pts += 1.0
        why.append("routine transaction wording (debited, balance, PNR, delivered...)")
    if urls and all(_is_official(u.host) for u in urls):
        pts += 1.0
        why.append("every link points to an official brand or .gov.in domain")
    if any(u.score > 0 for u in urls):
        blocked.append("contains a suspicious link")
    if URGENT_DEMAND.search(text):
        blocked.append("urgent request to pay, click, verify or call")
    return LegitAssessment(pts, why, blocked)


@dataclass
class RuleVerdict:
    score: float
    signals: list[Signal]
    urls: list[UrlReport]
    legit: LegitAssessment | None = None


STRONG = 0.8   # signals at or above this weight are never suppressed by genuine-notice evidence


def rule_score(text: str, sender: str | None = None) -> RuleVerdict:
    """Noisy-OR of pattern weights and the worst URL score. 0 when nothing fires.

    When the message looks like a genuine transactional notice (see ``assess_transactional``), weaker pattern
    matches such as a bare 'KYC' mention are dropped; strong scam patterns (OTP requests, UPI PIN to
    receive money, digital arrest, remote-access apps...) are always kept.
    """
    urls = analyze_urls(text)
    legit = assess_transactional(text, sender, urls)
    sigs = text_signals(text)
    if legit.likely:
        sigs = [x for x in sigs if x.weight >= STRONG]
    keep = 1.0
    for x in sigs:
        keep *= 1.0 - x.weight
    if urls:
        worst = max(u.score for u in urls)
        # A bad link alone is moderately suspicious; with a scam pattern it compounds.
        keep *= 1.0 - 0.8 * worst
    return RuleVerdict(round(1.0 - keep, 4), sigs, urls, legit)


# Wording typical of the 2000s UCI spam the model was trained on. Without it, and without any rule
# firing, the model is out of its depth on modern bank / delivery notices, so its score is damped.
CLASSIC_SPAM_WORDING = re.compile(
    r"\b(?:txt|text|reply|call|ringtone|mobile|claim|prize|win|won|winner|free|urgent|chat|stop|sms|pobox|award)\b"
    r"|\b\d{5}\b", re.I)
OUT_OF_DOMAIN_DAMPING = 0.6


GENUINE_NOTICE_DAMPING = 0.25


def combined_probability(model_p, texts, senders=None) -> list[float]:
    """Final risk = max(rule score, damped model probability).

    The model was trained on 2000s English SMS, so its score is damped: by ``GENUINE_NOTICE_DAMPING`` when the
    message shows genuine-transactional evidence, else by ``OUT_OF_DOMAIN_DAMPING`` unless it contains classic
    SMS-spam wording. Both factors were chosen on ``data/modern_scams_eval.csv`` only (see README).
    """
    senders = [None] * len(texts) if senders is None else senders
    out = []
    for p, t, snd in zip(model_p, texts, senders, strict=True):
        rv = rule_score(t, snd)
        if rv.legit is not None and rv.legit.likely:
            g = GENUINE_NOTICE_DAMPING
        else:
            g = 1.0 if CLASSIC_SPAM_WORDING.search(t) else OUT_OF_DOMAIN_DAMPING
        out.append(max(float(p) * g, rv.score))
    return out


def mostly_non_english(text: str) -> bool:
    """True when most letters are outside ASCII (e.g. Devanagari): the English-trained model is unreliable."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(not c.isascii() for c in letters) / len(letters) > 0.4
