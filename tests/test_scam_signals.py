import pytest

from weekend_apps import scam_shield as ss
from weekend_apps import scam_signals as sg


def names(text):
    return {s.name for s in sg.text_signals(text)}


def test_otp_request_fires_but_safety_warning_does_not():
    assert "OTP / PIN / CVV request" in names("Please share your OTP to complete the refund")
    assert "OTP / PIN / CVV request" in names("Apna OTP batao taaki KYC verify ho sake")
    assert "OTP / PIN / CVV request" in names("अपना ओटीपी भेजें")
    assert "OTP / PIN / CVV request" not in names("Your OTP is 482913. Do not share this OTP with anyone.")
    assert "OTP / PIN / CVV request" not in names("Share your OTP 4421 with the driver to start the trip.")


def test_upi_pin_to_receive_money():
    assert "UPI PIN to receive money" in names(
        "Scan the QR code and enter your UPI PIN to receive the refund"
    )
    assert not names("PhonePe: You paid Rs 450 to Big Bazaar. UPI Ref 8823. Check history in the app.")


def test_kyc_and_digital_arrest_and_electricity():
    assert "KYC / PAN / Aadhaar update threat" in names(
        "Your KYC has expired, update it now or the account is blocked"
    )
    assert "Digital arrest / authority impersonation" in names(
        "This is CBI. A parcel in your name has drugs, you face arrest"
    )
    assert "Utility disconnection threat" in names(
        "Your electricity will be disconnected tonight, call the officer"
    )
    assert not names("Hey, are we still on for dinner at 8?")


def test_url_heuristics():
    r = sg.analyze_url("http://sbi-kyc-update.xyz/login")
    assert r.score >= 0.8 and any("not an official sbi" in x for x in r.reasons)
    assert sg.analyze_url("https://www.amazon.in/orders").score == 0.0
    assert sg.analyze_url("https://myaadhaar.uidai.gov.in").score == 0.0
    assert any("shortener" in x for x in sg.analyze_url("https://bit.ly/abc").reasons)
    assert any("IP address" in x for x in sg.analyze_url("http://192.168.4.4/pay").reasons)
    assert any("punycode" in x for x in sg.analyze_url("https://xn--pypal-4ve.com").reasons)
    assert sg.registered_domain("shop.example.co.in") == "example.co.in"


def test_rule_score_compounds_and_is_zero_when_clean():
    assert sg.rule_score("See you at lunch").score == 0.0
    bad = sg.rule_score("Your account will be blocked, update KYC at http://bank-kyc.top now")
    assert bad.score > 0.9 and bad.urls


def test_combined_never_lower_than_rules_and_damps_model_only_text():
    text = "Refund pending. Enter your UPI PIN to receive the money."
    assert sg.combined_probability([0.0], [text])[0] >= 0.9
    plain = "Your order shipped and arrives Friday."
    assert sg.combined_probability([0.8], [plain])[0] == pytest.approx(0.8 * sg.OUT_OF_DOMAIN_DAMPING)
    classic = "WIN a prize now"
    assert sg.combined_probability([0.8], [classic])[0] == pytest.approx(0.8)


def test_mostly_non_english():
    assert sg.mostly_non_english("आपका बैंक खाता बंद हो जाएगा")
    assert not sg.mostly_non_english("Hello there")


def test_modern_set_combined_beats_model_alone():
    trained = ss.train()
    res = ss.modern_comparison(trained.model)
    assert res["n"] >= 70
    assert res["combined"]["recall"] >= 0.95
    assert res["combined"]["f1"] > res["model"]["f1"] + 0.15


def test_score_dataframe_has_parts():
    import pandas as pd

    trained = ss.train()
    out = ss.score_dataframe(
        trained.model, pd.DataFrame({"text": ["Enter UPI PIN to receive refund", "lunch at 1?"]}), "text"
    )
    assert {"model_probability", "rule_score", "signals", "spam_probability", "verdict"} <= set(out.columns)
    assert out["verdict"].tolist() == ["SPAM", "LEGIT"]
