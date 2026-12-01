from src.policy import triage_comment


def test_creator_promotion_goes_to_manual_review():
    result = triage_comment(
        "Check out my channel for more videos. Subscribe and support my content!",
        "spam",
    )
    assert result["label"] == "manual_review"
    assert "creator_self_promotion" in result["flags"]


def test_scam_like_claim_goes_to_manual_review():
    result = triage_comment(
        "You have won a prize. Click this link to claim your reward: https://example.invalid",
        "spam",
    )
    assert result["label"] == "manual_review"
    assert "potential_scam_pattern" in result["flags"]
    assert "contains_url" in result["flags"]


def test_ordinary_comment_keeps_ml_classification():
    result = triage_comment("I love this song, it brings back memories.", "not_spam")
    assert result["label"] == "not_spam"


def test_sarcasm_not_automatically_overridden_by_rules():
    result = triage_comment(
        "Wow, another masterpiece. My ears are thanking me for this one 😂",
        "spam",
    )
    # Rules do not claim to understand sarcasm; the ML output remains visible.
    assert result["label"] == "spam"
    assert result["ml_label"] == "spam"
