"""Rule-based triage layer on top of the binary spam classifier.

The training dataset has only binary spam/not-spam labels. These rules do not
claim to train a separate scam classifier; they route suspicious patterns and
creator self-promotion to human review.
"""
import re

CREATOR_PROMOTION_PATTERNS = [
    r"\bcheck out my (?:channel|video|cover|music|song)\b",
    r"\bsubscribe (?:to )?my channel\b",
    r"\bsupport my (?:channel|content|work)\b",
    r"\bmy new (?:video|cover|song|channel)\b",
    r"\bfollow me (?:on|for)\b",
    r"\bplease watch my (?:video|cover)\b",
]

SCAM_PATTERNS = [
    r"\byou have won\b",
    r"\bclaim (?:your|the) (?:prize|reward|gift|winnings)\b",
    r"\bguaranteed (?:daily )?(?:income|profit|returns)\b",
    r"\bdouble your (?:money|bitcoin|crypto)\b",
    r"\b(?:send|pay) (?:me )?(?:money|a fee|gift cards?)\b",
    r"\bverify your (?:account|password|wallet)\b",
    r"\baccount (?:will be )?(?:suspended|blocked) unless\b",
    r"\b(?:recovery|processing|activation) fee\b",
    r"\bwhatsapp me to claim\b",
    r"\btelegram me to claim\b",
    r"\bfree (?:iphone|gift card|cash)\b",
]

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


def triage_comment(text: str, ml_label: str) -> dict:
    """Return final triage decision plus transparent rule flags.

    Precedence: scam-like language -> manual review; creator promotion ->
    manual review; otherwise preserve the ML spam/not-spam classification.
    """
    normalized = (text or "").lower()
    scam_hits = [p for p in SCAM_PATTERNS if re.search(p, normalized, re.IGNORECASE)]
    creator_hits = [p for p in CREATOR_PROMOTION_PATTERNS if re.search(p, normalized, re.IGNORECASE)]
    has_url = bool(URL_RE.search(normalized))

    flags = []
    reasons = []
    if scam_hits:
        flags.append("potential_scam_pattern")
        reasons.append("Possible scam-related wording detected; human verification is required.")
    if creator_hits:
        flags.append("creator_self_promotion")
        reasons.append("Possible genuine creator self-promotion; sent for manual review by policy.")
    # A URL by itself is not enough to call something a scam. It is surfaced as
    # context only when a scam phrase was also detected.
    if scam_hits and has_url:
        flags.append("contains_url")
        reasons.append("The comment also contains a URL; inspect the destination safely.")

    if scam_hits or creator_hits:
        return {
            "label": "manual_review",
            "decision": "manual_review",
            "ml_label": ml_label,
            "flags": flags,
            "review_reasons": reasons,
        }

    return {
        "label": ml_label,
        "decision": ml_label,
        "ml_label": ml_label,
        "flags": flags,
        "review_reasons": reasons,
    }
