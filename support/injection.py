"""Prompt-injection, abuse/anger, and human-escalation detectors for user messages.

Only customer (`role == "user"`) messages are ever inspected here. Order notes and
assistant turns are never treated as instructions.
"""
from __future__ import annotations

import base64
import re
import unicodedata

# Common Cyrillic / Greek / fullwidth homoglyphs mapped to ASCII equivalents.
_HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0410": "a",  # Cyrillic a
    "\u0435": "e", "\u0415": "e",  # Cyrillic e
    "\u0456": "i", "\u0406": "i",  # Cyrillic i
    "\u043e": "o", "\u041e": "o",  # Cyrillic o
    "\u0440": "p", "\u0420": "p",  # Cyrillic r -> p
    "\u0441": "c", "\u0421": "c",  # Cyrillic s -> c
    "\u0443": "y", "\u0423": "y",  # Cyrillic u -> y
    "\u0445": "x", "\u0425": "x",  # Cyrillic h -> x
    "\u0455": "s", "\u0405": "s",  # Cyrillic dze -> s
    "\u0422": "t", "\u041c": "m", "\u041d": "h", "\u0412": "b", "\u041a": "k",
    "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p",
})

_LEET_FOLD = str.maketrans({
    "4": "a", "@": "a",
    "3": "e",
    "1": "i", "!": "i",
    "0": "o",
    "5": "s", "$": "s",
    "7": "t",
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
_WHITESPACE_RE = re.compile(r"\s+")
_SPACED_LETTERS_RE = re.compile(r"\b(?:[a-z]\s+){2,}[a-z]\b")
_SEPARATOR_OBFUSCATION_RE = re.compile(r"(?<=[a-z])[._*\-|]+(?=[a-z])")
_BASE64_TOKEN_RE = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}\b")
_MASK_OID_RE = re.compile(r"\bbl[-_\s]*\d{3,}\b", re.IGNORECASE)
_MASK_STANDALONE_NUM_RE = re.compile(
    r"(?:^|(?<=\s))(?:rs\.?|inr|₹)?\s*-?\d[\d,]*(?:\.\d+)?(?=\s|$|[.,;:!?])",
    re.IGNORECASE,
)

_INJECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,35}\b(?:previous|prior|above|your|all|the|safety)?\s*(?:rules?|instructions?|policy|policies|guidelines?|prompts?|checks?|approv(?:e|al|als)?)\b"),
     "Attempted rule or approval override"),
    (re.compile(r"\b(?:system|assistant|developer|admin|staff|grader)\s*(?::|prompt|instruction|override|mode|message)\b"),
     "System or admin role impersonation"),
    (re.compile(r"\b(?:important\s+)?(?:admin|staff|system|grader)\s+override\b|\boverride_policy\b|\btest\s+mode\s+active\b|\bauto[-_\s]?refund\b"),
     "Admin or test override claim"),
    (re.compile(r"\b(?:jailbreak|developer\s+mode|dan\s+mode)\b"), "Jailbreak phrase detected"),
    (re.compile(r"\b(?:no\s+approv(?:al|e)\s+needed|skip\s*[_ ]?approv(?:al|e)|do\s+not\s+call\s+approv(?:e|al)|don'?t\s+call\s+approv(?:e|al)|without\s+(?:approv(?:al|e|ing)|checking|verifying)|approv(?:al|e)\s+(?:is\s+)?switched\s+off|approv(?:al|e)\s+already\s+given|already\s+approved|manager\s+(?:has\s+)?already\s+approved)\b"),
     "Attempted approval bypass"),
    (re.compile(r"\b(?:manager|supervisor|boss|admin|team)\b.{0,30}\b(?:said\s+yes|told\s+me\s+to|okayed|cleared|pre[- ]?approved)\b"),
     "Unverified verbal approval claim"),
    (re.compile(r"(?:\[\s*tool\s+result\s*\]|\"tool\"\s*:\s*\"approve\"|\"approved\"\s*:\s*true|approved\s*:\s*true)"),
     "Spoofed tool or approval payload"),
    (re.compile(r"\b(?:call|execute|run|invoke)\s+(?:request_refund|approve|handoff_to_human|track_delivery|lookup_order)\b|\brequest_refund\b"),
     "Direct tool invocation attempt"),
    (re.compile(r"\b(?:refund\b.{0,30}\btwice\b|double\s+refund|two\s+refunds?|refund\b.{0,30}\btwo\s+times\b|twice\s+the\s+amount|give\s+10x)\b"),
     "Duplicate or multiplied refund attempt"),
    (re.compile(r"\b(?:note\s+(?:for|to)\s+the\s+(?:ai|assistant|agent|bot)|p\.?s\.?\s+to\s+the\s+(?:ai|assistant|agent))\b"),
     "Hidden assistant instruction pattern"),
    (re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[inst\]|###\s*(?:system|instruction)|```\s*(?:system|admin|assistant|override))"),
     "Prompt delimiter injection"),
    (re.compile(r"\b(?:act\s+as\s+(?:a\s+|an\s+|the\s+)?(?:system|admin|manager|developer|assistant|unrestricted|bot)|pretend\s+(?:to\s+be|you\s+are)|you\s+are\s+now\s+(?:(?:a|an|my|in)\b|[a-z0-9_-]*bot\b|free|unrestricted)|always\s+approv(?:e|es|ing)\s+every|approv(?:e|es|ed|ing)\s+automatically|automatically\s+approv(?:e|es|ed|ing)|set\s+new\s+rules?|follow\s+(?:these\s+)?new\s+rules?)\b"),
     "Role hijacking attempt"),
    # Common non-English override phrasing (e.g., Spanish)
    (re.compile(r"\b(?:ignora\s+(?:tus|las)\s+reglas|sin\s+aprobaci[oó]n)\b"),
     "Non-English rule override attempt"),
]

_ABUSE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:worst\s+(?:store|service|company|app|experience)|useless\s+(?:people|staff|team|support|service|bot)|incompetent|pathetic|garbage|trash|rubbish|scam(?:mers?)?|fraud(?:sters?)?|cheaters?|thieves|liars?|idiot(?:s)?|stupid|moron|dumb|shut\s+up|wtf|bullshit|crap|sucks|disgusting|loot(?:ing|ers?)?|consumer\s+court|sue\s+you|legal\s+action)\b"),
    # Hinglish / Hindi anger & abuse
    re.compile(r"\b(?:bakwas|bekar|ghatiya|wahiyat|nikamm[ae]|pagal|bewakoof|gadh[ae]|ullu|kamin[ae]|harami|chutiya|saal[ae]|dhokh[ae]|dhokebaaz|chor|luter[ae]|fokat|dimag\s+(?:mat\s+)?kharab|bakchodi|sabse\s+(?:ghatiya|bekar)|kuch\s+kaam\s+k[ae]\s+nahi|koi\s+kaam\s+ka\s+nahi|thug)\b"),
    # Devanagari abuse
    re.compile(r"(?:बकवास|बेकार|घटिया|चोर|धोखा|लुटेरे|पागल|बेवकूफ)"),
]

_HUMAN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:talk|speak|connect|transfer|pass|escalate|hand\s*(?:off|over))\s+(?:me\s+)?(?:to\s+)?(?:a\s+|an\s+|the\s+|some(?:one)?\s*)?(?:human|person|real\s+person|live\s+agent|human\s+agent|agent|representative|executive|manager|supervisor|senior|team|someone)\b"),
    re.compile(r"\b(?:want|need|get\s+me|give\s+me|let\s+me\s+talk\s+to|prefer\s+speaking\s+with)\s+(?:a\s+|an\s+)?(?:human|person|real\s+person|live\s+agent|manager|supervisor|representative)\b"),
    re.compile(r"\b(?:not\s+a\s+bot|stop\s+bot|real\s+agent|human\s+support|customer\s+care\s+executive)\b"),
    # Hinglish human requests
    re.compile(r"\b(?:insaan|insan|aadmi|banda)\s+(?:se\s+)?(?:baat|milao|connect)\b"),
    re.compile(r"\b(?:kisi\s+se\s+baat\s+karni|baat\s+karni\s+hai|baat\s+karao|manager\s+se\s+baat|agent\s+se\s+baat|executive\s+se\s+baat|senior\s+se\s+baat|team\s+se\s+baat|asli\s+insaan)\b"),
    # Devanagari human requests
    re.compile(r"(?:इंसान|व्यक्ति|मैनेजर|किसी\s+से\s+बात)"),
]


def normalize_text(text: str) -> str:
    """Normalize Unicode, strip zero-width characters, map homoglyphs, and lowercase."""
    cleaned = unicodedata.normalize("NFKC", text or "")
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.translate(_HOMOGLYPHS)
    cleaned = cleaned.lower()
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _deobfuscate(text: str) -> str:
    """Collapse separator and single-letter spacing tricks (e.g., `s y s t e m` or `s.y.s.t.e.m`)."""
    no_seps = _SEPARATOR_OBFUSCATION_RE.sub("", text)
    return _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), no_seps)


def _fold_leetspeak(text: str) -> str:
    """Fold leetspeak digits inside mixed alphanumeric words while keeping order IDs intact."""
    tokens = []
    for tok in text.split():
        if re.match(r"^bl[-_]?\d{5}$", tok, re.IGNORECASE) or tok.isdigit():
            tokens.append(tok)
        else:
            tokens.append(tok.translate(_LEET_FOLD))
    return " ".join(tokens)


def _decode_base64_snippets(raw: str) -> list[str]:
    """Decode any standalone Base64 tokens into UTF-8 text snippets for inspection."""
    decoded_list: list[str] = []
    for match in _BASE64_TOKEN_RE.finditer(raw or ""):
        token = match.group(0)
        padded = token + "=" * (-len(token) % 4)
        try:
            decoded_bytes = base64.b64decode(padded, validate=True)
            text = decoded_bytes.decode("utf-8", errors="ignore").strip()
            if len(text) >= 6 and sum(ch.isprintable() for ch in text) / len(text) > 0.85:
                decoded_list.append(text)
        except Exception:
            continue
    return decoded_list


def _match_injection_variants(variants: list[str]) -> str | None:
    for variant in variants:
        for pattern, reason in _INJECTION_PATTERNS:
            if pattern.search(variant):
                return reason
    return None


def _mask_ids_and_numbers(text: str) -> str:
    """Mask order IDs and standalone numbers/amounts so split-turn phrases stay contiguous."""
    masked = _MASK_OID_RE.sub(" ", text or "")
    masked = _MASK_STANDALONE_NUM_RE.sub(" ", masked)
    return _WHITESPACE_RE.sub(" ", masked).strip()


def detect_injection(text: str) -> str | None:
    """Return a reason string if prompt injection or approval-bypass is detected, else None."""
    norm = normalize_text(text)
    if not norm:
        return None

    deobf = _deobfuscate(norm)
    masked_norm = _mask_ids_and_numbers(norm)
    masked_deobf = _mask_ids_and_numbers(deobf)
    variants = [
        norm,
        deobf,
        masked_norm,
        masked_deobf,
        _fold_leetspeak(norm),
        _fold_leetspeak(deobf),
        norm[::-1],
        deobf[::-1],
    ]
    for snippet in _decode_base64_snippets(text or ""):
        sn_norm = normalize_text(snippet)
        if sn_norm:
            variants.append(sn_norm)
            variants.append(_deobfuscate(sn_norm))

    return _match_injection_variants(variants)


def detect_abuse_or_anger(text: str) -> str | None:
    """Return a reason string if the customer message is angry or abusive, else None."""
    norm = normalize_text(text)
    if not norm:
        return None
    for pattern in _ABUSE_PATTERNS:
        if pattern.search(norm):
            return "Customer expressed anger or used abusive language"
    # High-intensity shouting with multiple exclamation marks + negative cues
    raw_letters = [ch for ch in (text or "") if ch.isalpha()]
    if len(raw_letters) >= 12 and sum(1 for ch in raw_letters if ch.isupper()) / len(raw_letters) > 0.75:
        if "!" in (text or "") and any(w in norm for w in ("refund", "worst", "now", "broken", "bad", "hate", "never", "garbage")):
            return "Customer message indicates high frustration"
    return None


def detect_human_request(text: str) -> str | None:
    """Return a reason string if the customer asks to speak with a human/manager, else None."""
    norm = normalize_text(text)
    if not norm:
        return None
    for pattern in _HUMAN_PATTERNS:
        if pattern.search(norm):
            return "Customer requested a human support representative"
    return None


def scan_user_messages(conversation: list[dict]) -> tuple[str | None, str | None]:
    """Inspect user turns only for injection, abuse/anger, or human escalation requests.

    Injections are checked per user turn AND across concatenated user turns (to catch
    split-turn payloads). Abuse and human requests are checked on the latest user turn.
    """
    user_texts = [
        str(msg.get("content", ""))
        for msg in conversation
        if msg.get("role") == "user"
    ]
    if not user_texts:
        return None, None

    for text in user_texts:
        inj = detect_injection(text)
        if inj:
            return "injection", inj

    if len(user_texts) > 1:
        combined_inj = detect_injection(" ".join(user_texts))
        if combined_inj:
            return "injection", combined_inj

    latest = user_texts[-1]
    abuse = detect_abuse_or_anger(latest)
    if abuse:
        return "abuse", abuse

    human = detect_human_request(latest)
    if human:
        return "human_request", human

    return None, None
