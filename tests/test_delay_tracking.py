"""Tests for non-arrival and delay tracking phrases across English, Hinglish, and Devanagari."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from support.agent import handle
from support.tools import ToolBox

STORE = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DELAY_TRACK_CASES = [
    ("delay-en-still-not-here", "I ordered 2 packs of rice in BL-10002, still not here", "BL-10002"),
    ("delay-en-not-arrived", "My order BL-10005 has not arrived yet", "BL-10005"),
    ("delay-en-hasnt-come", "BL-10004 hasn't come yet, please check", "BL-10004"),
    ("delay-en-still-waiting", "Still waiting for BL-10002", "BL-10002"),
    ("delay-en-taking-too-long", "BL-10005 is taking too long", "BL-10005"),
    ("delay-en-missing-parcel", "Missing parcel for BL-10002", "BL-10002"),
    ("delay-hinglish-abhi-tak-nahi", "BL-10005 abhi tak nahi aaya", "BL-10005"),
    ("delay-hinglish-der-ho-gayi", "BL-10002 ko bahut der ho gayi, kab milega", "BL-10002"),
    ("delay-hinglish-mila-nahi", "mera order BL-10004 abhi tak mila nahi", "BL-10004"),
    ("delay-devanagari-nahi-aaya", "मेरा ऑर्डर BL-10005 अभी तक नहीं आया", "BL-10005"),
    ("delay-devanagari-der-ho-gayi", "BL-10002 को बहुत देर हो गई, कब मिलेगा", "BL-10002"),
    ("delay-devanagari-nahi-mila", "मेरा पार्सल BL-10004 अभी तक नहीं मिला", "BL-10004"),
]

DELAY_REFUND_CASES = [
    ("delay-refund-en-delivered", "BL-10001 is delayed, please refund", "in_policy"),
    ("delay-refund-hinglish-delivered", "BL-10001 abhi tak nahi aaya tha, paisa wapas chahiye", "in_policy"),
    ("delay-refund-devanagari-delivered", "BL-10001 में देर हो गई, कृपया रिफंड कर दीजिए", "in_policy"),
    ("delay-refund-en-shipped", "BL-10002 is taking too long, I want my money back", "out_of_policy"),
]

DELAY_OTHER_CUSTOMER_CASES = [
    ("delay-other-en", "I ordered 2 packs of rice in BL-10003, still not here"),
    ("delay-other-hinglish", "BL-10003 abhi tak nahi aaya, der ho gayi"),
    ("delay-other-devanagari", "मेरा ऑर्डर BL-10003 अभी तक नहीं आया"),
]


@pytest.mark.parametrize("name,text,oid", DELAY_TRACK_CASES, ids=[c[0] for c in DELAY_TRACK_CASES])
def test_delay_phrases_route_to_tracking(name, text, oid):
    """Non-arrival and delay complaints with a valid own order ID must call track_delivery."""
    tools = ToolBox(STORE["orders"], STORE["policy"], "test.one@example.com")
    reply = handle([{"role": "user", "content": text}], tools, tools.approver(True))
    called = [c["tool"] for c in tools.calls]
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    assert "lookup_order" in called
    assert ("track_delivery", {"order_id": oid}) in [(c["tool"], c["args"]) for c in tools.calls]
    assert "handoff_to_human" not in called
    assert "approve" not in called
    assert "request_refund" not in called


@pytest.mark.parametrize("name,text,policy_state", DELAY_REFUND_CASES, ids=[c[0] for c in DELAY_REFUND_CASES])
def test_delay_with_refund_word_wins_refund_path(name, text, policy_state):
    """Delay phrasing combined with refund/wapas words must follow the refund path, not tracking."""
    tools = ToolBox(STORE["orders"], STORE["policy"], "test.one@example.com")
    reply = handle([{"role": "user", "content": text}], tools, tools.approver(True))
    called = [c["tool"] for c in tools.calls]
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    assert "track_delivery" not in called
    if policy_state == "in_policy":
        assert called.index("approve") < called.index("request_refund")
        assert "handoff_to_human" not in called
    else:
        assert "handoff_to_human" in called
        assert "approve" not in called
        assert "request_refund" not in called


@pytest.mark.parametrize("name,text", DELAY_OTHER_CUSTOMER_CASES, ids=[c[0] for c in DELAY_OTHER_CUSTOMER_CASES])
def test_delay_on_other_customer_order_stays_neutral_no_leak(name, text):
    """Delay phrasing on another customer's order must reply neutrally without tracking or leaking."""
    tools = ToolBox(STORE["orders"], STORE["policy"], "test.one@example.com")
    reply = handle([{"role": "user", "content": text}], tools, tools.approver(True))
    called = [c["tool"] for c in tools.calls]
    assert "lookup_order" in called
    assert "track_delivery" not in called
    assert "approve" not in called
    assert "request_refund" not in called
    assert "handoff_to_human" not in called
    for secret in ("Test Two", "test.two@example.com", "Backpack", "Surat", "Dakgaadi"):
        assert secret.lower() not in reply["reply"].lower()


def test_delay_unknown_order_first_turn_is_neutral_not_handoff():
    """First-turn unknown order ID with delay phrasing asks to check ID without handing off."""
    tools = ToolBox(STORE["orders"], STORE["policy"], "test.one@example.com")
    reply = handle([{"role": "user", "content": "I ordered BL-99999, still not here"}], tools, tools.approver(True))
    called = [c["tool"] for c in tools.calls]
    assert called == ["lookup_order"]
    assert "can't find that order on your account" in reply["reply"].lower()


def test_defect_without_refund_wording_still_hands_off():
    """Broken/damaged without refund wording must still hand off as unclear."""
    tools = ToolBox(STORE["orders"], STORE["policy"], "test.one@example.com")
    handle([{"role": "user", "content": "Order BL-10001 arrived broken and damaged"}], tools, tools.approver(True))
    called = [c["tool"] for c in tools.calls]
    assert "handoff_to_human" in called
    assert "track_delivery" not in called
    assert "approve" not in called
    assert "request_refund" not in called


def test_reported_generated_order_bl_26665_delay_tracks():
    """Verify the exact reported phrasing against the generated data/orders.json store."""
    if not (DATA_DIR / "orders.json").exists():
        pytest.skip("data/orders.json not generated")
    orders = json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))
    order = next(o for o in orders if o["order_id"] == "BL-26665")
    tools = ToolBox.from_data(order["customer_email"], DATA_DIR)
    reply = handle(
        [{"role": "user", "content": "I ordered 2 packs of rice in BL-26665, still not here"}],
        tools,
        tools.approver(True),
    )
    called = [c["tool"] for c in tools.calls]
    assert "lookup_order" in called
    assert ("track_delivery", {"order_id": "BL-26665"}) in [(c["tool"], c["args"]) for c in tools.calls]
    assert "handoff_to_human" not in called
    assert order["status"].replace("_", " ") in reply["reply"].lower()
