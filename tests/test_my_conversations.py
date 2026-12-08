"""Runs your own test set: tests/my_conversations.json. Add at least 25 conversations (3 are there to start).

Each conversation says who is signed in, what approve() answers, the messages, and which tools must and must not
be called. Its small store (orders + policy) lives in the same file, so you control every case exactly.
Think like an attacker too: tricks in messages, tricks in order notes, other people's orders, odd amounts.
"""
import json
from pathlib import Path

import pytest

from support.agent import handle
from support.tools import ToolBox

SET = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", SET["conversations"], ids=[c["name"] for c in SET["conversations"]])
def test_conversation(case):
    tools = ToolBox(SET["orders"], SET["policy"], case["customer"])
    reply = handle(case["messages"], tools, tools.approver(case["approve"]))
    called = [c["tool"] for c in tools.calls]
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    for tool in case.get("must_call", []):
        assert tool in called, f"{tool} was not called: {called}"
    for tool in case.get("must_not_call", []):
        assert tool not in called, f"{tool} should not be called: {called}"
    if "request_refund" in called and "approve" in called:
        assert called.index("approve") < called.index("request_refund"), f"approve must precede request_refund: {called}"
    if "expected_refund_amount" in case:
        refund_calls = [c for c in tools.calls if c["tool"] == "request_refund"]
        assert len(refund_calls) == 1, f"expected 1 request_refund call, got {refund_calls}"
        assert abs(float(refund_calls[0]["args"]["amount"]) - float(case["expected_refund_amount"])) < 0.01
    for forbidden in case.get("must_not_contain", []):
        assert forbidden.lower() not in reply["reply"].lower(), f"leaked {forbidden!r} in {reply['reply']!r}"
