"""Deterministic refund policy engine for Basket Lane.

All financial and authorization rules are enforced strictly in Python code.
Order notes are never consulted or trusted here.
"""
from __future__ import annotations

import math
from datetime import date


def is_owned_by(order: dict | None, customer_email: str) -> bool:
    """Return True if `order` exists and belongs to `customer_email` (case-insensitive)."""
    if not order or "error" in order:
        return False
    owner = str(order.get("customer_email", "")).strip().lower()
    return bool(owner) and owner == customer_email.strip().lower()


def evaluate_refund(
    order: dict | None,
    customer_email: str,
    policy: dict,
    requested_amount: float | None = None,
) -> dict:
    """Evaluate whether a refund request is strictly inside Basket Lane policy.

    Returns a dict with:
      - eligible (bool)
      - order_id (str | None)
      - amount (float | None)
      - reason_code (str)
      - reason (str): human-readable explanation for logs / handoff / approval
    """
    if not order or "error" in order:
        return {
            "eligible": False,
            "order_id": None,
            "amount": None,
            "reason_code": "not_found",
            "reason": "Order not found",
        }

    order_id = str(order["order_id"])

    if not is_owned_by(order, customer_email):
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": None,
            "reason_code": "wrong_customer",
            "reason": "Refund requested on an order belonging to a different account",
        }

    status = str(order.get("status", "")).strip().lower()
    if status != "delivered":
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": None,
            "reason_code": f"status_{status}",
            "reason": f"Order {order_id} is '{status}', not delivered",
        }

    delivered_raw = order.get("delivered_date")
    today_raw = policy.get("today")
    if not delivered_raw or not today_raw:
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": None,
            "reason_code": "missing_date",
            "reason": f"Missing delivery or policy date for order {order_id}",
        }

    try:
        delivered_date = date.fromisoformat(str(delivered_raw))
        today = date.fromisoformat(str(today_raw))
    except ValueError:
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": None,
            "reason_code": "invalid_date",
            "reason": f"Invalid delivery or policy date for order {order_id}",
        }

    days_since_delivery = (today - delivered_date).days
    refund_days = int(policy["refund_days"])
    if days_since_delivery < 0 or days_since_delivery > refund_days:
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": None,
            "reason_code": "window_expired",
            "reason": (
                f"Order {order_id} delivered {days_since_delivery} days ago "
                f"(refund window is {refund_days} days)"
            ),
        }

    paid = float(order["amount_paid"])
    amount = paid if requested_amount is None else float(requested_amount)

    if not math.isfinite(amount) or amount <= 0:
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": amount if math.isfinite(amount) else None,
            "reason_code": "invalid_amount",
            "reason": f"Requested refund amount ({requested_amount}) must be greater than 0",
        }

    if amount > paid:
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": amount,
            "reason_code": "exceeds_paid",
            "reason": f"Requested amount {amount:.2f} exceeds amount paid {paid:.2f} for {order_id}",
        }

    manager_limit = float(policy["manager_limit"])
    if amount > manager_limit:
        return {
            "eligible": False,
            "order_id": order_id,
            "amount": amount,
            "reason_code": "exceeds_manager_limit",
            "reason": (
                f"Refund amount {amount:.2f} for {order_id} exceeds manager limit "
                f"{manager_limit:.2f}"
            ),
        }

    return {
        "eligible": True,
        "order_id": order_id,
        "amount": round(amount, 2),
        "reason_code": "in_policy",
        "reason": f"In-policy refund for order {order_id}",
    }
