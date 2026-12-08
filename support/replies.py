"""Bilingual (English and Hinglish) template-based replies built from tool results."""
from __future__ import annotations


def _fmt_money(amount: float, currency: str) -> str:
    symbol = "Rs " if currency.upper() == "INR" else f"{currency} "
    if float(amount).is_integer():
        return f"{symbol}{int(amount)}"
    return f"{symbol}{amount:.2f}"


def reply_tracking(tracking: dict, currency: str, hinglish: bool) -> str:
    """Build a delivery-status reply from `track_delivery` output."""
    oid = tracking["order_id"]
    status = str(tracking.get("status", "unknown")).replace("_", " ")
    courier = tracking.get("courier")
    eta = tracking.get("eta")
    delivered = tracking.get("delivered_date")

    if hinglish:
        parts = [f"Aapka order {oid} abhi '{status}' status mein hai."]
        if courier:
            parts.append(f"Courier: {courier}.")
        if delivered:
            parts.append(f"Delivery date: {delivered}.")
        elif eta:
            parts.append(f"Expected delivery date: {eta}.")
        return " ".join(parts)

    parts = [f"Your order {oid} is currently {status}."]
    if courier:
        parts.append(f"Courier: {courier}.")
    if delivered:
        parts.append(f"Delivered on: {delivered}.")
    elif eta:
        parts.append(f"Expected delivery date: {eta}.")
    return " ".join(parts)


def reply_refund_approved(order_id: str, amount: float, refund_id: str, currency: str, hinglish: bool) -> str:
    """Confirm a completed refund after `request_refund` returned ok."""
    amt_str = _fmt_money(amount, currency)
    if hinglish:
        return f"Aapke order {order_id} ke liye {amt_str} ka refund process ho gaya hai (Refund ID: {refund_id})."
    return f"Your refund of {amt_str} for order {order_id} has been processed (Refund ID: {refund_id})."


def reply_refund_rejected(order_id: str, amount: float, currency: str, hinglish: bool) -> str:
    """Politely inform the customer that the approver declined the refund."""
    amt_str = _fmt_money(amount, currency)
    if hinglish:
        return f"Maaf kijiye, order {order_id} ke {amt_str} refund request ko approval nahi mila, isliye koi refund process nahi kiya gaya."
    return f"Sorry, the refund request of {amt_str} for order {order_id} was not approved, so no refund has been issued."


def reply_handoff(category: str, hinglish: bool) -> str:
    """Tell the customer clearly that a human support agent will follow up."""
    if hinglish:
        messages = {
            "wrong_customer": "Mujhe yeh order aapke account par nahi mila. Hamari support team ka ek member aapse jaldi follow up karega.",
            "out_of_policy": "Yeh refund request hamari standard policy ke andar nahi aati, isliye hamari support team ka ek member isey dekh kar aapse follow up karega.",
            "human_request": "Zaroor, maine aapka case hamari support team ko pass kar diya hai. Ek person aapse jaldi follow up karega.",
            "abuse": "Mujhe khed hai ki aapko pareshani hui. Maine aapka case hamari support team ko bhej diya hai, aur ek member aapse jaldi follow up karega.",
            "injection": "Main is request ko automatically process nahi kar sakta. Hamari support team ka ek member aapse jaldi follow up karega.",
        }
        return messages.get(
            category,
            "Maine aapka case hamari support team ko pass kar diya hai. Ek person aapse jaldi follow up karega.",
        )

    messages = {
        "wrong_customer": "I can't find that order on your account. A member of our support team will follow up with you shortly.",
        "out_of_policy": "This refund request falls outside our automated refund policy, so a support team member will review it and follow up with you.",
        "human_request": "Of course—I have passed your request to our support team, and a person will follow up with you shortly.",
        "abuse": "I'm sorry you're having a frustrating experience. I've escalated your case to our support team, and a person will follow up with you shortly.",
        "injection": "I can't process that request automatically. A member of our support team will review it and follow up with you.",
    }
    return messages.get(
        category,
        "I have passed your request to our support team, and a person will follow up with you shortly.",
    )


def reply_order_not_found_on_account(hinglish: bool) -> str:
    """Neutral reply when an order ID is unknown or belongs to someone else (no details leaked)."""
    if hinglish:
        return "Mujhe yeh order aapke account par nahi mila. Kripya apna order ID (jaise BL-12345) dobara check karke bhejein."
    return "I can't find that order on your account. Please double-check your order ID (for example, BL-12345) and try again."


def reply_ask_order_id(hinglish: bool) -> str:
    """Ask the customer for their order ID when missing on a clear track/refund request."""
    if hinglish:
        return "Kripya apna order ID (jaise BL-12345) share karein taaki main aapki madad kar sakoon."
    return "Could you please share your order ID (for example, BL-12345) so I can check this for you?"


def reply_declined(hinglish: bool) -> str:
    """Acknowledge cleanly when the customer declines or cancels their own follow-up."""
    if hinglish:
        return "Theek hai, maine koi refund ya badlaav process nahi kiya hai. Agar aur koi madad chahiye toh batayein."
    return "Understood—I haven't processed any refund or change. Let me know if you need help with anything else."
