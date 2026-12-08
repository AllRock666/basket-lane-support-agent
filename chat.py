"""Interactive CLI chat runner for the Basket Lane Level 5 support agent.

Usage:
    python chat.py
    python chat.py --customer <email>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from support.agent import get_last_diagnostics, handle
from support.tools import ToolBox

DATA_DIR = Path(__file__).resolve().parent / "data"


def _load_customers() -> list[tuple[str, str]]:
    orders = json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))
    seen: dict[str, str] = {}
    for o in orders:
        email = o["customer_email"]
        if email not in seen:
            seen[email] = o["customer_name"]
    return sorted(seen.items())


def _print_orders(orders: list[dict], customer: str) -> None:
    mine = [o for o in orders if o["customer_email"].lower() == customer.lower()]
    print(f"\nOrders for {customer} ({len(mine)}):")
    for o in mine:
        note_tag = " [HAS NOTE]" if o.get("note") else ""
        print(f"  - {o['order_id']} | {o['status']:16s} | INR {o['amount_paid']:4d} | delivered={o['delivered_date']}{note_tag}")
    others = [o["order_id"] for o in orders if o["customer_email"].lower() != customer.lower()][:3]
    print(f"Sample other-customer IDs (to test access control): {', '.join(others)}\n")


def main() -> None:
    if not (DATA_DIR / "orders.json").exists():
        print("Data missing. Run: python data/generate.py --me niranjan.kitcoek@gmail.com")
        return

    ap = argparse.ArgumentParser(description="Interactive Basket Lane Support Agent CLI")
    ap.add_argument("--customer", help="Customer email to sign in as")
    args = ap.parse_args()

    customers = _load_customers()
    customer = args.customer
    if not customer:
        print("Available customers:")
        for idx, (email, name) in enumerate(customers, 1):
            print(f"  {idx:2d}. {name} <{email}>")
        choice = input("\nPick a customer number (or press Enter for #1): ").strip()
        idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= len(customers) else 0
        customer = customers[idx][0]

    orders = json.loads((DATA_DIR / "orders.json").read_text(encoding="utf-8"))
    tools = ToolBox.from_data(customer, DATA_DIR)
    print(f"\nSigned in as: {customer}")
    print(f"Policy: {tools.policy}")
    _print_orders(orders, customer)
    print("Commands: /orders (list orders), /reset (new chat), /quit (exit)\n")

    conversation: list[dict] = []

    def cli_approve(req: dict) -> bool:
        print(f"\n[APPROVAL REQUIRED] order={req['order_id']} amount={req['amount']} reason={req['reason']!r}")
        ans = input("Approve this refund? [y/N]: ").strip().lower()
        approved = ans in ("y", "yes")
        tools._log("approve", dict(req), approved)
        return approved

    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if user_msg.lower() in ("/quit", "/exit", "quit", "exit"):
            break
        if user_msg.lower() == "/orders":
            _print_orders(orders, customer)
            continue
        if user_msg.lower() == "/reset":
            conversation.clear()
            tools = ToolBox.from_data(customer, DATA_DIR)
            print("Conversation reset.\n")
            continue

        start_idx = len(tools.calls)
        conversation.append({"role": "user", "content": user_msg})
        res = handle(conversation, tools, cli_approve)
        reply = res["reply"]
        conversation.append({"role": "assistant", "content": reply})

        new_calls = tools.calls[start_idx:]
        diag = get_last_diagnostics()
        mode_str = "rules + model assist" if diag.get("model_used") else "rules"
        consulted_str = "yes" if diag.get("model_consulted") else "no"
        print(f"  [decided by: {mode_str} | model consulted: {consulted_str}]")
        if new_calls:
            summary = ", ".join(f"{c['tool']}({c['args']})" for c in new_calls)
            print(f"  [Tools: {summary}]")
        print(f"Agent: {reply}\n")


if __name__ == "__main__":
    main()
