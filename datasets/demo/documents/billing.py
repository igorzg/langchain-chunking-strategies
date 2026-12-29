"""Billing helpers for the Acme Metrics platform."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

INVOICE_DUE_DAYS = 14
LATE_INTEREST_RATE = 0.015


@dataclass
class Invoice:
    """A single monthly invoice for one account."""

    account_id: str
    issued_on: date
    amount_cents: int
    paid: bool = False

    @property
    def due_on(self) -> date:
        """The date payment is expected."""
        return self.issued_on + timedelta(days=INVOICE_DUE_DAYS)

    def late_fee(self, settled_on: date) -> int:
        """Interest accrued when settlement happens after the due date."""
        days_late = (settled_on - self.due_on).days
        if days_late <= 0:
            return 0
        return int(self.amount_cents * LATE_INTEREST_RATE * days_late / 30)


class RefundPolicy:
    """Encodes the rules that govern refund requests."""

    MANUAL_REVIEW_DAYS = 60
    MINIMUM_OVERAGE_CENTS = 1000

    def __init__(self, finance_email: str) -> None:
        self.finance_email = finance_email

    def needs_manual_review(self, invoice: Invoice, requested_on: date) -> bool:
        """True when the request is too old for automatic handling."""
        age = (requested_on - invoice.issued_on).days
        return age > self.MANUAL_REVIEW_DAYS

    def is_refundable(self, amount_cents: int) -> bool:
        """False for amounts below the platform minimum."""
        return amount_cents >= self.MINIMUM_OVERAGE_CENTS


def format_invoice(invoice: Invoice) -> str:
    """Render an invoice as a single human readable line."""
    status = "paid" if invoice.paid else "open"
    return f"{invoice.account_id} {invoice.amount_cents}c {status} due {invoice.due_on}"