# Acme Metrics Platform Handbook

Welcome to the Acme Metrics handbook. This document describes how billing,
refunds, rate limits and webhooks work on the platform.

## Billing

Invoices are generated on the first day of each calendar month and are due
fourteen days after issuance. Late invoices accrue interest at 1.5 percent
per month.

Payments are processed through Stripe. If a payment fails three times in a
row, the account is suspended until the card details are updated.

### Refunds

Refunds are issued to the original payment method within five business days.
A refund request submitted after sixty days from the charge date is
escalated to the finance team for manual review.

Partial refunds are supported. The platform never refunds usage-based
overages that fall below ten dollars.

| Plan | Monthly price | Included events | Overage per 10k events |
| --- | --- | --- | --- |
| Starter | 29 | 100,000 | 4 |
| Growth | 199 | 2,000,000 | 2 |
| Enterprise | Custom | Unlimited | Negotiated |

## Rate Limits

The public API allows 600 requests per minute per API key on the Growth plan.
Burst traffic above 100 requests per second is throttled with an HTTP 429
response and a Retry-After header.

Clients that repeatedly exceed the limit receive a temporary ban lasting
fifteen minutes. The ban is lifted automatically.

## Webhooks

Webhook deliveries are retried up to eight times over twenty four hours using
exponential backoff. A delivery that fails all retries is marked dead and can
be replayed from the dashboard for seventy two hours.

Every webhook payload is signed with an HMAC-SHA256 signature in the
X-Acme-Signature header. Reject any payload whose signature does not verify.

```python
import hmac, hashlib


def verify(payload: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)
```