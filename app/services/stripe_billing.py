import os
from datetime import datetime, timezone
from typing import Any

import stripe

from services.billing_store import ensure_profile, get_profile_by_customer_id, update_profile


def _init_stripe() -> None:
    secret = os.getenv("STRIPE_SECRET_KEY")
    if not secret:
        raise RuntimeError("STRIPE_SECRET_KEY is not set")
    stripe.api_key = secret


def create_checkout_session(session_id: str) -> stripe.checkout.Session:
    _init_stripe()

    price_id = os.getenv("STRIPE_PRICE_ID")
    if not price_id:
        raise RuntimeError("STRIPE_PRICE_ID is not set")

    success_url = os.getenv("STRIPE_SUCCESS_URL") or "http://localhost:8000/?checkout=success"
    cancel_url = os.getenv("STRIPE_CANCEL_URL") or "http://localhost:8000/pricing?checkout=cancel"

    profile = ensure_profile(session_id)

    params: dict[str, Any] = {
        "mode": "subscription",
        "line_items": [{"price": price_id, "quantity": 1}],
        "success_url": success_url,
        "cancel_url": cancel_url,
        "client_reference_id": session_id,
        "metadata": {"session_id": session_id},
        "allow_promotion_codes": True,
    }

    if profile.get("stripe_customer_id"):
        params["customer"] = profile["stripe_customer_id"]

    return stripe.checkout.Session.create(**params)


def create_billing_portal_session(session_id: str) -> stripe.billing_portal.Session:
    _init_stripe()
    return_url = os.getenv("STRIPE_PORTAL_RETURN_URL") or "http://localhost:8000/"

    profile = ensure_profile(session_id)
    customer_id = profile.get("stripe_customer_id")
    if not customer_id:
        raise RuntimeError("No Stripe customer found for this session")

    return stripe.billing_portal.Session.create(customer=customer_id, return_url=return_url)


def _subscription_renewal_at(subscription: Any) -> datetime | None:
    ts = None
    try:
        ts = subscription.get("current_period_end")
    except Exception:
        ts = getattr(subscription, "current_period_end", None)
    if not ts:
        return None
    return datetime.fromtimestamp(int(ts), tz=timezone.utc)


def handle_webhook_event(event: stripe.Event) -> None:
    etype = event["type"]

    if etype == "checkout.session.completed":
        session = event["data"]["object"]
        session_id = (session.get("metadata") or {}).get("session_id") or session.get("client_reference_id")
        customer_id = session.get("customer")
        subscription_id = session.get("subscription")

        renewal_at = None
        if subscription_id:
            _init_stripe()
            sub = stripe.Subscription.retrieve(subscription_id)
            renewal_at = _subscription_renewal_at(sub)

        if session_id:
            kwargs: dict[str, Any] = {"plan": "pro", "plan_renewal_at": renewal_at}
            if customer_id:
                kwargs["stripe_customer_id"] = customer_id
            update_profile(session_id, **kwargs)
        return

    if etype in {"customer.subscription.created", "customer.subscription.updated"}:
        subscription = event["data"]["object"]
        customer_id = subscription.get("customer")
        if not customer_id:
            return

        profile = get_profile_by_customer_id(customer_id)
        session_id = profile.get("session_id") if profile else None
        status = subscription.get("status")
        renewal_at = _subscription_renewal_at(subscription)

        plan = "pro" if status in {"active", "trialing", "past_due"} else "free"
        if session_id:
            update_profile(session_id, plan=plan, stripe_customer_id=customer_id, plan_renewal_at=renewal_at)
        return

    if etype == "customer.subscription.deleted":
        subscription = event["data"]["object"]
        customer_id = subscription.get("customer")
        if not customer_id:
            return
        profile = get_profile_by_customer_id(customer_id)
        session_id = profile.get("session_id") if profile else None
        if session_id:
            update_profile(
                session_id,
                plan="free",
                stripe_customer_id=customer_id,
                clear_plan_renewal_at=True,
            )
        return
