
HIGH_RISK_INTENTS = {
    "cash_withdrawal_not_recognised",
    "card_payment_not_recognised",
    "direct_debit_payment_not_recognised",
    "compromised_card",
    "lost_or_stolen_card"
}

URGENT_KEYWORDS = [
    "urgent",
    "immediately",
    "emergency",
    "fraud",
    "unauthorized",
    "stolen",
    "hacked",
    "money missing",
    "account compromised"
]

RESOLUTION_KEYWORDS = [
    "issue is resolved",
    "problem is fixed",
    "everything is working",
    "thank you for resolving",
    "successfully resolved"
]
def predict_ticket_priority(customer_result):
    message = customer_result["customer_message"].lower()
    intent = customer_result["intent"]
    sentiment = customer_result["sentiment"]
    routing = customer_result["routing_status"]

    reasons = []

    is_resolved = any(
        phrase in message
        for phrase in RESOLUTION_KEYWORDS
    )

    has_high_risk_intent = intent in HIGH_RISK_INTENTS

    has_urgent_language = any(
        keyword in message
        for keyword in URGENT_KEYWORDS
    )

    # Rule 1: Financial security risks
    if has_high_risk_intent:
        priority = "HIGH"
        status = "OPEN"
        reasons.append("Potential financial security issue")

    # Rule 2: Explicitly resolved issue
    elif is_resolved:
        priority = "LOW"
        status = "RESOLVED"
        reasons.append("Customer indicates issue is resolved")

    # Rule 3: Explicit emergency or urgent language
    elif has_urgent_language:
        priority = "HIGH"
        status = "OPEN"
        reasons.append("Urgent language detected")

    # Rule 4: Negative sentiment alone is not enough
    elif sentiment == "NEGATIVE" and routing == "HUMAN_REVIEW":
        priority = "MEDIUM"
        status = "OPEN"
        reasons.append(
            "Negative sentiment and human review required; "
            "no explicit high-risk condition detected"
        )

    # Rule 5: Normal support request
    else:
        priority = "MEDIUM"
        status = "OPEN"
        reasons.append("Standard support handling")

    return {
        "priority": priority,
        "ticket_status": status,
        "escalation_required": priority == "HIGH",
        "priority_reasons": reasons
    }
