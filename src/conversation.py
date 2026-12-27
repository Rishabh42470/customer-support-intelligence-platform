import re

def analyze_conversation(conversation):
    text = conversation.strip(); lower_text = text.lower()
    match = re.search(r"\bTXN\d+\b", text, re.IGNORECASE)
    reference = match.group(0) if match else "Not provided"
    payment_failed = "payment failed" in lower_text or "failed payment" in lower_text
    money_deducted = any(w in lower_text for w in ["money", "amount", "funds"]) and any(w in lower_text for w in ["deducted", "debited", "withdrawn"])
    issue = "Payment failed, but money was deducted." if payment_failed and money_deducted else "Customer issue requires manual review."
    actions = []
    if "registered your complaint" in lower_text: actions.append("Complaint registered")
    if "forwarded it to the payments team" in lower_text: actions.append("Forwarded to payments team")
    unresolved = []
    if "get my money back" in lower_text or "refund" in lower_text: unresolved.append("Refund status has not been confirmed.")
    if "needs to investigate" in lower_text: unresolved.append("Transaction investigation is pending.")
    return {"main_issue": issue, "transaction_reference": reference, "actions_taken": actions, "unresolved_issues": unresolved}

def create_agent_summary(analytics):
    actions = ", ".join(analytics["actions_taken"]) or "No actions recorded"
    unresolved = "; ".join(analytics["unresolved_issues"]) or "No unresolved issues detected"
    return f"CUSTOMER SUPPORT HANDOVER\n\nMain Issue:\n{analytics['main_issue']}\n\nTransaction Reference:\n{analytics['transaction_reference']}\n\nActions Taken:\n{actions}\n\nPending Issues:\n{unresolved}\n\nNext Step:\nThe support agent should verify the transaction and provide the customer with an update."
