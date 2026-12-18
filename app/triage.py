import json
import re
from app.support_common import STUB, generate

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def classify_ticket(text, prompt):
    request = prompt.replace("{ticket_text}", json.dumps(text))
    if STUB:
        rules = [
            ("refund", "money back|refund|reimbursement"),
            ("payment_failure", "payment|debited|deducted|debit|charged|card declined"),
            ("account", "log in|account|phone number|otp|address"),
            ("food_quality", "cold|stale|smell|hair|soggy|oily|undercooked|poor quality"),
            ("wrong_item", "wrong|different dish|missing|someone else"),
        ]
        label = next((k for k, pattern in rules if re.search(pattern, text.lower())), "delivery_delay")
        raw = json.dumps({"category": label})
    else:
        raw = generate(request, 32)
    try:
        result = json.loads(raw)
        if isinstance(result, dict) and set(result) == {"category"} and result["category"] in LABELS:
            return result["category"]
    except ValueError:
        pass
    return "INVALID"
