"""Simple rule-based warning indicators (keyword dictionary)."""
import re

# category -> list of suspicious words / phrases
WARNING_KEYWORDS = {
    "Urgent wording": [
        "urgent", "immediately", "act now", "right away", "within 24 hours",
        "expires", "final notice", "last warning", "as soon as possible", "limited time",
    ],
    "Request for sensitive information": [
        "password", "pin code", "social security", "ssn", "credit card",
        "card number", "bank account", "cvv", "login details", "verify your identity",
    ],
    "Account threat": [
        "account suspended", "account locked", "account will be closed",
        "unusual activity", "suspicious activity", "security alert", "deactivated",
    ],
    "Too-good-to-be-true offer": [
        "you have won", "winner", "lottery", "prize", "free gift",
        "claim your reward", "inheritance", "million dollars", "congratulations",
    ],
    "Click-bait link request": [
        "click here", "click the link", "click below", "follow this link", "log in here",
    ],
}


class WarningChecker:
    """Looks for keywords from WARNING_KEYWORDS inside a message."""

    def __init__(self, keywords: dict = None):
        self.keywords = keywords or WARNING_KEYWORDS

    def check(self, text: str) -> dict:
        """Return {category: [matched keywords]} for categories that matched."""
        lowered = str(text).lower()
        found = {}
        for category, words in self.keywords.items():
            hits = [w for w in words if re.search(r"\b" + re.escape(w) + r"\b", lowered)]
            if hits:
                found[category] = hits
        if re.search(r"https?://|www\.", lowered):
            found.setdefault("Contains a link", ["link present - check the address carefully"])
        return found
