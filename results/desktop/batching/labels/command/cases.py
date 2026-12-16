"""Fresh messages for bounded finite-label decoding. No model or dependency required."""
import json

ROUTES = ["Account management", "Billing and refunds", "Delivery and tracking",
          "Product information", "Returns and exchanges", "Technical support"]
EXAMPLES = [
    ("Could you email me a VAT receipt for last month's payment?", 1),
    ("Which charger works with your compact camera?", 3),
    ("Tracking hasn't updated in a week. Where is my parcel?", 2),
    ("The app crashes as soon as I open it, even after reinstalling.", 5),
    ("Please close my account and remove my profile.", 0),
    ("These shoes don't fit. How do I exchange them for a larger size?", 4),
    ("I forgot my password and need a reset link.", 0),
    ("Does this laptop have two slots for memory?", 3),
    ("I chose express shipping. Will my order arrive tomorrow?", 2),
    ("My credit card statement shows two payments for one purchase.", 1),
    ("The shirt was a gift. Can I swap it without the original receipt?", 4),
    ("My printer displays error 19 after installing the latest update.", 5),
]
EDGE = [
    ("Please send a copy of my March invoice.", ["Invoice", "Invoice dispute", "Quote"], "Invoice"),
    ("The amount on my invoice is wrong. I want to challenge it.",
     ["Invoice dispute", "Quote", "Invoice"], "Invoice dispute"),
    ("The checkout says my credit card was declined. Can you help?",
     ["Card charged twice", "Card declined", "Delivery delay"], "Card declined"),
    ("There are two identical charges for one order on my bank statement.",
     ["Delivery delay", "Card declined", "Card charged twice"], "Card charged twice"),
]


def cases():
    # Vary where the correct answer appears. Each of six positions occurs twice.
    for i, (prompt, category) in enumerate(EXAMPLES):
        rotation = (category - (5*i % len(ROUTES))) % len(ROUTES)
        choices = ROUTES[rotation:] + ROUTES[:rotation]
        yield dict(id=f"route-{i+1:02}", prompt=prompt, choices=choices), ROUTES[category]
    for i, (prompt, choices, expected) in enumerate(EDGE):
        yield dict(id=f"shared-{i+1:02}", prompt=prompt, choices=choices), expected


if __name__ == "__main__":
    for row, _ in cases():
        print(json.dumps(row, ensure_ascii=True, separators=(",", ":")))
