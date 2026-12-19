"""Deterministic templated generator for synthetic support tickets.

No API key needed: a seeded ``random.Random`` fills 30 hand-written templates
(5 per issue category) with fictional names, products and order IDs. Labels
are known by construction, so the dataset is exactly correct.

The generator deliberately emits *raw* data with realistic defects - exact and
near duplicates, HTML entities, odd whitespace, empty rows and a few rows with
invalid labels - so the cleaning and dedup stages have real work to do and
are tested on it.

Every row carries a ``template_id``; the splitter holds out whole templates for
val/test so evaluation measures generalisation to unseen phrasings rather than
memorised templates (see docs/DATA_CARD.md, "Leakage").
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

FIRST_NAMES = [
    "Ava", "Liam", "Priya", "Mateo", "Chen", "Fatima", "Noah", "Sofia", "Kwame", "Hana",
    "Lucas", "Amara", "Ethan", "Yuki", "Omar", "Elena", "Ravi", "Zoe", "Diego", "Ingrid",
]
LAST_NAMES = [
    "Patel", "Nguyen", "Okafor", "Silva", "Kowalski", "Haddad", "Larsen", "Moreau", "Tanaka",
    "Mensah", "Rossi", "Fischer", "Gupta", "Alvarez", "Brennan", "Ivanova", "Dubois", "Kim",
]
EMAIL_DOMAINS = ["example.com", "example.org", "example.net", "mail.test"]
PRODUCTS = [
    "Nimbus Pro headphones", "Aero 2 smartwatch", "CloudSync Premium", "Volt X charger",
    "Lumen desk lamp", "Orbit router", "PixelCam 4K", "Stride running shoes", "Brew Master kettle",
    "Atlas backpack", "Echo Mini speaker", "Zen yoga mat", "Photon e-reader", "Glide keyboard",
    "Family Plan subscription",
]

# (cue text, priority label). An empty cue means the default, "medium".
PRIORITY_CUES: list[tuple[str, str]] = [
    ("This is urgent, please fix it ASAP!", "urgent"),
    ("I need this resolved today, it's critical.", "urgent"),
    ("Please look into this soon.", "high"),
    ("This is quite important to me.", "high"),
    ("", "medium"),
    ("Would appreciate a reply this week.", "medium"),
    ("No rush, whenever you get a chance.", "low"),
    ("Not urgent at all.", "low"),
]

# (cue text, refund_requested). Includes a negated mention, which must be False.
REFUND_CUES: list[tuple[str, bool]] = [
    ("I'd like a refund.", True),
    ("Please refund me.", True),
    ("Can I get my money back?", True),
    ("", False),
    ("", False),
    ("I don't want a refund, just a fix.", False),
]


@dataclass(frozen=True)
class Template:
    template_id: str
    category: str
    text: str
    refund_possible: bool = True

    @property
    def slots(self) -> set[str]:
        return {s for s in ("name", "email", "order_id", "product") if "{" + s + "}" in self.text}


TEMPLATES: list[Template] = [
    # --- billing
    Template("bil-01", "billing", "Hi, I was charged twice for my {product} this month. Order {order_id}. "
             "{priority} {refund} Thanks, {name} ({email})"),
    Template("bil-02", "billing", "{name} here. The invoice for order {order_id} shows the wrong amount "
             "for the {product}. {priority} {refund}"),
    Template("bil-03", "billing", "Why did my card get billed for {product} after I cancelled? {refund} "
             "{priority} You can reach me at {email}."),
    Template("bil-04", "billing", "Subject: billing question\n\nHello support,\nmy promo code was not "
             "applied to order {order_id} ({product}). {refund} {priority}\n\nRegards,\n{name}"),
    Template("bil-05", "billing", "pricing on the {product} changed without any notice?? {priority} "
             "{refund} -- {name}"),
    # --- shipping
    Template("shp-01", "shipping", "My {product} (order {order_id}) still hasn't arrived and it's been two "
             "weeks. {priority} {refund} {name}"),
    Template("shp-02", "shipping", "Hello, the tracking for {order_id} hasn't updated in 5 days. {priority} "
             "Contact: {email}"),
    Template("shp-03", "shipping", "I entered the wrong delivery address for order {order_id}, can you "
             "change it before it ships? {priority} Thanks, {name}"),
    Template("shp-04", "shipping", "Subject: late delivery\n\nThe {product} was supposed to arrive "
             "Monday. Still nothing. {refund} {priority}\n{name} / {email}"),
    Template("shp-05", "shipping", "courier says delivered but no {product} at my door. order "
             "{order_id}. {priority} {refund}"),
    # --- technical
    Template("tec-01", "technical", "My {product} keeps crashing when I open the settings screen. "
             "{priority} {refund} - {name}", refund_possible=True),
    Template("tec-02", "technical", "Hi team, I can't pair the {product} with my phone over Bluetooth. "
             "{priority} Reach me at {email}.", refund_possible=False),
    Template("tec-03", "technical", "Getting error code E-42 on the {product} after the latest firmware "
             "update. {priority} {refund}\n{name}"),
    Template("tec-04", "technical", "Subject: sync broken\n\n{product} stopped syncing yesterday. "
             "Reinstalled twice, no luck. {priority}\n\n{name}, {email}", refund_possible=False),
    Template("tec-05", "technical", "the {product} battery drains in an hour since I got it (order "
             "{order_id}). {refund} {priority}"),
    # --- account
    Template("acc-01", "account", "I can't log in to my account, the password reset email never "
             "arrives. {priority} My email is {email}. {name}", refund_possible=False),
    Template("acc-02", "account", "Please change the email on my account to {email}. {priority} "
             "Thanks, {name}", refund_possible=False),
    Template("acc-03", "account", "Hi, I want to delete my account and all my data. {priority} {name}",
             refund_possible=False),
    Template("acc-04", "account", "Subject: locked out\n\nLost my phone so I can't do two-factor "
             "login. {priority}\n{name}\n{email}", refund_possible=False),
    Template("acc-05", "account", "my account got locked after I updated my {product} payment details? "
             "{priority} {refund}"),
    # --- returns
    Template("ret-01", "returns", "I'd like to return the {product} from order {order_id}, it doesn't "
             "fit. {refund} {priority} {name}"),
    Template("ret-02", "returns", "Hello, can you send me a return label for order {order_id}? "
             "{priority} {email}", refund_possible=False),
    Template("ret-03", "returns", "Subject: wrong item\n\nI ordered the {product} but received something "
             "else (order {order_id}). {refund} {priority}\n\nBest,\n{name}"),
    Template("ret-04", "returns", "I sent back the {product} three weeks ago. What's the status of my "
             "return? {priority} {refund} {name}, {email}"),
    Template("ret-05", "returns", "is the {product} still within the return window? bought it last "
             "month. {priority}", refund_possible=False),
    # --- other
    Template("oth-01", "other", "Just wanted to say the {product} is fantastic, great job! {name}",
             refund_possible=False),
    Template("oth-02", "other", "Hi, do you offer bulk discounts for businesses buying the {product}? "
             "{priority} {name}, {email}", refund_possible=False),
    Template("oth-03", "other", "Subject: partnership\n\nWe'd love to feature your products in our "
             "store. {priority}\n\n{name}\n{email}", refund_possible=False),
    Template("oth-04", "other", "What warranty comes with the {product}? {priority}",
             refund_possible=False),
    Template("oth-05", "other", "Is your support line open on public holidays? {priority} - {name}",
             refund_possible=False),
]


def _render(template: Template, rng: random.Random) -> dict[str, Any]:
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    name = f"{first} {last}"
    email = f"{first}.{last}@{rng.choice(EMAIL_DOMAINS)}".lower()
    order_id = f"ORD-{rng.randint(100000, 999999)}"
    product = rng.choice(PRODUCTS)
    priority_cue, priority = rng.choice(PRIORITY_CUES)
    refund_cue, refund = rng.choice(REFUND_CUES) if template.refund_possible else ("", False)
    if "{refund}" not in template.text:
        refund_cue, refund = "", False
    if "{priority}" not in template.text:
        priority_cue, priority = "", "medium"

    text = template.text.format(
        name=name, email=email, order_id=order_id, product=product, priority=priority_cue, refund=refund_cue
    )
    # Tidy the gaps left by empty cues ("  " -> " ", " ." -> ".").
    text = "\n".join(" ".join(line.split()) for line in text.split("\n")).replace(" .", ".")
    slots = template.slots
    label = {
        "customer_name": name if "name" in slots else None,
        "order_id": order_id if "order_id" in slots else None,
        "product": product if "product" in slots else None,
        "issue_category": template.category,
        "priority": priority,
        "refund_requested": refund,
        "contact_email": email if "email" in slots else None,
    }
    return {"template_id": template.template_id, "text": text, "label": label, "source": "templated"}


def _corrupt(row: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Return a defective variant of ``row`` (to exercise cleaning/dedup)."""
    kind = rng.choice(["dup_exact", "dup_case_ws", "html", "empty", "bad_label", "nbsp"])
    out = {**row, "label": dict(row["label"]), "defect": kind}
    if kind == "dup_case_ws":
        out["text"] = "  " + row["text"].upper().replace(" ", "   ") + "  "
    elif kind == "html":
        out["text"] = row["text"].replace("'", "&#39;").replace(" - ", " &amp; ")
    elif kind == "empty":
        out["text"] = "   "
    elif kind == "bad_label":
        out["label"]["priority"] = "URGENT!!"
    elif kind == "nbsp":
        out["text"] = row["text"].replace(" ", "\u00a0", 3) + "\t"
    return out


def generate_raw(n_per_template: int = 20, seed: int = 13, defect_rate: float = 0.08) -> list[dict[str, Any]]:
    """Generate raw rows (with defects). Fully determined by the arguments."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for template in TEMPLATES:
        for _ in range(n_per_template):
            row = _render(template, rng)
            rows.append(row)
            if rng.random() < defect_rate:
                rows.append(_corrupt(row, rng))
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"raw-{i:05d}"
    return rows
