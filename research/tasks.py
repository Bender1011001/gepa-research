"""Synthetic hidden-rule tasks with deterministic graders.

Each task: generate(n, rng) -> list[dict(input, answer)], score(output, answer) -> (score, feedback).
The seed prompt only vaguely describes the task, so GEPA must induce the hidden rules from feedback.
"""

import random
import re

# ---------------------------------------------------------------- Task A: triage
TOPICS = {
    "BILLING": ["I was charged twice for my order", "my invoice shows the wrong price", "I want a refund for the subscription",
                "why did the price go up on my last bill", "there is an unknown charge on my card"],
    "SHIPPING": ["my package has not arrived", "the tracking number does not work", "delivery was left at the wrong address",
                 "the courier says the parcel is lost", "my delivery is three days late"],
    "ACCOUNT": ["I cannot reset my password", "I need to change the email on my profile", "my login keeps failing",
                "please delete my account", "two-factor codes are not reaching me"],
    "TECH": ["the app crashes when I open settings", "I get error 500 on checkout", "the page freezes after login",
             "there is a bug in the search filter", "the export button does nothing"],
}
OPENERS = ["", "Hi, ", "Hello, ", "Hey team, ", "Good morning. "]
PREMIUM = ["", "", "", " I am a premium member."]
URGENCY = ["", "", "", " Please fix this today.", " I need this asap.", " Handle it immediately."]


def triage_label(text: str) -> tuple[str, str]:
    t = text.lower()
    # precedence: refund anywhere -> BILLING
    if "refund" in t or "charge" in t or "invoice" in t or "price" in t or "bill" in t:
        label = "BILLING"
    elif "package" in t or "tracking" in t or "delivery" in t or "parcel" in t or "courier" in t:
        label = "SHIPPING"
    elif "password" in t or "email" in t or "login" in t or "account" in t or "two-factor" in t:
        label = "ACCOUNT"
    elif "crash" in t or "error" in t or "freez" in t or "bug" in t or "button" in t:
        label = "TECH"
    else:
        label = "OTHER"
    high = "!" in text or any(w in t for w in ["today", "asap", "immediately", "premium"])
    low = (t.startswith("hi") or t.startswith("hello")) and not high
    prio = "HIGH" if high else ("LOW" if low else "NORMAL")
    return label, prio


def gen_triage(n, rng):
    out = []
    for _ in range(n):
        topic = rng.choice(list(TOPICS))
        body = rng.choice(TOPICS[topic])
        if rng.random() < 0.2:  # mixed topic: shipping + refund -> billing
            body = rng.choice(TOPICS["SHIPPING"]) + ", so I want a refund"
        if rng.random() < 0.1:
            body = rng.choice(["I love your product", "can you recommend a gift", "what are your opening hours"])
        text = rng.choice(OPENERS) + body + ("!" if rng.random() < 0.2 else ".") + rng.choice(PREMIUM) + rng.choice(URGENCY)
        label, prio = triage_label(text)
        out.append({"input": text, "answer": f"{label}/{prio}"})
    return out


def score_triage(output: str, answer: str):
    m = re.search(r"\b(BILLING|SHIPPING|ACCOUNT|TECH|OTHER)\s*/\s*(HIGH|NORMAL|LOW)\b", output.upper())
    exp_l, exp_p = answer.split("/")
    if not m:
        return 0.0, f"Output not in required LABEL/PRIORITY format. Expected: {answer}"
    got_l, got_p = m.group(1), m.group(2)
    s = 0.5 * (got_l == exp_l) + 0.5 * (got_p == exp_p)
    if s == 1.0:
        return s, f"Correct ({answer})."
    parts = []
    if got_l != exp_l:
        parts.append(f"label should be {exp_l}, not {got_l}")
    if got_p != exp_p:
        parts.append(f"priority should be {exp_p}, not {got_p}")
    return s, "Incorrect: " + "; ".join(parts) + f". Expected: {answer}"


# ---------------------------------------------------------------- Task B: ledger normalization
FIRST = ["John", "Maria", "Wei", "Aisha", "Pedro", "Olga", "Kenji", "Fatima", "Liam", "Sofia"]
LAST = ["Smith", "Garcia", "Chen", "Khan", "Silva", "Ivanova", "Tanaka", "Haddad", "Murphy", "Rossi"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
CATS = {
    "CREATIVE": ["logo design", "illustrations", "a brochure layout", "photography"],
    "SERVICES": ["consulting", "legal advice", "tax preparation", "an audit"],
    "HARDWARE": ["a laptop", "two monitors", "a docking station", "keyboards"],
    "TRAVEL": ["flights", "a hotel stay", "train tickets", "a rental car"],
}


LAST_PARTICLE = ["van der Berg", "de la Cruz", "O'Neil", "von Hahn", "di Marco"]
OFFICES_EU = ["Berlin", "Paris", "Madrid", "Milan"]  # hidden rule: slash dates from EU offices are DD/MM/YYYY
OFFICES_US = ["Austin", "Denver", "Boston"]
FX = {"EUR": 1.10, "GBP": 1.25}  # hidden rule: convert to USD at these fixed rates


def gen_ledger(n, rng):
    """Payment-record normalization with several hidden rules the seed prompt does not mention:
    surname particles kept and uppercased; EU-office slash dates are day-first; EUR/GBP converted to USD at fixed
    rates; refunds are negative; HARDWARE >= 2500 USD is CAPEX; audits are COMPLIANCE."""
    out = []
    for _ in range(n):
        f = rng.choice(FIRST)
        l = rng.choice(LAST + LAST_PARTICLE) if rng.random() < 0.3 else rng.choice(LAST)
        y, mo, d = rng.choice([2023, 2024, 2025]), rng.randint(1, 12), rng.randint(1, 28)
        eu = rng.random() < 0.4
        office = rng.choice(OFFICES_EU if eu else OFFICES_US)
        cents = rng.randint(1000, 600000)
        cur = rng.choice(["USD", "USD", "EUR", "GBP"])
        amt = cents / 100
        usd = round(amt * FX.get(cur, 1.0) + 1e-9, 2)
        cat = rng.choice(list(CATS))
        item = rng.choice(CATS[cat])
        if cat == "HARDWARE" and usd >= 2500:
            cat = "CAPEX"
        if item == "an audit":
            cat = "COMPLIANCE"
        refund = rng.random() < 0.15
        if eu:
            slash = f"{d:02d}/{mo:02d}/{y}"
        else:
            slash = f"{mo:02d}/{d:02d}/{y}"
        date_s = rng.choice([f"{MONTHS[mo-1]} {d}, {y}", f"{d} {MONTHS[mo-1][:3]} {y}", slash, slash])
        if cur == "USD":
            amt_s = rng.choice([f"${amt:,.2f}", f"{amt:.2f} USD"])
        elif cur == "EUR":
            amt_s = rng.choice([f"€{amt:,.2f}", f"{amt:.2f} EUR"])
        else:
            amt_s = rng.choice([f"£{amt:,.2f}", f"{amt:.2f} GBP"])
        name_s = rng.choice([f"{f} {l}", f"{l}, {f}", f"Mr./Ms. {f} {l}"])
        if refund:
            text = f"[{office} office] Refund of {amt_s} received from {name_s} on {date_s} for {item}."
        else:
            text = rng.choice([
                f"[{office} office] Paid {amt_s} to {name_s} on {date_s} for {item}.",
                f"[{office} office] {date_s}: {name_s} received {amt_s} ({item}).",
                f"[{office} office] Reimbursed {name_s} {amt_s} for {item}, dated {date_s}.",
            ])
        signed = -usd if refund else usd
        ans = f"{l.upper()}, {f} | {y}-{mo:02d}-{d:02d} | {signed:.2f} | {cat}"
        out.append({"input": text, "answer": ans})
    return out


def score_ledger(output: str, answer: str):
    exp = [x.strip() for x in answer.split("|")]
    line = next((ln for ln in output.strip().splitlines() if ln.count("|") >= 3), output.strip())
    got = [x.strip().strip("`") for x in line.split("|")]
    names = ["name", "date", "amount", "category"]
    if len(got) < 4:
        return 0.0, f"Output must be 4 fields separated by ' | '. Expected: {answer}"
    ok = [g == e for g, e in zip(got[:4], exp)]
    s = sum(ok) / 4
    if s == 1.0:
        return s, "Correct."
    wrong = [f"{names[i]} should be '{exp[i]}' but was '{got[i]}'" for i in range(4) if not ok[i]]
    return s, "Incorrect fields: " + "; ".join(wrong) + f". Expected full line: {answer}"


# ---------------------------------------------------------------- Task C (held out): shipping quotes
ZONES = {"A": ["Canada", "Mexico"], "B": ["Germany", "France", "Spain", "UK"], "C": ["Japan", "Australia", "Brazil"]}
ZONE_RATE = {"DOMESTIC": (5.0, 1.0), "A": (12.0, 2.5), "B": (20.0, 4.0), "C": (28.0, 6.0)}  # base, per kg
US_CITIES = ["Ohio", "Texas", "Oregon", "Florida"]


def gen_shipping(n, rng):
    """Hidden rules: zone by destination country (US states are DOMESTIC); cost = base + per_kg * ceil(weight);
    express doubles the per-kg part only; fragile adds 7.50; members get free DOMESTIC shipping when the order value
    is >= 100; output 'ZONE | COST' with COST to 2 decimals."""
    import math
    out = []
    dests = [(z, c) for z, cs in ZONES.items() for c in cs] + [("DOMESTIC", s) for s in US_CITIES] * 2
    for _ in range(n):
        zone, dest = rng.choice(dests)
        w = round(rng.uniform(0.2, 9.8), 1)
        express = rng.random() < 0.35
        fragile = rng.random() < 0.3
        member = rng.random() < 0.35
        value = rng.choice([25, 60, 95, 100, 140, 250, 480])
        base, per = ZONE_RATE[zone]
        cost = base + per * math.ceil(w) * (2 if express else 1) + (7.5 if fragile else 0)
        if member and zone == "DOMESTIC" and value >= 100:
            cost = 0.0
        parts = [f"{w} kg parcel to {dest}", f"order value ${value}"]
        if express:
            parts.append(rng.choice(["express", "rush delivery", "next-day if possible"]))
        if fragile:
            parts.append(rng.choice(["contains glass", "fragile", "handle with care: ceramics"]))
        if member:
            parts.append(rng.choice(["customer is a Plus member", "Plus membership active"]))
        rng.shuffle(parts)
        out.append({"input": "; ".join(parts) + ".", "answer": f"{zone} | {cost:.2f}"})
    return out


def score_shipping(output: str, answer: str):
    exp_zone, exp_cost = [x.strip() for x in answer.split("|")]
    line = next((ln for ln in output.strip().splitlines() if "|" in ln), output.strip())
    got = [x.strip().strip("`$") for x in line.split("|")]
    if len(got) < 2:
        return 0.0, f"Output must be 'ZONE | COST'. Expected: {answer}"
    ok_z, ok_c = got[0].upper() == exp_zone, got[1] == exp_cost
    s = 0.5 * ok_z + 0.5 * ok_c
    if s == 1:
        return s, "Correct."
    wrong = []
    if not ok_z:
        wrong.append(f"zone should be {exp_zone}, not {got[0]}")
    if not ok_c:
        wrong.append(f"cost should be {exp_cost}, not {got[1]}")
    return s, "Incorrect: " + "; ".join(wrong) + f". Expected: {answer}"


TASKS = {
    "shipping": dict(gen=gen_shipping, score=score_shipping,
                     seed="Quote the shipping for this parcel."),
    "triage": dict(gen=gen_triage, score=score_triage,
                   seed="Read the customer support message and categorize it."),
    "ledger": dict(gen=gen_ledger, score=score_ledger,
                   seed="Extract the payment record from the text."),
}


def make_splits(task, seed=1234, n_train=30, n_val=40, n_test=120):
    rng = random.Random(seed)
    data = TASKS[task]["gen"](n_train + n_val + n_test, rng)
    for i, d in enumerate(data):
        d["id"] = i
    return data[:n_train], data[n_train:n_train + n_val], data[n_train + n_val:]
