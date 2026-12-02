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


def gen_ledger(n, rng):
    out = []
    for _ in range(n):
        f, l = rng.choice(FIRST), rng.choice(LAST)
        y, mo, d = rng.choice([2023, 2024, 2025]), rng.randint(1, 12), rng.randint(1, 28)
        cents = rng.randint(1000, 999999)
        amt = cents / 100
        cat = rng.choice(list(CATS))
        item = rng.choice(CATS[cat])
        date_s = rng.choice([
            f"{MONTHS[mo-1]} {d}, {y}", f"{d} {MONTHS[mo-1][:3]} {y}", f"{mo:02d}/{d:02d}/{y}", f"{y}-{mo:02d}-{d:02d}"])
        amt_s = rng.choice([f"${amt:,.2f}", f"{amt:.2f} USD", f"{amt:.1f} dollars" if cents % 10 == 0 else f"${amt:.2f}"])
        name_s = rng.choice([f"{f} {l}", f"{l}, {f}", f"Mr./Ms. {f} {l}"])
        text = rng.choice([
            f"Paid {amt_s} to {name_s} on {date_s} for {item}.",
            f"{date_s}: {name_s} received {amt_s} ({item}).",
            f"Reimbursed {name_s} {amt_s} for {item}, dated {date_s}.",
        ])
        ans = f"{l.upper()}, {f} | {y}-{mo:02d}-{d:02d} | {amt:.2f} | {cat}"
        out.append({"input": text, "answer": ans})
    return out


def score_ledger(output: str, answer: str):
    exp = [x.strip() for x in answer.split("|")]
    line = next((ln for ln in output.strip().splitlines() if ln.count("|") >= 3), output.strip())
    got = [x.strip().strip("`") for x in line.split("|")]
    names = ["name (LAST, First)", "date (YYYY-MM-DD)", "amount (plain, 2 decimals)", "category"]
    if len(got) < 4:
        return 0.0, f"Output must be 4 fields separated by ' | '. Expected: {answer}"
    ok = [g == e for g, e in zip(got[:4], exp)]
    s = sum(ok) / 4
    if s == 1.0:
        return s, "Correct."
    wrong = [f"{names[i]} should be '{exp[i]}' but was '{got[i]}'" for i in range(4) if not ok[i]]
    return s, "Incorrect fields: " + "; ".join(wrong) + f". Expected full line: {answer}"


TASKS = {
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
