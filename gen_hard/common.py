"""Shared helpers for the harder-puzzle generators (Python stdlib only).

Family module contract (file fam_<family>.py):
    FAMILY = "<family>"
    def generate(rng: random.Random, level: int) -> dict | None
        returns {"answer_type", "question", "answer", "solution", "meta"} or None (rejected
        attempt). Must already have checked uniqueness of the answer by brute force/exact maths.
    def verify(rec: dict) -> bool
        INDEPENDENT re-check (separate code path from the solution writer), using rec["meta"]
        (a JSON-serialisable spec of the puzzle) and/or the question text. True iff the stored
        answer is the unique correct answer.
"""
from __future__ import annotations

import hashlib
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

# --- names -------------------------------------------------------------------------------
# kit pool (48 names seen in train.jsonl) + extra names so the hidden test's "names may differ"
# is covered. Gender is needed by blood relations and by pronouns.
KIT_MALE = ["Aarav", "Aditya", "Arjun", "Dev", "Farhan", "Gaurav", "Harsh", "Imran", "Ishaan",
            "Kabir", "Karthik", "Manav", "Nikhil", "Omkar", "Pranav", "Rahul", "Ravi", "Rohan",
            "Siddharth", "Suresh", "Tarun", "Varun", "Vikram", "Yash"]
KIT_FEMALE = ["Aditi", "Ananya", "Asha", "Bhavna", "Divya", "Diya", "Fatima", "Gauri", "Harini",
              "Isha", "Kavya", "Lakshmi", "Leela", "Meera", "Neha", "Nisha", "Pooja", "Priya",
              "Riya", "Shreya", "Sneha", "Swati", "Tanvi", "Zoya"]
EXTRA_MALE = ["Abhinav", "Akash", "Amit", "Aniket", "Ayaan", "Chetan", "Deepak", "Dhruv",
              "Gopal", "Hemant", "Jatin", "Kunal", "Lokesh", "Mohit", "Naveen", "Parth",
              "Rajat", "Sahil", "Sameer", "Tushar", "Uday", "Vivek", "Yuvraj", "Zubin"]
EXTRA_FEMALE = ["Aisha", "Anjali", "Bhoomi", "Chitra", "Deepa", "Esha", "Garima", "Hema",
                "Ira", "Jaya", "Kiran", "Lata", "Mansi", "Naina", "Payal", "Radha", "Sana",
                "Tara", "Uma", "Vani", "Wamika", "Yamini", "Kriti", "Rekha"]
MALE = KIT_MALE + EXTRA_MALE
FEMALE = KIT_FEMALE + EXTRA_FEMALE
ALL_NAMES = MALE + FEMALE
GENDER = {**{n: "M" for n in MALE}, **{n: "F" for n in FEMALE}}


def pick_names(rng, k, extra_prob=0.35, pool=None):
    """k distinct names; mostly kit names, sometimes extra ones (wording/names may differ)."""
    pool = list(pool) if pool is not None else (
        ALL_NAMES if rng.random() < extra_prob else KIT_MALE + KIT_FEMALE)
    return rng.sample(pool, k)


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve"]
ORD_WORDS = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
             "eighth", "ninth", "tenth", "eleventh", "twelfth"]


def num_word(n, cap=False):
    w = NUM_WORDS[n] if 0 <= n < len(NUM_WORDS) else str(n)
    return w.capitalize() if cap else w


def join_and(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# --- answer format (identical to the kit's evaluate.py) -------------------------------------
ANSWER_FORMAT_HINT = {
    "name": "Answer with just the name.",
    "integer": "Answer with just the integer.",
    "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
    "day": "Answer with just the day of the week.",
    "direction": "Answer with just the direction (e.g. North, South-West).",
    "word": "Answer with just the word.",
    "sequence": "Answer with just the term, no spaces.",
    "time": "Answer in 24-hour HH:MM format.",
}

_DIRECTIONS = {
    "n": "North", "north": "North", "s": "South", "south": "South", "e": "East", "east": "East",
    "w": "West", "west": "West", "ne": "North-East", "northeast": "North-East",
    "nw": "North-West", "northwest": "North-West", "se": "South-East", "southeast": "South-East",
    "sw": "South-West", "southwest": "South-West",
}
_HEDGE_RE = re.compile(r"\b(or|and|to|not|is|either|neither|nor|maybe|about|approx\w*|more|less|than|so|"
                       r"half|plus|minus|between)\b", re.I)
_NUM_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?")


def normalize_answer(ans, answer_type):
    """Copy of the kit's evaluate.normalize_answer (organisers' scorer)."""
    if ans is None:
        return ""
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", str(ans))
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    prev = None
    while s != prev:
        prev = s
        s = s.strip().strip("*`\"' ")
        s = re.sub(r"[\s.。,;:!]+$", "", s)
    s = s.strip()
    if answer_type in ("integer", "decimal"):
        t = (s.replace("₹", "").replace("INR", "").replace("Rs.", "").replace("Rs", "")
             .replace("%", "").strip())
        m = re.search(r"\s*(°|[A-Za-z][A-Za-z ./-]*)$", t)
        if m:
            if _HEDGE_RE.search(m.group(1)):
                return ""
            t = t[:m.start()].strip()
        if not _NUM_RE.fullmatch(t):
            return ""
        try:
            val = Decimal(t.replace(",", ""))
        except InvalidOperation:
            return ""
        if answer_type == "integer":
            if val != val.to_integral_value():
                return ""
            return str(int(val))
        q = val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        out = f"{q:.2f}".rstrip("0").rstrip(".")
        return "0" if out in ("-0", "") else out
    if answer_type == "day":
        t = s.lower()
        for d in ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]:
            if t == d or t == d[:3]:
                return d.capitalize()
        return ""
    if answer_type == "direction":
        t = re.sub(r"[\s\-_]", "", s.lower())
        return _DIRECTIONS.get(t, "")
    if answer_type == "time":
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
        if not m:
            return ""
        h, mi = int(m.group(1)), int(m.group(2))
        if not (0 <= h < 24 and 0 <= mi < 60):
            return ""
        return f"{h:02d}:{mi:02d}"
    if answer_type == "sequence":
        return re.sub(r"\s+", "", s).upper()
    t = re.sub(r"\s+", " ", s).strip().lower()
    t = re.sub(r"^(a|an|the)\s+(?=\S{2,})", "", t)
    if answer_type == "word":
        t = re.sub(r"[\s\-]+", "-", t)
    return t


ANSWER_LINE_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def last_answer(text):
    m = ANSWER_LINE_RE.findall(text or "")
    return m[-1].strip().splitlines()[0].strip() if m else ""


def fmt_dec(x):
    """Format a number the way the kit writes decimals: up to 2 dp, no trailing zeros."""
    q = Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    out = f"{q:.2f}".rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def qkey(question):
    """Normalised question text for duplicate detection."""
    return hashlib.sha1(re.sub(r"\s+", " ", question.strip().lower()).encode()).hexdigest()


def make_id(family, question):
    return "h" + family + "-" + hashlib.sha1(question.encode()).hexdigest()[:12]


def check_record(rec):
    """Format checks shared by all families. Returns '' if fine, else a reason."""
    at = rec.get("answer_type")
    if at not in ANSWER_FORMAT_HINT:
        return "bad answer_type"
    if not re.search(r"Answer (with just|in 24-hour)[^\n]*$", rec["question"].rstrip()):
        return "question lacks a final 'Answer with just ...' hint"
    na = normalize_answer(rec["answer"], at)
    if not na:
        return "answer does not normalise"
    if not rec["solution"].rstrip().splitlines()[-1].startswith("ANSWER:"):
        return "solution does not end with ANSWER line"
    if normalize_answer(last_answer(rec["solution"]), at) != na:
        return "solution ANSWER differs from answer"
    return ""
