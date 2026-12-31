"""Direction family, harder levels (4/5).

Kit subtypes (train.jsonl): walk-from-home (direction / integer distance), facing+turns
(direction), two people from the school gate (relative direction / distance, kit only at d3).
Kit scaling: walk legs 3 -> 5 -> 6; turning steps 3 -> 4 -> 6; two-person 4+3 legs at d3.
Here: level 4 = walk 7 legs, turns 8, two people 5+4 legs; level 5 = walk 8-9 legs,
turns 10, two people 6+5 legs. Distances stay integer (Pythagorean or on an axis); direction
answers are on an axis or an exact diagonal, as in the kit.
"""
from __future__ import annotations

import math
import re

import common

FAMILY = "direction"
COMP = ["North", "East", "South", "West"]  # clockwise, 90 deg
VEC = {"North": (0, 1), "East": (1, 0), "South": (0, -1), "West": (-1, 0)}
EIGHT = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
LENS = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
DHINT = common.ANSWER_FORMAT_HINT["direction"]
IHINT = common.ANSWER_FORMAT_HINT["integer"]
START_PLACES = [("home", "home"), ("home", "home"), ("home", "home"), ("the bus stop", "the bus stop"),
                ("the park gate", "the park gate")]
PAIR_PLACES = ["the school gate", "the school gate", "the school gate", "the temple", "the library"]


def octant(dx, dy):
    """Exact 8-point direction of (dx, dy), or None if not on an axis / diagonal or zero."""
    if dx == 0 and dy == 0:
        return None
    if dx == 0:
        return "North" if dy > 0 else "South"
    if dy == 0:
        return "East" if dx > 0 else "West"
    if abs(dx) != abs(dy):
        return None
    return ("North" if dy > 0 else "South") + "-" + ("East" if dx > 0 else "West")


def isqrt_exact(n):
    r = math.isqrt(n)
    return r if r * r == n else None


def fmt_pos(x, y):
    return f"({x}, {y})"


def neg(v):
    return f"({v})" if v < 0 else str(v)


def random_walk(rng, legs):
    start = rng.choice(COMP)
    turns, lens = [], []
    for i in range(legs):
        lens.append(rng.choice(LENS))
        if i:
            turns.append(rng.choices(["right", "left", "around"], [10, 10, 1])[0])
    return start, turns, lens


def run_walk(start, turns, lens):
    """Return list of (facing, pos) after each leg."""
    f = COMP.index(start)
    x = y = 0
    out = []
    for i, L in enumerate(lens):
        if i:
            t = turns[i - 1]
            f = (f + {"right": 1, "left": -1, "around": 2}[t]) % 4
        dx, dy = VEC[COMP[f]]
        x, y = x + dx * L, y + dy * L
        out.append((COMP[f], (x, y)))
    return out


def walk_text(name, start, turns, lens, from_place=None):
    s = []
    if from_place:
        s.append(f"{name} starts from {from_place} and walks {lens[0]} km towards the {start}.")
    else:
        s.append(f"{name} walks {lens[0]} km towards the {start}.")
    for t, L in zip(turns, lens[1:]):
        s.append(f"Then {name} turns {t} and walks {L} km.")
    return " ".join(s)


def walk_steps(start, turns, lens):
    tr = run_walk(start, turns, lens)
    lines = [f"Walk {lens[0]} km {start}: position {fmt_pos(*tr[0][1])}."]
    for i in range(1, len(lens)):
        t = turns[i - 1]
        tw = "Turn around" if t == "around" else f"Turn {t}"
        lines.append(f"{tw}, now facing {tr[i][0]}; walk {lens[i]} km: position {fmt_pos(*tr[i][1])}.")
    return lines, tr[-1][1]


def legs_for(level, rng):
    return 7 if level == 4 else rng.choice([8, 9])


def gen_walk(rng, level, want):
    name = common.pick_names(rng, 1)[0]
    place, _ = rng.choice(START_PLACES)
    for _ in range(400):
        start, turns, lens = random_walk(rng, legs_for(level, rng))
        tr = run_walk(start, turns, lens)
        x, y = tr[-1][1]
        if want == "direction":
            d = octant(x, y)
            if d is None:
                continue
            # prefer diagonals / not-trivially-axis answers a bit
            if "-" not in d and rng.random() < 0.35:
                continue
            ans = d
        else:
            if x == 0 and y == 0:
                continue
            dist = isqrt_exact(x * x + y * y)
            if dist is None or (x == 0 or y == 0) and rng.random() < 0.5:
                continue
            ans = dist
        break
    else:
        return None
    q = walk_text(name, start, turns, lens, place)
    lines, (x, y) = walk_steps(start, turns, lens)
    sol = [f"Place {place} at (0, 0) with North as +y and East as +x."] + lines
    if want == "direction":
        q += f" In which direction is {name}'s final position from {place}? {DHINT}"
        sol.append(f"Final position {fmt_pos(x, y)} relative to {place} (0, 0) points {ans}.")
        at = "direction"
    else:
        q += (f" What is the straight-line distance (in km) between {name}'s final position and "
              f"{place}? {IHINT}")
        parts = []
        if x:
            parts.append(f"{abs(x)} km {'East' if x > 0 else 'West'}")
        if y:
            parts.append(f"{abs(y)} km {'North' if y > 0 else 'South'}")
        sol.append("Net displacement: " + " and ".join(parts) + ".")
        sol.append(f"Distance = sqrt({abs(x)}^2 + {abs(y)}^2) = sqrt({x*x+y*y}) = {ans}.")
        at = "integer"
    sol.append(f"ANSWER: {ans}")
    meta = {"kind": "walk", "start": start, "turns": turns, "lens": lens, "q": want}
    return {"answer_type": at, "question": q, "answer": str(ans), "solution": "\n".join(sol),
            "meta": meta}


def gen_two(rng, level, want):
    a, b = common.pick_names(rng, 2)
    place = rng.choice(PAIR_PLACES)
    la, lb = (5, 4) if level == 4 else (6, 5)
    for _ in range(600):
        sa, ta, La = random_walk(rng, la)
        sb, tb, Lb = random_walk(rng, lb)
        pa = run_walk(sa, ta, La)[-1][1]
        pb = run_walk(sb, tb, Lb)[-1][1]
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        if want == "direction":
            ans = octant(dx, dy)
            if ans is None:
                continue
        else:
            if dx == 0 and dy == 0:
                continue
            ans = isqrt_exact(dx * dx + dy * dy)
            if ans is None or (dx == 0 or dy == 0) and rng.random() < 0.5:
                continue
        break
    else:
        return None
    q = (f"{a} and {b} both start from {place}. " + walk_text(a, sa, ta, La) + " "
         + walk_text(b, sb, tb, Lb))
    la_lines, pa = walk_steps(sa, ta, La)
    lb_lines, pb = walk_steps(sb, tb, Lb)
    sol = [f"Place {place} at (0, 0) with North as +y and East as +x.", f"{a}:"] + la_lines + \
          [f"{b}:"] + lb_lines
    sol.append(f"{b}'s position relative to {a}: ({neg(pb[0])} - {neg(pa[0])}, "
               f"{neg(pb[1])} - {neg(pa[1])}) = ({dx}, {dy}).")
    if want == "direction":
        q += f" At the end, in which direction is {b} from {a}? {DHINT}"
        sol.append(f"The offset ({dx}, {dy}) points {ans}.")
        at = "direction"
    else:
        q += f" What is the straight-line distance (in km) between {a} and {b} at the end? {IHINT}"
        sol.append(f"Distance = sqrt({abs(dx)}^2 + {abs(dy)}^2) = sqrt({dx*dx+dy*dy}) = {ans}.")
        at = "integer"
    sol.append(f"ANSWER: {ans}")
    meta = {"kind": "two", "a": [sa, ta, La], "b": [sb, tb, Lb], "q": want}
    return {"answer_type": at, "question": q, "answer": str(ans), "solution": "\n".join(sol),
            "meta": meta}


def gen_face(rng, level):
    name = common.pick_names(rng, 1)[0]
    k = 8 if level == 4 else 10
    start = rng.choice(EIGHT)
    f = EIGHT.index(start)
    q = [f"{name} is standing and facing {start}."]
    sol = ["Each 45 degrees moves one step around N, NE, E, SE, S, SW, W, NW (clockwise).",
           f"Start facing {start}."]
    for _ in range(k):
        deg = rng.choice([45, 90, 135, 180, 225, 270, 315] if level == 5 else
                         [45, 90, 135, 180, 225, 270])
        cw = rng.random() < 0.5
        dirw = "clockwise" if cw else "anticlockwise"
        f = (f + (deg // 45) * (1 if cw else -1)) % 8
        q.append(f"{name} turns {deg} degrees {dirw}.")
        sol.append(f"Turn {deg} degrees {dirw}: now facing {EIGHT[f]}.")
    ans = EIGHT[f]
    q.append(f"Which direction is {name} facing now? {DHINT}")
    sol.append(f"ANSWER: {ans}")
    return {"answer_type": "direction", "question": " ".join(q), "answer": ans,
            "solution": "\n".join(sol), "meta": {"kind": "face"}}


def generate(rng, level):
    # kit proportions (all levels): walk ~66%, facing ~24%, two-person ~10% (d3: 49/24/27).
    # harder split leans on the d3 mix: walk 45%, two people 30%, facing 25%.
    r = rng.random()
    if r < 0.45:
        return gen_walk(rng, level, rng.choice(["direction", "integer"]))
    if r < 0.75:
        return gen_two(rng, level, rng.choice(["direction", "direction", "integer"]))
    return gen_face(rng, level)


# ---------------- independent verification: re-parse the question text ----------------
_TURN = {"right": 90, "left": -90, "around": 180}


def _simulate(sentences, who):
    ang = None
    x = y = 0.0
    for s in sentences:
        m = re.match(rf"(?:Then )?{who} (?:starts from [^.]*? and )?walks (\d+) km towards the (\w+)", s)
        if m:
            ang = {"North": 0, "East": 90, "South": 180, "West": 270}[m.group(2)]
            L = int(m.group(1))
        else:
            m = re.match(rf"Then {who} turns (right|left|around) and walks (\d+) km", s)
            if not m:
                continue
            ang = (ang + _TURN[m.group(1)]) % 360
            L = int(m.group(2))
        x += L * math.sin(math.radians(ang))
        y += L * math.cos(math.radians(ang))
    return round(x, 6), round(y, 6)


def _dir_of(dx, dy):
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    a = math.degrees(math.atan2(dx, dy)) % 360
    k = round(a / 45) % 8
    if abs(a - round(a / 45) * 45) > 1e-6:
        return None
    return EIGHT[k]


def verify(rec):
    q = rec["question"]
    body = q.rsplit("?", 1)[0]
    sents = [s.strip() for s in re.split(r"(?<=\.)\s+", body)]
    ans = rec["answer"]
    if "standing and facing" in q:
        m = re.match(r"(\w+) is standing and facing ([\w-]+)\.", q)
        who, f = m.group(1), EIGHT.index(m.group(2)) * 45
        for d, w in re.findall(rf"{who} turns (\d+) degrees (clockwise|anticlockwise)", q):
            f = (f + int(d) * (1 if w == "clockwise" else -1)) % 360
        return EIGHT[f // 45] == ans
    if "both start from" in q:
        m = re.match(r"(\w+) and (\w+) both start from", q)
        a, b = m.group(1), m.group(2)
        pa, pb = _simulate(sents, a), _simulate(sents, b)
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    else:
        who = re.match(r"(\w+) starts from", q).group(1)
        dx, dy = _simulate(sents, who)
    if rec["answer_type"] == "direction":
        return _dir_of(dx, dy) == ans
    d = math.hypot(dx, dy)
    return abs(d - round(d)) < 1e-9 and int(round(d)) == int(ans)
