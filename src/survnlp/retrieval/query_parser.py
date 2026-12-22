"""Natural-language request -> semantic text + metadata filters (SRS REQ-RET-01).

Rule-based and deterministic, so every interpretation can be shown back to the
operator as filter chips and audited. Handles:
  cameras   : "camera 3", "cam 03", "CAM-07", "cameras 2 and 5"
  time      : "yesterday", "today", "last night", "this morning/afternoon/evening",
              "last 24 hours", "last 3 days", "on 12 Nov", "on 2026-11-12",
              "after 10pm", "before 6am", "between 2pm and 4pm", "at night"
  score     : "score above 2", "anomaly score >= 1.5", "high score"
Ambiguities (REQ 4.10.2: the operator is asked to choose) are reported instead
of guessed: a bare "camera" with no number, or a clock time without am/pm.
Requests that cannot be processed (TBD-29): empty, over 500 characters, or with
no letters at all -> QueryError (HTTP 422).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta, timezone

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
FILLER = re.compile(r"^\s*(please\s+)?(show|find|search|get|give|list|retrieve|look\s+for)(\s+me)?(\s+(all|any|the))?"
                    r"(\s+(footage|clips?|events?|records?|evidence|alerts?|videos?)(\s+(of|with|showing|where))?)?\s*", re.I)
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
             "eleven": 11, "twelve": 12}


class QueryError(ValueError):
    pass


@dataclass
class ParsedQuery:
    text: str
    cameras: list[str] = field(default_factory=list)
    time_from: str | None = None
    time_to: str | None = None
    hour_from: int | None = None      # time-of-day window (may wrap past midnight)
    hour_to: int | None = None
    min_score: float | None = None
    interpreted: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    @property
    def has_filters(self) -> bool:
        return bool(self.cameras or self.time_from or self.time_to or self.hour_from is not None or self.min_score is not None)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clock(h: str, m: str | None, ap: str | None) -> tuple[int, bool]:
    hh = int(h)
    mm = int(m) if m else 0
    if ap:
        ap = ap.lower().replace(".", "")
        if ap.startswith("p") and hh < 12:
            hh += 12
        if ap.startswith("a") and hh == 12:
            hh = 0
        return hh * 60 + mm, False
    return hh * 60 + mm, hh <= 12 and m is None  # "at 5" is ambiguous; "17:30" is not


CLOCK = r"(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?"


def parse_query(q: str, now: datetime | None = None) -> ParsedQuery:
    if q is None or not q.strip():
        raise QueryError("The request is empty.")
    if len(q) > 500:
        raise QueryError("The request is longer than 500 characters.")
    if not re.search(r"[A-Za-z]", q):
        raise QueryError("The request contains no words that can be interpreted.")
    now = now or datetime.now(timezone.utc)
    s = " " + q.strip() + " "
    pq = ParsedQuery(text="")

    def cut(m):
        """Remove a matched filter phrase and the preposition that introduced it."""
        nonlocal s
        head = re.sub(r"\b(on|in|from|at|with|during|for|of|by)\s*$", "", s[:m.start()], flags=re.I)
        s = head + " " + s[m.end():]

    # ---- cameras
    for m in list(re.finditer(r"\b(?:cameras?|cams?)[\s-]*((?:\d{1,2}|[a-z]+)(?:\s*(?:,|and|&|or)\s*(?:\d{1,2}|[a-z]+))*)\b", s, re.I))[::-1]:
        nums = []
        for tok in re.split(r"\s*(?:,|and|&|or)\s*", m.group(1), flags=re.I):
            tok = tok.strip().lower()
            if tok.isdigit():
                nums.append(int(tok))
            elif tok in NUM_WORDS:
                nums.append(NUM_WORDS[tok])
        if nums:
            pq.cameras = sorted({f"CAM-{n:02d}" for n in nums} | set(pq.cameras))
            cut(m)
    if not pq.cameras and re.search(r"\b(?:the\s+)?(?:camera|cam)\b", s, re.I) and not re.search(r"\bcamera\s+(zooms?|switch|pans?|moves?)", s, re.I):
        pq.ambiguities.append("A camera is mentioned without a number - choose the camera(s) to search.")

    # ---- score
    m = re.search(r"\b(?:anomaly\s+)?score\s*(?:of\s*)?(?:above|over|greater than|at least|>=|>|of at least)\s*(\d+(?:\.\d+)?)\b", s, re.I)
    if m:
        pq.min_score = float(m.group(1))
        cut(m)
    elif re.search(r"\bhigh(?:ly)?\s+(?:anomaly\s+)?score", s, re.I):
        pq.min_score = 2.0
        cut(re.search(r"\b(?:with\s+)?(?:a\s+)?high(?:ly)?\s+(?:anomaly\s+)?score\w*", s, re.I))
        pq.interpreted.append("'high score' read as anomaly score >= 2.0")

    # ---- dates / relative periods
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    t_from = t_to = None
    m = re.search(r"\b(?:in\s+the\s+)?(?:last|past)\s+(\d+)\s*(hours?|hrs?|days?)\b", s, re.I)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        t_from, t_to = now - (timedelta(hours=n) if unit.startswith("h") else timedelta(days=n)), now
        cut(m)
    m = re.search(r"\blast\s+night\b", s, re.I)
    if m:
        t_from, t_to = day0 - timedelta(hours=6), day0 + timedelta(hours=6)
        cut(m)
    m = re.search(r"\b(yesterday|today|this)\s*(morning|afternoon|evening|night)?\b", s, re.I)
    if m and (m.group(1).lower() != "this" or m.group(2)):
        base = day0 - timedelta(days=1) if m.group(1).lower() == "yesterday" else day0
        part = (m.group(2) or "").lower()
        span = {"morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24), "night": (20, 30)}.get(part, (0, 24))
        t_from, t_to = base + timedelta(hours=span[0]), base + timedelta(hours=span[1])
        cut(m)
    m = re.search(r"\bon\s+(\d{4})-(\d{2})-(\d{2})\b", s, re.I) or None
    if m:
        d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
        t_from, t_to = d, d + timedelta(days=1)
        cut(m)
    m = re.search(r"\bon\s+(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3})[a-z]*\b|\bon\s+([A-Za-z]{3})[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?\b", s, re.I)
    if m:
        dd, mon = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        if mon.lower()[:3] in MONTHS:
            d = datetime(now.year, MONTHS[mon.lower()[:3]], int(dd), tzinfo=timezone.utc)
            t_from, t_to = d, d + timedelta(days=1)
            cut(m)
    if t_from:
        pq.time_from, pq.time_to = _iso(t_from), _iso(t_to)

    # ---- time of day
    m = re.search(rf"\bbetween\s+{CLOCK}\s+and\s+{CLOCK}\b", s, re.I)
    if m:
        a, amb_a = _clock(m.group(1), m.group(2), m.group(3) or m.group(6))
        b, amb_b = _clock(m.group(4), m.group(5), m.group(6))
        if amb_a and amb_b:
            pq.ambiguities.append(f"'{m.group(0).strip()}' has no am/pm - choose morning or afternoon/evening.")
        pq.hour_from, pq.hour_to = a // 60, (b + 59) // 60
        cut(m)
    else:
        m = re.search(rf"\b(after|since|from)\s+{CLOCK}\b", s, re.I)
        if m:
            a, amb = _clock(m.group(2), m.group(3), m.group(4))
            if amb:
                pq.ambiguities.append(f"'{m.group(0).strip()}' has no am/pm - choose morning or evening.")
            pq.hour_from, pq.hour_to = a // 60, 24
            cut(m)
        m = re.search(rf"\b(before|until|till)\s+{CLOCK}\b", s, re.I)
        if m:
            b, amb = _clock(m.group(2), m.group(3), m.group(4))
            if amb:
                pq.ambiguities.append(f"'{m.group(0).strip()}' has no am/pm - choose morning or evening.")
            pq.hour_from = pq.hour_from if pq.hour_from is not None else 0
            pq.hour_to = (b + 59) // 60
            cut(m)
    m = re.search(r"\b(?:at|during\s+the)\s+night(?:time)?\b|\bnight\s*time\b", s, re.I)
    if m and pq.hour_from is None:
        pq.hour_from, pq.hour_to = 20, 6
        cut(m)
        pq.interpreted.append("'night' read as 20:00-06:00")

    # ---- semantic remainder
    rest = FILLER.sub(" ", s)
    for _ in range(3):
        rest = re.sub(r"\b(on|in|from|at|with|of|during|and)\s*$", " ", rest.strip(), flags=re.I)
    rest = re.sub(r"^\s*(on|in|from|at|with|of|during|where|showing)\b", " ", rest, flags=re.I)
    rest = re.sub(r"\s+", " ", rest).strip(" ,.;")
    pq.text = rest
    if pq.cameras:
        pq.interpreted.append("camera filter: " + ", ".join(pq.cameras))
    if pq.time_from:
        pq.interpreted.append(f"time range: {pq.time_from} to {pq.time_to}")
    if pq.hour_from is not None:
        pq.interpreted.append(f"time of day: {pq.hour_from:02d}:00-{pq.hour_to % 24:02d}:00")
    if pq.min_score is not None:
        pq.interpreted.append(f"anomaly score >= {pq.min_score}")
    if not pq.text and not pq.has_filters:
        raise QueryError("The request could not be interpreted as a description or as filters.")
    return pq


def passes(rec: dict, pq: ParsedQuery) -> bool:
    """Apply camera / time / time-of-day / score filters to a record dict."""
    if pq.cameras and rec["camera_id"] not in pq.cameras:
        return False
    if pq.min_score is not None and rec["anomaly_score"] < pq.min_score:
        return False
    if pq.time_from or pq.hour_from is not None:
        t = datetime.fromisoformat(rec["recorded_at"].replace("Z", "+00:00"))
        if pq.time_from and not (datetime.fromisoformat(pq.time_from.replace("Z", "+00:00")) <= t
                                 < datetime.fromisoformat(pq.time_to.replace("Z", "+00:00"))):
            return False
        if pq.hour_from is not None:
            h = t.hour
            lo, hi = pq.hour_from, pq.hour_to
            ok = (lo <= h < hi) if lo < hi else (h >= lo or h < hi % 24)
            if not ok:
                return False
    return True
