"""What a search sentence asks for (ADR 0024): exact filters taken out of it, the rest described for the model.

"niños en la playa al atardecer en verano de 2015" gives a date filter (21 June to 22 September 2015) and the
description "niños en la playa al atardecer". Spanish and English. Each filter is a chip that the interface shows
and the user can take away: its words then go back into the description (``ignore``).

Understood: years, ranges ("entre 2010 y 2012", "2010-2012", "antes de 2005", "desde 2015"), decades ("años 90"),
months with or without a year, seasons (northern hemisphere), Christmas, New Year's Eve, Easter week, weekends,
"hace 10 años", "el año pasado", "este año", and videos. Plain rules, no model: anything else stays in the
description, where the model reads it.
"""

import datetime as dt
import re
from dataclasses import dataclass, field

MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
    "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6, "july": 7, "august": 8, "september": 9,
    "october": 10, "november": 11, "december": 12,
}
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
# (first, last) month-day of each season, northern hemisphere, astronomical dates
SEASONS = {"primavera": ("03-21", "06-20"), "spring": ("03-21", "06-20"),
           "verano": ("06-21", "09-22"), "summer": ("06-21", "09-22"),
           "otoño": ("09-23", "12-20"), "otono": ("09-23", "12-20"), "autumn": ("09-23", "12-20"),
           "fall": ("09-23", "12-20"),
           "invierno": ("12-21", "03-20"), "winter": ("12-21", "03-20")}
SEASON_LABEL = {"03-21": "Spring", "06-21": "Summer", "09-23": "Autumn", "12-21": "Winter"}
NUMBERS = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
           "ocho": 8, "nueve": 9, "diez": 10, "quince": 15, "veinte": 20, "a": 1, "one": 1, "two": 2, "three": 3,
           "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15,
           "twenty": 20}
FIRST_YEAR = 1900

Y = r"((?:19|20)\d\d)"
PRE = r"(?:(?:en|de|del|durante|desde|in|during|from|of|on)\s+)?(?:(?:el|la|los|las|the)\s+)?"
SEASON_RE = r"(primavera|verano|oto[ñn]o|invierno|spring|summer|autumn|fall|winter)"
MONTH_RE = r"(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")"
NUMBER_RE = r"(\d{1,2}|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")"
OF = r"(?:\s+(?:de(?:l)?|of)\s+|\s+)"
B = r"(?<![\w])"
E = r"(?![\w])"


@dataclass
class Chip:
    id: str
    kind: str                      # "date" | "kind"
    text: str                      # the words of the sentence it came from
    label: str                     # what memento understood, in English
    ranges: list = field(default_factory=list)    # [(first day, last day)] 'YYYY-MM-DD', any of them
    yearly: list = field(default_factory=list)    # [(first 'MM-DD', last 'MM-DD')] in any year; may wrap
    weekend: bool = False
    value: str = ""                # kind: "video"

    def public(self):
        out = {"id": self.id, "kind": self.kind, "text": self.text, "label": self.label}
        if self.kind == "date":
            days = [r for r in self.ranges]
            if days:
                out["from"], out["to"] = min(r[0] for r in days), max(r[1] for r in days)
        return out


@dataclass
class Query:
    sentence: str
    description: str               # what is left for the model; "" when the sentence was only filters
    chips: list

    def public(self):
        return {"sentence": self.sentence, "description": self.description,
                "chips": [c.public() for c in self.chips]}


def _day(y, m, d):
    return "%04d-%02d-%02d" % (y, m, d)


def _last_day(y, m):
    nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
    return (nxt - dt.timedelta(days=1)).day


def easter(y):
    """Easter Sunday of year y (Gregorian calendar, anonymous algorithm)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return dt.date(y, month, day + 1)


def _years(chip_years, today):
    return chip_years or list(range(FIRST_YEAR, today.year + 2))


class _Parser:
    def __init__(self, today):
        self.today = today
        self.year_max = today.year + 1
        self.rules = [
            (B + r"(?:entre|between)\s+(?:(?:el|los)\s+)?(?:a[ñn]os\s+)?" + Y + r"\s+(?:y|and)\s+(?:el\s+)?" + Y + E,
             self.between),
            (B + r"(?:de(?:sde)?|from)\s+(?:el\s+)?(?:a[ñn]o\s+)?" + Y + r"\s+(?:a|al|hasta|to|until|till)\s+(?:el\s+)?"
             + Y + E, self.between),
            (B + PRE + Y + r"\s*[-–]\s*" + Y + E, self.between),
            (B + r"(?:antes\s+de(?:l)?|before)\s+(?:el\s+)?(?:a[ñn]o\s+)?" + Y + E, self.before),
            (B + r"(?:despu[ée]s\s+de(?:l)?|after)\s+(?:el\s+)?(?:a[ñn]o\s+)?" + Y + E, self.after),
            (B + r"(?:desde|since)\s+(?:el\s+)?(?:a[ñn]o\s+)?" + Y + E, self.since),
            (B + r"(?:hasta|until|till)\s+(?:el\s+)?(?:a[ñn]o\s+)?" + Y + E, self.until),
            (B + PRE + r"a[ñn]os\s+((?:19|20)[0-9]0|[5-9]0)" + E, self.decade),
            (B + r"(?:en\s+)?los\s+(?:19)?([5-9]0)" + E, self.decade),
            (B + r"(?:in\s+)?(?:the\s+)?((?:19|20)[0-9]0|[5-9]0)'?s" + E, self.decade),
            (B + PRE + SEASON_RE + r"(?:" + OF + Y + r")?" + E, self.season),
            (B + PRE + r"(navidad(?:es)?|christmas)(?:" + OF + Y + r")?" + E, self.christmas),
            (B + PRE + r"(nochevieja|new\s+year'?s\s+eve)(?:" + OF + Y + r")?" + E, self.new_years_eve),
            (B + PRE + r"(semana\s+santa|easter)(?:" + OF + Y + r")?" + E, self.easter_week),
            (B + PRE + MONTH_RE + r"(?:" + OF + Y + r")?" + E, self.month),
            (B + r"(?:in\s+)?(may)\s+" + Y + E, self.month),
            (B + r"hace\s+" + NUMBER_RE + r"\s+a[ñn]os?" + E, self.ago),
            (B + NUMBER_RE + r"\s+years?\s+ago" + E, self.ago),
            (B + r"(?:el\s+)?a[ñn]o\s+pasado|last\s+year" + E, self.last_year),
            (B + r"(?:este\s+a[ñn]o|this\s+year)" + E, self.this_year),
            (B + PRE + r"(?:a[ñn]o\s+)?" + Y + E, self.year),
            (B + PRE + r"(?:fin(?:es)?\s+de\s+semana|weekends?)" + E, self.weekend),
            (B + r"(?:(?:los|las|mis|unos|my|the)\s+)?(?:v[ií]deos?|pel[ií]culas?|videos?|movies?|clips?)" + E,
             self.videos),
        ]

    # each handler returns a Chip without id and text, or None when the words are not a date after all
    def _year_ok(self, *ys):
        return all(FIRST_YEAR <= y <= self.year_max for y in ys)

    def between(self, m):
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        if not self._year_ok(a, b):
            return None
        return Chip("", "date", "", "%d to %d" % (a, b), ranges=[(_day(a, 1, 1), _day(b, 12, 31))])

    def before(self, m):
        y = int(m.group(1))
        return Chip("", "date", "", "Before %d" % y, ranges=[(_day(FIRST_YEAR, 1, 1), _day(y - 1, 12, 31))]) \
            if self._year_ok(y) else None

    def after(self, m):
        y = int(m.group(1))
        return Chip("", "date", "", "After %d" % y, ranges=[(_day(y + 1, 1, 1), _day(self.year_max, 12, 31))]) \
            if self._year_ok(y) else None

    def since(self, m):
        y = int(m.group(1))
        return Chip("", "date", "", "Since %d" % y, ranges=[(_day(y, 1, 1), _day(self.year_max, 12, 31))]) \
            if self._year_ok(y) else None

    def until(self, m):
        y = int(m.group(1))
        return Chip("", "date", "", "Until %d" % y, ranges=[(_day(FIRST_YEAR, 1, 1), _day(y, 12, 31))]) \
            if self._year_ok(y) else None

    def decade(self, m):
        d = m.group(1)
        first = int(d) if len(d) == 4 else 1900 + int(d)
        if not self._year_ok(first):
            return None
        return Chip("", "date", "", "The %ds" % first, ranges=[(_day(first, 1, 1), _day(first + 9, 12, 31))])

    def season(self, m):
        name = m.group(1).replace("ñ", "n") if m.group(1).startswith("oto") else m.group(1)
        first, last = SEASONS[name]
        label = SEASON_LABEL[first]
        if m.group(2):
            y = int(m.group(2))
            if not self._year_ok(y):
                return None
            if first > last:   # winter of a year: its first months, and the start of the next winter
                return Chip("", "date", "", "Winter %d" % y, ranges=[(_day(y, 1, 1), _day(y, 3, 20)),
                                                                     (_day(y, 12, 21), _day(y, 12, 31))])
            return Chip("", "date", "", "%s %d" % (label, y), ranges=[("%d-%s" % (y, first), "%d-%s" % (y, last))])
        return Chip("", "date", "", "%s, any year" % label, yearly=[(first, last)])

    def christmas(self, m):
        if m.group(2):
            y = int(m.group(2))
            if not self._year_ok(y):
                return None
            return Chip("", "date", "", "Christmas %d" % y, ranges=[(_day(y, 12, 20), _day(y + 1, 1, 7))])
        return Chip("", "date", "", "Christmas, any year", yearly=[("12-20", "01-07")])

    def new_years_eve(self, m):
        if m.group(2):
            y = int(m.group(2))
            if not self._year_ok(y):
                return None
            return Chip("", "date", "", "New Year's Eve %d" % y, ranges=[(_day(y, 12, 31), _day(y + 1, 1, 1))])
        return Chip("", "date", "", "New Year's Eve, any year", yearly=[("12-31", "01-01")])

    def easter_week(self, m):
        years = [int(m.group(2))] if m.group(2) else []
        if years and not self._year_ok(*years):
            return None
        ranges = []
        for y in _years(years, self.today):
            e = easter(y)
            ranges.append(((e - dt.timedelta(days=7)).isoformat(), (e + dt.timedelta(days=1)).isoformat()))
        return Chip("", "date", "", "Easter week %d" % years[0] if years else "Easter week, any year", ranges=ranges)

    def month(self, m):
        mo = MONTHS.get(m.group(1), 5)    # "may" only reaches here followed by a year
        if m.group(2):
            y = int(m.group(2))
            if not self._year_ok(y):
                return None
            return Chip("", "date", "", "%s %d" % (MONTH_NAMES[mo - 1], y),
                        ranges=[(_day(y, mo, 1), _day(y, mo, _last_day(y, mo)))])
        return Chip("", "date", "", "%s, any year" % MONTH_NAMES[mo - 1],
                    yearly=[("%02d-01" % mo, "%02d-31" % mo)])

    def ago(self, m):
        n = m.group(1)
        n = int(n) if n.isdigit() else NUMBERS[n]
        y = self.today.year - n
        return Chip("", "date", "", "%d (%d years ago)" % (y, n), ranges=[(_day(y, 1, 1), _day(y, 12, 31))])

    def last_year(self, m):
        y = self.today.year - 1
        return Chip("", "date", "", "%d (last year)" % y, ranges=[(_day(y, 1, 1), _day(y, 12, 31))])

    def this_year(self, m):
        y = self.today.year
        return Chip("", "date", "", "%d (this year)" % y, ranges=[(_day(y, 1, 1), _day(y, 12, 31))])

    def year(self, m):
        y = int(m.group(1))
        if not self._year_ok(y):
            return None
        return Chip("", "date", "", str(y), ranges=[(_day(y, 1, 1), _day(y, 12, 31))])

    def weekend(self, m):
        return Chip("", "date", "", "Weekends", weekend=True)

    def videos(self, m):
        return Chip("", "kind", "", "Videos", value="video")


FILLER_START = re.compile(r"^(?:(?:mis|las|unas|my|the|some)\s+)?(?:fotos?|fotograf[ií]as?|im[áa]genes|photos?|"
                          r"pictures?|images?)(?:\s+(?:de|del|of)\s+|\s+(?=con\s|with\s|en\s|in\s|at\s)|$)")
DANGLING = {"en", "de", "del", "y", "e", "o", "con", "a", "al", "el", "la", "los", "las", "in", "of", "on", "and",
            "with", "at", "the", "from", "during", "durante", "desde", "por", "for"}


def _tidy(text):
    text = re.sub(r"\s+", " ", re.sub(r"\s+([,.;:])", r"\1", text)).strip(" ,.;:-")
    words = text.split(" ") if text else []
    while words and words[-1].lower() in DANGLING:
        words.pop()
    while words and words[0].lower() in DANGLING:
        words.pop(0)
    return " ".join(words).strip(" ,.;:-")


def parse(sentence, today=None, ignore=()):
    """Query(sentence, description, chips). ignore: chip ids whose words stay in the description."""
    today = today or dt.date.today()
    parser = _Parser(today)
    sentence = re.sub(r"\s+", " ", sentence or "").strip()[:300]
    low = sentence.lower()
    taken = [False] * len(low)
    found = []
    for rule, handler in parser.rules:
        for m in re.finditer(rule, low):
            a, b = m.span()
            while a < b and low[a] == " ":
                a += 1
            if a >= b or any(taken[a:b]):
                continue
            chip = handler(m)
            if chip is None:
                continue
            for i in range(a, b):
                taken[i] = True
            chip.text = sentence[a:b].strip()
            found.append((a, b, chip))
    found.sort(key=lambda f: f[0])
    chips, keep, last = [], [], 0
    for n, (a, b, chip) in enumerate(found):
        chip.id = "c%d" % n
        keep.append(sentence[last:a])
        if chip.id in ignore:
            keep.append(sentence[a:b])
        else:
            chips.append(chip)
        last = b
    keep.append(sentence[last:])
    rest = _tidy(" ".join(keep))
    m = FILLER_START.match(rest.lower())
    if m:
        rest = _tidy(rest[m.end():])
    return Query(sentence, rest, chips)


def sql(chips):
    """(SQL condition on cat_assets a, args) for the chips: every chip must hold; within a chip, any range."""
    conds, args = [], []
    for c in chips:
        if c.kind == "kind":
            conds.append("a.kind = ?")
            args.append(c.value)
            continue
        alt = []
        for first, last in c.ranges:
            alt.append("a.day BETWEEN ? AND ?")
            args += [first, last]
        for first, last in c.yearly:
            if first <= last:
                alt.append("substr(a.day, 6, 5) BETWEEN ? AND ?")
            else:
                alt.append("(substr(a.day, 6, 5) >= ? OR substr(a.day, 6, 5) <= ?)")
            args += [first, last]
        if c.weekend:
            alt.append("strftime('%w', a.day) IN ('0', '6')")
        conds.append("(a.day IS NOT NULL AND (%s))" % " OR ".join(alt))
    return (" AND ".join(conds) or "1"), args
