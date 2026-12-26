"""Rebuild number grids (matrices, tables without ruling lines) from word positions.

A word is (x0, y0, x1, y1, text). Each grid row becomes one line that keeps the row label and,
only when a header word sits right above a column, the column name.
"""
import re
from statistics import median

NUMBER = re.compile(r"^[$]?(\d[\d,]*)?\.?\d+(/\d+)?[%K]?$")
SYMBOLS = {"x", "×", "=", "+", "|", "[", "]"}


def is_number(text):
    return bool(NUMBER.match(text))


def _cx(w):
    return (w[0] + w[2]) / 2


def _cy(w):
    return (w[1] + w[3]) / 2


def _visual_lines(words):
    height = median(w[3] - w[1] for w in words)
    lines = []
    for w in sorted(words, key=_cy):
        if lines and _cy(w) - median(_cy(c) for c in lines[-1]) <= 0.5 * height:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line) for line in lines], height


def _segments(line, height):
    """Split a visual line where a second table starts beside the first one."""
    parts, cur = [], []
    for w in line:
        if w[4] in SYMBOLS:
            continue
        if not is_number(w[4]) and any(is_number(c[4]) for c in cur):
            parts.append(cur)                         # a new label after numbers
            cur = []
        if not (cur and cur[-1][4] == w[4] and abs(_cx(cur[-1]) - _cx(w)) < 2):   # drawn twice
            cur.append(w)
    parts.append(cur)

    out = []
    for part in parts:                                # a much wider gap between two groups of numbers
        nums = [w for w in part if is_number(w[4])]
        gaps = [b[0] - a[2] for a, b in zip(nums, nums[1:])]
        cut = None
        for i, gap in enumerate(gaps):
            if i >= 1 and len(nums) - i - 1 >= 2 and gap > 4 * height and gap > 1.8 * median(gaps):
                cut = part.index(nums[i + 1])
                break
        out += [part[:cut], part[cut:]] if cut else [part]
    return [p for p in out if p]


def _numbers(row):
    return [w for w in row if is_number(w[4])]


def _is_row(seg):
    n = len(_numbers(seg))
    return n >= 2 and n >= 0.5 * len(seg)


def _overlaps(a, b):
    a, b = _numbers(a), _numbers(b)
    return a[0][0] < b[-1][2] and b[0][0] < a[-1][2]


def _header(block, lines, height):
    """{column index: name} from the closest line above that has words over the columns."""
    cols = [_cx(w) for w in max((_numbers(r) for r in block), key=len)]
    spacing = median([b - a for a, b in zip(cols, cols[1:])])
    top = min(w[1] for r in block for w in r)
    for line in reversed([l for l in lines if 0 <= top - max(w[3] for w in l) <= 3 * height]):
        names, used = {}, []
        for i, x in enumerate(cols):
            near = [w for w in line if not is_number(w[4]) and not w[4].islower() and abs(_cx(w) - x) <= 0.45 * spacing]
            if near:
                w = min(near, key=lambda w: abs(_cx(w) - x))
                if w not in used:
                    names[i] = w
                    used.append(w)
        unique = len({w[4].lower() for w in names.values()}) == len(names)
        if len(names) >= max(2, 0.6 * len(cols)) and unique:     # repeated names = stacked header
            return cols, spacing, names
    return cols, spacing, {}


def _format(block, lines, height):
    cols, spacing, names = _header(block, lines, height)
    out = []
    for row in block:
        label = " ".join(w[4] for w in row if not is_number(w[4]))
        values = []
        for w in _numbers(row):
            i = min(range(len(cols)), key=lambda i: abs(cols[i] - _cx(w)))
            named = i in names and abs(cols[i] - _cx(w)) <= 0.45 * spacing
            values.append(f"{names[i][4]} = {w[4]}" if named else w[4])
        out.append((f"{label}: " if label else "") + ", ".join(values) + ".")
    return "\n".join(out), list(names.values())


def find_grids(words):
    """Returns [(text, words used)] for every block of 2+ aligned rows of numbers."""
    if not words:
        return []
    lines, height = _visual_lines(words)
    blocks = []
    for line in lines:
        for seg in _segments(line, height):
            if not _is_row(seg):
                continue
            y = _cy(seg[-1])
            for block in blocks:
                if 0 < y - _cy(block[-1][-1]) <= 3.5 * height and _overlaps(block[-1], seg):
                    block.append(seg)
                    break
            else:
                blocks.append([seg])
    grids = []
    for block in blocks:
        if len(block) >= 2:
            text, header = _format(block, lines, height)
            grids.append((text, [w for r in block for w in r] + header))
    return grids
