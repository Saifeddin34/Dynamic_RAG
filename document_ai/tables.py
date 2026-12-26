"""Turn a table into self-contained lines, so every value keeps its column name."""
import re


def _clean(cell):
    return re.sub(r"\s+", " ", cell or "").strip()


def table_to_text(rows):
    """[['Drug','Dose'], ['A','5 mg']] -> 'Drug: A; Dose: 5 mg.'  (first row = header)

    Each row ends with '.', so the chunker does not mistake it for a heading.
    """
    rows = [[_clean(c) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    if len(rows) == 1 or len(rows[0]) == 1:
        return "\n".join("; ".join(c for c in r if c).rstrip(".") + "." for r in rows)
    header, lines = rows[0], []
    for r in rows[1:]:
        parts = [f"{h}: {v}" if h else v for h, v in zip(header, r) if v]
        lines.append("; ".join(parts).rstrip(".") + ".")
    return "\n".join(lines)
