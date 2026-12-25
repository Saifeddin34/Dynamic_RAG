"""Clean text and build 3-tier chunks."""
import re
import config

_BOILERPLATE = ("source:", "for education and demo")


def _lines(text):
    """Logical lines: split glued headings, re-join hard-wrapped PDF lines."""
    text = re.sub(r"(?<=[a-z)][.?!:])(?=[A-Z])", "\n", text)
    out = []
    for line in (l.strip() for l in text.splitlines()):
        if not line or line.lower().startswith(_BOILERPLATE):
            continue
        if out and not re.search(r"[.?!:]$", out[-1]) and (line[0].islower() or out[-1].endswith(",")):
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def _is_heading(line):
    return len(line) <= 150 and (line.endswith("?") or (len(line) <= 60 and not re.search(r"[.!:,;]$", line)))


def _split_long(block, size, overlap):
    """Split between sentences or list items, never inside a word."""
    if len(block) <= size:
        return [block]
    units = [u for u in re.split(r"(?<=[.!?])\s+|\n", block) if u]
    out, cur = [], []
    for u in units:
        if cur and len("\n".join(cur + [u])) > size:
            out.append("\n".join(cur))
            keep = []
            while cur and len("\n".join([cur[-1]] + keep)) <= overlap:
                keep.insert(0, cur.pop())
            cur = keep
        cur.append(u)
    return out + ["\n".join(cur)]


def build_3tier_chunks(text):
    """Topic (first line) -> sub-topic (heading) -> paragraph, or lead-in ':' plus its whole list."""
    lines = _lines(text)
    if not lines:
        return []
    topic = lines.pop(0) if len(lines) > 1 and _is_heading(lines[0]) else ""
    sections, heading, blocks, i = [], "", [], 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.endswith(":"):
            items = [line]
            while i < len(lines):
                nxt = lines[i]
                after_list = len(items) > 1 and nxt.endswith(".") and not items[-1].endswith(".")
                if nxt.endswith(("?", ":")) or len(nxt) > 200 or after_list:
                    break
                items.append(nxt)
                i += 1
            blocks.append("\n".join(items))
        elif _is_heading(line):
            if blocks:
                sections.append((heading, blocks))
            heading, blocks = line, []
        else:
            blocks.append(line)
    sections.append((heading, blocks))

    chunks = []
    for sub_no, (heading, blocks) in enumerate(sections):
        path = " > ".join(x for x in (topic, heading) if x)
        leaves = [p for b in (blocks or [heading]) if b
                  for p in _split_long(b, config.CHUNK_CHARS, config.CHUNK_OVERLAP)]
        for n, leaf in enumerate(leaves):
            # parent = the whole section, or the neighbouring paragraphs if it is too long
            lo, hi = n, n + 1
            while True:
                if hi < len(leaves) and len("\n".join(leaves[lo:hi + 1])) <= config.PARENT_CHARS:
                    hi += 1
                elif lo > 0 and len("\n".join(leaves[lo - 1:hi])) <= config.PARENT_CHARS:
                    lo -= 1
                else:
                    break
            chunks.append({"text": leaf, "path": path, "sub": sub_no,
                           "parent": "\n".join(leaves[lo:hi])})
    return chunks
