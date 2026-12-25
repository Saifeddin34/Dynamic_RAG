"""Download real medical health-topic summaries from MedlinePlus (US National Library of Medicine).

Uses only the standard library, so it works before the virtualenv exists.
Source: MedlinePlus Web Service  https://medlineplus.gov/about/developers/webservices/
Please keep the "Source: MedlinePlus.gov" line that this script writes in every file.
"""
import html
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_DIR = Path("demo_data") / "medical"
BASE = "https://wsearch.nlm.nih.gov/ws/query"

TOPICS = [
    "Asthma", "Type 2 Diabetes", "Type 1 Diabetes", "High Blood Pressure", "Heart Attack",
    "Stroke", "Cholesterol", "Anemia", "Pneumonia", "Influenza", "COVID-19", "Tuberculosis",
    "Malaria", "Hepatitis B", "Hepatitis C", "Chronic Kidney Disease", "Depression",
    "Anxiety", "Migraine", "Epilepsy", "Osteoporosis", "Arthritis", "Breast Cancer",
    "Lung Cancer", "Colorectal Cancer", "Thyroid Diseases", "Food Allergy", "Obesity",
    "Antibiotics", "Immunization", "Pregnancy", "Sleep Apnea",
]


def strip_html(s):
    s = re.sub(r"</p>|<br\s*/?>|</li>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", s)).strip()


def inner_text(el):
    """Text of an element including child tags (the qt spans)."""
    return "".join(el.itertext())


def parse_brief(xml_text):
    """Return a list of {url, title, summary} from a MedlinePlus brief response."""
    root = ET.fromstring(xml_text)
    docs = []
    for d in root.iter("document"):
        item = {"url": d.get("url", ""), "title": "", "summary": ""}
        for c in d.findall("content"):
            name = (c.get("name") or "").lower()
            if name == "title" and not item["title"]:
                item["title"] = strip_html(inner_text(c))
            elif name == "fullsummary" and not item["summary"]:
                if len(c):      # HTML arrived as real child elements (<p>, <span> ...)
                    parts = [c.text or ""] + ["".join(ch.itertext()) + "\n\n" for ch in c]
                    item["summary"] = strip_html("".join(parts))
                else:           # HTML arrived as escaped text
                    item["summary"] = strip_html(c.text or "")
        docs.append(item)
    return docs


def fetch(topic):
    q = urllib.parse.urlencode(
        {"db": "healthTopics", "term": f'"{topic}"', "retmax": 3,
         "tool": "term_project_rag", "email": "student@example.com"}
    )
    req = urllib.request.Request(f"{BASE}?{q}", headers={"User-Agent": "term-project-rag/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8")


def pick(docs, topic):
    for d in docs:
        if d["title"].lower() == topic.lower() and d["summary"]:
            return d
    for d in docs:
        if d["summary"]:
            return d
    return None


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    for t in TOPICS:
        try:
            d = pick(parse_brief(fetch(t)), t)
        except Exception as e:
            print(f"  ! {t}: {e}")
            continue
        if not d:
            print(f"  ! {t}: nothing found")
            continue
        text = (
            f"{d['title']}\n\n{d['summary']}\n\n"
            f"Source: MedlinePlus.gov, National Library of Medicine. {d['url']}\n"
            "For education and demo purposes only. Not medical advice.\n"
        )
        (OUT_DIR / f"{slug(d['title'])}.txt").write_text(text, encoding="utf-8")
        saved += 1
        print(f"  ok {d['title']}")
        time.sleep(1)            # stay far below the 85 requests/minute limit
    print(f"\nSaved {saved} files to {OUT_DIR}")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
