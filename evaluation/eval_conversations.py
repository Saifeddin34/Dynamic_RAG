"""Compare the memory methods on 20 multi-turn conversations.

Run from the project folder (after download_demo_data.py):
    python -m evaluation.eval_conversations --index
    python -m evaluation.eval_conversations --turns 1 3 5      # effect of the memory size

For every turn it checks the search query that the system built:
    topic   the query names the right subject
    source  the best retrieved paragraph is from the right file
No answer is generated, so this measures memory and retrieval, not answer quality.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import config
from data_engineering.store import add_document, list_sources
from generation.answer import plan
from generation.context import _search_query, retrieve
from generation.router import route, scores

DATA = Path(__file__).parent / "data" / "conversations.json"
RESULTS = Path(__file__).parent / "results"


def run(conversations, collection):
    rows = []
    for c, turns in enumerate(conversations, 1):
        history = []
        for t, turn in enumerate(turns, 1):
            question = turn["q"]
            if "source" in turn:
                start = time.time()
                _, search, _ = plan(question, history)
                ranked = retrieve(search, collection) if search else []
                best = ranked[0]["source"] if ranked else ""
                rows.append({"conversation": c, "turn": t, "question": question, "intent": route(question),
                             "search": search or "(whole file)",
                             "topic_ok": turn["topic"] in (search or "").lower(),
                             "source_ok": best == turn["source"], "seconds": round(time.time() - start, 2)})
            history.append(question)
    return rows


def rate(rows, key):
    return f"{sum(r[key] for r in rows)}/{len(rows)}"


def main():
    ap = argparse.ArgumentParser(description="Compare the memory methods.")
    ap.add_argument("--collection", default="conversations")
    ap.add_argument("--index", action="store_true", help="index the demo medical files first")
    ap.add_argument("--turns", type=int, nargs="+", default=[config.HISTORY_TURNS], help="memory sizes to try")
    args = ap.parse_args()

    if args.index:
        for path in sorted(config.DEMO_DIR.glob("*.txt")):
            add_document(str(path), args.collection)
    conversations = json.loads(DATA.read_text(encoding="utf-8"))
    needed = {t["source"] for turns in conversations for t in turns if "source" in t}
    missing = needed - set(list_sources(args.collection))
    if missing:
        raise SystemExit(f"Not indexed: {', '.join(sorted(missing))}. Run download_demo_data.py, then use --index.")
    scores("warm up")                  # stop here, loudly, if the embedding model is missing

    methods = [("none", 0)] + [(m, n) for m in ("concat", "rewrite") for n in args.turns]
    everything, table = [], []
    for method, n in methods:
        config.MEMORY_METHOD, config.HISTORY_TURNS = method, n
        _search_query.cache_clear()    # so that every method pays for its own translations
        rows = run(conversations, args.collection)
        later = [r for r in rows if r["turn"] > 1]
        table.append((method, n, rate(later, "topic_ok"), rate(later, "source_ok"), rate(rows, "source_ok"),
                      round(sum(r["seconds"] for r in rows) / len(rows), 2)))
        everything += [{"method": method, "history_turns": n, **r} for r in rows]

    print("\n| method | memory | topic (turn 2+) | source (turn 2+) | source (all) | s/turn |")
    print("|---|---|---|---|---|---|")
    for row in table:
        print("| " + " | ".join(map(str, row)) + " |")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"conversations_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(everything[0]))
        w.writeheader()
        w.writerows(everything)
    print(f"\nEvery turn: {out}")


if __name__ == "__main__":
    main()
