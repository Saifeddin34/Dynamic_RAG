
import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

import config
from generation.answer import answer

QUESTIONS_FILE = Path(__file__).parent / "data" / "eval_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"

SWEEP_SETTINGS = [(3, 5, 0.12), (5, 8, 0.12), (5, 8, 0.20),
                  (8, 10, 0.12), (8, 10, 0.20), (8, 12, 0.30)]


def load_questions(path=QUESTIONS_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _norm(text):
    return re.sub(r"\s+", " ", str(text).lower().replace("’", "'")).strip()


def _found(keyword, text):
    return any(
        re.search(rf"\b{re.escape(a)}(s|es)?\b", text) if a.isascii() and len(a) <= 3 else a in text
        for a in map(str.strip, keyword.lower().split("|")) if a
    )


def _is_idk(text):
    return any(x in _norm(text) for x in ("don't know", "do not know", "لا أعرف"))


def evaluate_one(q, collection, mode="generate", **overrides):
    t0 = time.time()
    ans, hits = answer(q["question"], collection, mode=mode, **overrides)
    seconds = time.time() - t0

    text = _norm(ans)
    expected, forbidden = q.get("expected", []), q.get("forbidden", [])
    sources = q.get("source") or []
    sources = [sources] if isinstance(sources, str) else sources
    idk_expected = bool(q.get("expect_idk"))
    used = _norm(" ".join(s for h in hits for s in h.get("used", [])))

    matched = [k for k in expected if _found(k, text)]
    min_match = q.get("min_match", len(expected))
    forbidden_hit = [k for k in forbidden if _found(k, text)]
    is_idk = _is_idk(ans)

    passed = is_idk if idk_expected else len(matched) >= min_match and not forbidden_hit and not is_idk
    retrieval_ok = all(any(h["source"] == s for h in hits) for s in sources) if sources and not idk_expected else None
    context_recall = min(1.0, sum(_found(k, used) for k in expected) / min_match) if expected and hits and min_match and not idk_expected else None

    citations_ok = None
    if mode == "generate" and hits and not idk_expected and not is_idk:
        cited = [int(c) for c in re.findall(r"\[(\d+)\]", ans)]
        citations_ok = bool(cited) and all(1 <= c <= len(hits) for c in cited)

    return {
        "id": q.get("id"), "category": q.get("category", ""), "question": q["question"], "mode": mode,
        "passed": passed, "retrieval_ok": retrieval_ok, "context_recall": context_recall,
        "citations_ok": citations_ok, "best_distance": round(hits[0]["distance"], 3) if hits else None,
        "seconds": round(seconds, 1), "answer": ans, "expected": expected, "forbidden_hit": forbidden_hit,
        "expect_idk": idk_expected, "verified": q.get("verified", True),
        "sources": [(h["source"], round(h["distance"], 3)) for h in hits],
        "used": [s for h in hits for s in h.get("used", [])],
    }


def run_eval(collection, questions, mode="generate", progress=None, **overrides):
    results = []
    for i, q in enumerate(questions, 1):
        if progress:
            progress(i, len(questions), q["question"])
        results.append(evaluate_one(q, collection, mode, **overrides))
    return results


def _rate(values):
    values = [v for v in values if v is not None]
    return sum(bool(v) for v in values) / len(values) if values else None


def summarize(results):
    answerable = [r for r in results if not r["expect_idk"]]
    unanswerable = [r for r in results if r["expect_idk"]]
    recalls = [r["context_recall"] for r in results if r["context_recall"] is not None]
    by_cat = {}
    for r in results:
        by_cat.setdefault(r["category"] or "other", []).append(r["passed"])

    return {
        "n": len(results), "passed": sum(r["passed"] for r in results),
        "retrieval_hit_rate": _rate([r["retrieval_ok"] for r in results]),
        "context_recall": sum(recalls) / len(recalls) if recalls else None,
        "citation_rate": _rate([r["citations_ok"] for r in results]),
        "correct_refusals": _rate([r["passed"] for r in unanswerable]),
        "false_refusals": _rate([_is_idk(r["answer"]) for r in answerable]) if answerable else None,
        "avg_seconds": round(sum(r["seconds"] for r in results) / len(results), 1) if results else None,
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
    }


def suggest_threshold(results):
    ok = [r["best_distance"] for r in results if not r["expect_idk"] and r["retrieval_ok"] and r["best_distance"] is not None]
    bad = [r["best_distance"] for r in results if r["expect_idk"] and r["best_distance"] is not None]

    if not ok or not bad:
        return None, "Not enough data (need answerable and unanswerable questions with retrieved chunks)."

    hi, lo = max(ok), min(bad)
    if lo > hi:
        return round((hi + lo) / 2, 2), f"answerable questions reach {hi:.2f}, unanswerable start at {lo:.2f}"
    return None, (f"no clean cut: some unanswerable questions ({lo:.2f}) are closer than some "
                  f"answerable ones ({hi:.2f}), so a distance cutoff alone would not separate them")


def sweep(collection, questions, progress=None):
    qs = [q for q in questions if q.get("expected") and q.get("source") and not q.get("expect_idk")]
    rows = []

    for k, (top_k, top_sent, gap) in enumerate(SWEEP_SETTINGS, 1):
        if progress:
            progress(k, len(SWEEP_SETTINGS), f"top_k={top_k}, sentences={top_sent}, gap={gap}")
        s = summarize(run_eval(collection, qs, "extract", top_k=top_k, top_sentences=top_sent, max_gap=gap))
        rows.append({
            "top_k": top_k, "top_sentences": top_sent, "max_dist_gap": gap,
            "retrieval_hit": round(s["retrieval_hit_rate"] or 0, 2),
            "context_recall": round(s["context_recall"] or 0, 2),
            "extractive_passed": f"{s['passed']}/{s['n']}",
        })

    return rows, max(rows, key=lambda r: (r["context_recall"], r["retrieval_hit"], -r["top_sentences"]))


def save_results(results, extra=None):
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cols = ["id", "category", "mode", "question", "passed", "retrieval_ok", "context_recall",
            "citations_ok", "best_distance", "seconds", "answer"]

    csv_path = RESULTS_DIR / f"results_{stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    json_path = RESULTS_DIR / f"results_{stamp}.json"
    json_path.write_text(json.dumps({"results": results, "extra": extra}, ensure_ascii=False, indent=1), encoding="utf-8")
    return csv_path, json_path


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _print_summary(mode, results):
    s = summarize(results)
    print(f"\n=== mode: {mode} ===")
    print(f"passed {s['passed']}/{s['n']} | retrieval hit {_pct(s['retrieval_hit_rate'])} | "
          f"context recall {_pct(s['context_recall'])} | citations valid {_pct(s['citation_rate'])}")
    print(f"correct refusals {_pct(s['correct_refusals'])} | false refusals {_pct(s['false_refusals'])} | "
          f"avg {s['avg_seconds']} s/question")
    print("by category:", s["by_category"])

    for r in results:
        if not r["passed"]:
            print(f"  FAIL #{r['id']} [{r['category']}] {r['question']}\n       -> {r['answer'][:160]!r}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate the RAG pipeline on a questions file.")
    ap.add_argument("--collection", default="default")
    ap.add_argument("--questions", default=str(QUESTIONS_FILE))
    ap.add_argument("--mode", choices=["generate", "extract", "both"], default="both")
    ap.add_argument("--sweep", action="store_true", help="also compare retrieval settings (fast)")
    args = ap.parse_args()

    questions = load_questions(args.questions)
    modes = ["generate", "extract"] if args.mode == "both" else [args.mode]
    all_results = []

    for m in modes:
        res = run_eval(args.collection, questions, m,
                       progress=lambda i, n, q, m=m: print(f"[{m}] {i}/{n}  {q[:70]}", flush=True))
        _print_summary(m, res)
        all_results += res

    thr, why = suggest_threshold(all_results)
    print("\nSuggested refusal cutoff:", f"MAX_BEST_DIST = {thr}   ({why})" if thr is not None else why)

    extra = {}
    if args.sweep:
        rows, best = sweep(args.collection, questions,
                           progress=lambda i, n, d: print(f"[sweep] {i}/{n} {d}"))
        print("\nRetrieval settings (no model):")
        for r in rows:
            print("  ", r)
        print("Best:", best)
        extra["sweep"] = rows

    csv_path, json_path = save_results(all_results, extra)
    print("\nSaved:", csv_path, "and", json_path)


if __name__ == "__main__":
    main()
