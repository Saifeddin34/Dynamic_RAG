"""Run with:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

import config
from evaluation.evaluate import (QUESTIONS_FILE, evaluate_one, load_questions, save_results,
                      suggest_threshold, summarize, sweep)
from data_engineering.store import add_document, list_sources
from generation.answer import answer

st.set_page_config(page_title="Local RAG", page_icon="📚")
st.title("📚 Local RAG (Qwen3.5-0.8B)")
st.caption("Course-project demo. Answers come only from your documents. Not medical advice.")

# ---------------------------------------------------------------- sidebar
page = st.sidebar.radio("Page", ["Chat", "Evaluation"], horizontal=True)
collection = st.sidebar.text_input("Collection name", "default")
mode_label = st.sidebar.radio(
    "Answer mode",
    ["Generative (model writes the answer)", "Extractive (exact sentences, safer)"],
)
mode = "extract" if mode_label.startswith("Extractive") else "generate"

demo_files = sorted(config.DEMO_DIR.glob("*.txt")) if config.DEMO_DIR.exists() else []
st.sidebar.header("Demo data")
if demo_files:
    if st.sidebar.button(f"Index demo medical data ({len(demo_files)} files)"):
        bar = st.sidebar.progress(0.0)
        for i, p in enumerate(demo_files, 1):
            add_document(str(p), collection)
            bar.progress(i / len(demo_files))
        st.sidebar.success("Demo data indexed")
else:
    st.sidebar.info("No demo data yet. Run: python -m deployment.download_demo_data")

st.sidebar.header("Upload documents")
files = st.sidebar.file_uploader(
    "PDF, DOCX, TXT, MD, images",
    type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)
if st.sidebar.button("Build index", disabled=not files):
    folder = config.DATA_DIR / "uploads" / collection
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        path = folder / f.name
        path.write_bytes(f.getbuffer())
        with st.spinner(f"Indexing {f.name} ..."):
            n = add_document(str(path), collection)
        st.sidebar.success(f"{f.name}: {n} chunks")

st.sidebar.header("Indexed files")
for s in list_sources(collection):
    st.sidebar.write("•", s)


# ---------------------------------------------------------------- chat page
def chat_page():
    if "history" not in st.session_state:
        st.session_state.history = []
    if st.sidebar.button("Clear conversation"):
        st.session_state.history = []

    last = len(st.session_state.history) - 1
    for idx, (role, text, hits) in enumerate(st.session_state.history):
        with st.chat_message(role):
            st.write(text)
            if hits:
                with st.expander("Sources (check the answer against these)", expanded=(idx == last)):
                    for i, h in enumerate(hits, 1):
                        st.markdown(f"**[{i}] {h['source']}** · relevance {h['rerank_score']:.2f}")
                        st.caption(h["text"][:600])

    if q := st.chat_input("Ask about your documents"):
        earlier = [t for role, t, _ in st.session_state.history if role == "user"]
        st.session_state.history.append(("user", q, None))
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking ..."):
                a, hits = answer(q, collection, mode=mode, history=earlier)
            st.write(a)
        st.session_state.history.append(("assistant", a, hits))
        st.rerun()


# ---------------------------------------------------------------- evaluation page
def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def evaluation_page():
    st.header("Evaluation")
    st.write(
        "Runs a file of test questions through the system and scores the answers automatically. "
        f"Default file: `{QUESTIONS_FILE.name}`. You can edit it or upload your own (same JSON format)."
    )
    builtin = st.selectbox("Question set", sorted(QUESTIONS_FILE.parent.glob("eval*.json")),
                           format_func=lambda p: p.name)
    uploaded = st.file_uploader("Questions file (optional)", type=["json"], key="eval_file")
    modes = st.multiselect(
        "Answer modes to test",
        ["extract", "generate"],
        default=["generate"],
        format_func=lambda m: "Extractive (fast, no model)" if m == "extract" else "Generative (uses Qwen, slower)",
    )
    c1, c2 = st.columns(2)
    max_q = c1.number_input("Max questions (0 = all)", min_value=0, value=0, step=1)
    do_sweep = c2.checkbox("Also compare retrieval settings (fast)", value=False)

    if st.button("Run evaluation", type="primary", disabled=not modes):
        try:
            questions = json.load(uploaded) if uploaded else load_questions(builtin)
        except Exception as e:
            st.error(f"Could not read the questions file: {e}")
            return
        if max_q:
            questions = questions[: int(max_q)]
        total = len(questions) * len(modes)
        bar = st.progress(0.0, text="Starting ...")
        results, done = [], 0
        for m in modes:
            for q in questions:
                bar.progress(done / total, text=f"[{m}] {done + 1}/{total}: {q['question'][:60]}")
                results.append(evaluate_one(q, collection, m))
                done += 1
        extra = {}
        if do_sweep:
            bar.progress(1.0, text="Comparing retrieval settings ...")
            rows, best = sweep(collection, questions)
            extra["sweep"], extra["best"] = rows, best
        bar.progress(1.0, text="Done")
        csv_path, json_path = save_results(results, extra)
        st.session_state["eval"] = {"results": results, "modes": modes, "extra": extra,
                                    "paths": (str(csv_path), str(json_path))}

    ev = st.session_state.get("eval")
    if not ev:
        return
    results = ev["results"]

    for m in ev["modes"]:
        res = [r for r in results if r["mode"] == m]
        s = summarize(res)
        st.subheader(f"Results: {'extractive' if m == 'extract' else 'generative'} mode")
        a, b, c = st.columns(3)
        a.metric("Passed", f"{s['passed']}/{s['n']}")
        b.metric("Retrieval hit rate", pct(s["retrieval_hit_rate"]))
        c.metric("Context recall", pct(s["context_recall"]))
        d, e, f = st.columns(3)
        d.metric("Correct refusals", pct(s["correct_refusals"]))
        e.metric("False refusals", pct(s["false_refusals"]))
        f.metric("Avg seconds / question", s["avg_seconds"])
        if m == "generate":
            st.metric("Valid citations", pct(s["citation_rate"]))
        st.caption("By category: " + ", ".join(f"{k} {v}" for k, v in s["by_category"].items()))

    thr, why = suggest_threshold(results)
    if thr is not None:
        st.info(f"Suggested refusal cutoff: put `MAX_BEST_DIST = {thr}` in config.py ({why}).")
    else:
        st.info(f"Refusal cutoff: {why}")

    st.subheader("All questions")
    cols = ["id", "category", "mode", "question", "passed", "retrieval_ok",
            "context_recall", "citations_ok", "best_distance", "seconds"]
    df = pd.DataFrame([{k: r[k] for k in cols} for r in results])
    st.dataframe(df)

    failed = [r for r in results if not r["passed"]]
    st.subheader(f"Failed ({len(failed)})")
    for r in failed:
        with st.expander(f"#{r['id']} [{r['mode']}] {r['question']}"):
            st.markdown("**Answer:** " + r["answer"])
            st.markdown("**Expected words:** " + (", ".join(r["expected"]) or "I don't know"))
            if r["forbidden_hit"]:
                st.markdown("**Forbidden words found:** " + ", ".join(r["forbidden_hit"]))
            if not r["verified"]:
                st.caption("This question's expected words were not checked against the text. Edit them if needed.")
            st.markdown("**Retrieved:** " + ", ".join(f"{s} ({d})" for s, d in r["sources"]))
            for s in r["used"]:
                st.caption("• " + s)

    sweep_rows = ev["extra"].get("sweep")
    if sweep_rows:
        st.subheader("Retrieval settings (no model)")
        st.dataframe(pd.DataFrame(sweep_rows))
        best = ev["extra"]["best"]
        st.success(f"Best: TOP_K = {best['top_k']}, TOP_SENTENCES = {best['top_sentences']}, "
                   f"MAX_DIST_GAP = {best['max_dist_gap']}")

    st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="eval_results.csv", mime="text/csv")
    st.caption(f"Also saved in: {ev['paths'][0]}")


if page == "Chat":
    chat_page()
else:
    evaluation_page()
