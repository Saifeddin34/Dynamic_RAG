"""Check the intent router on messages that are not among its examples.

Run from the project folder:  python -m evaluation.check_router
"""
import json
from pathlib import Path
from generation.router import route, scores

cases = json.loads((Path(__file__).parent / "data" / "router_cases.json").read_text(encoding="utf-8"))
correct = 0
for message, accepted in cases:
    found = scores(message)          # fails loudly if the embedding model is missing
    got = route(message)
    correct += got in accepted
    top = ", ".join(f"{k} {v:.2f}" for k, v in sorted(found.items(), key=lambda kv: -kv[1])[:3])
    print(f"{'OK  ' if got in accepted else 'FAIL'} {got:9} {message}   [{top}]")
print(f"\n{correct}/{len(cases)} correct")
