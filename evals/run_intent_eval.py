# evals/run_intent_eval.py
import json, time, sys
from core.intent import classify_intent

from core.config import GROQ_MODEL as MODEL

cases = json.load(open("evals/golden.json", encoding="utf-8"))


def normalize(intents):
    s = set(intents)
    if "write_code" in s:
        s.discard("create_file")  # executor bhi yahi karta hai
    return s


rows, lat = [], []
for c in cases:
    t0 = time.time()
    result, err = classify_intent(c["text"], "Groq API", MODEL, [])
    lat.append(time.time() - t0)
    got = set(result["intents"])
    ok = normalize(got) == normalize(c["intents"]) and (
        "filename" not in c or result["params"].get("filename") == c["filename"]
    )
    if err and not any(r["fallback"] for r in rows):
        print("FIRST ERROR:", err)
    rows.append(
        {"text": c["text"], "ok": ok, "fallback": err is not None, "got": sorted(got)}
    )
    time.sleep(0.5)  # free tier rate limit se bachne ke liye

n = len(rows)
acc = sum(r["ok"] for r in rows) / n
lat.sort()
print(
    f"Cases: {n} | Accuracy: {acc:.0%} | Fallback used: {sum(r['fallback'] for r in rows)}"
)
print(f"Latency p50: {lat[n//2]:.2f}s | p95: {lat[int(0.95*(n-1))]:.2f}s")
for r in rows:
    if not r["ok"]:
        print("FAIL:", r["text"], "->", r["got"])
sys.exit(0 if acc >= 0.8 else 1)  # CI ke liye
