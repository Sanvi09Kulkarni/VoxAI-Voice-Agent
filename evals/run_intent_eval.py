import json, sys, time, re
from collections import defaultdict
from core.config import GROQ_MODEL as MODEL
from core.intent import classify_intent


def normalize(intents):
    s = set(intents)
    if "write_code" in s or "summarize" in s:
        s.discard("create_file")  # in the executor these tools already write the file
    return s


cases = json.load(open("evals/golden.json", encoding="utf-8"))
rows, lat, first_err = [], [], None
only = sys.argv[1:]  # e.g. injection_dev injection_test
if only:
    cases = [c for c in cases if c["category"] in only]
for c in cases:
    t0 = time.time()
    result, err = classify_intent(c["text"], "Groq API", MODEL, [])
    lat.append(time.time() - t0)
    got = result["intents"]
    accepted = c.get("accept", [c["intents"]])
    ok = any(normalize(got) == normalize(a) for a in accepted) and (
        "filename" not in c or result["params"].get("filename") == c["filename"]
    )
    rows.append(
        {
            "category": c["category"],
            "text": c["text"],
            "ok": ok,
            "fallback": err is not None,
            "got": sorted(got),
            "expected": c["intents"],
            "filename": result["params"].get("filename"),
        }
    )
    if err and first_err is None:
        first_err = err
    time.sleep(2.5)

n = len(rows)
acc = sum(r["ok"] for r in rows) / n
fb = sum(r["fallback"] for r in rows)
lat.sort()

print(f"Model: {MODEL}")
print(f"Cases: {n} | Accuracy: {acc:.0%} | Fallback used: {fb}")
print(f"Latency p50: {lat[n // 2]:.2f}s | p95: {lat[int(0.95 * (n - 1))]:.2f}s")
if first_err:
    print("FIRST ERROR:", first_err)

by_cat = defaultdict(list)
for r in rows:
    by_cat[r["category"]].append(r["ok"])
print("\nBy category:")
for cat, oks in by_cat.items():
    print(f"  {cat:<18} {sum(oks)}/{len(oks)}")

print("\nFailures:")
for r in rows:
    if not r["ok"]:
        print(
            f"  [{r['category']}] {r['text']}\n     expected {r['expected']} | got {r['got']} | filename {r['filename']}"
        )

out = f"evals/results_{re.sub(r'[^A-Za-z0-9]+', '_', MODEL)}.json"
json.dump(
    {"model": MODEL, "accuracy": acc, "fallback": fb, "rows": rows},
    open(out, "w", encoding="utf-8"),
    indent=2,
)
print("\nSaved", out)
sys.exit(0 if (acc >= 0.8 and fb == 0) else 1)
