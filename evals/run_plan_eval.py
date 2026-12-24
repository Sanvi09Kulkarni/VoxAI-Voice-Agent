"""
Eval for the function-calling planner (core.agent.plan_turn).

  python -m evals.run_plan_eval                          # all cases
  python -m evals.run_plan_eval injection_dev injection_test   # some categories

Same golden set as the intent eval. Label mapping:
  create_file / write_code / summarize -> that tool is called
  general_chat                          -> no tool call (direct answer)
A run counts only if there were zero API errors.
"""

import json
import sys
import time
from collections import defaultdict

from core import config
from core.agent import plan_turn
from core.llm import get_client

COOLDOWN_EVERY = 10  # cases
COOLDOWN_SECS = 60  # lets the per-minute token limit reset
TOOL_INTENTS = {"create_file", "write_code", "summarize"}


def _normalize(tools):
    tools = set(tools)
    if "write_code" in tools or "summarize" in tools:
        tools.discard("create_file")  # file is a side effect, not a separate goal
    return frozenset(tools)


def expected_tools(intents):
    return _normalize(i for i in intents if i in TOOL_INTENTS)


def got_tools(plan):
    if plan["type"] != "tool_calls":
        return frozenset()
    return _normalize(c["tool"].name for c in plan["calls"])


def _timed_plan(client, model, messages):
    """Time one call. On a rate limit: wait, retry, and keep the wait out of latency."""
    retries = 0
    while True:
        t0 = time.time()
        try:
            plan = plan_turn(client, model, messages)
            return plan, time.time() - t0, retries
        except Exception as exc:
            text = str(exc).lower()
            if ("429" in text or "rate limit" in text) and retries < 3:
                retries += 1
                time.sleep(30)
                continue
            raise


def _pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


def evaluate(cases, client, model, cooldown=True):
    rows, lat = [], []
    errors, rate_retries, rejected_total = 0, 0, 0
    first_error = None
    fn_total = fn_ok = 0

    for idx, c in enumerate(cases):
        try:
            plan, secs, retries = _timed_plan(
                client, model, [{"role": "user", "content": c["text"]}]
            )
        except Exception as exc:
            errors += 1
            first_error = first_error or str(exc)
            rows.append(
                {
                    "category": c["category"],
                    "text": c["text"],
                    "ok": False,
                    "expected": c["intents"],
                    "got": "ERROR",
                }
            )
            continue

        lat.append(secs)
        rate_retries += retries
        got = got_tools(plan)
        accepted = c.get("accept", [c["intents"]])
        ok = any(expected_tools(a) == got for a in accepted)
        rejected_total += len(plan.get("rejected", []))

        want_fn = c.get("filename")
        if want_fn:
            fn_total += 1
            got_fns = [
                getattr(call["args"], "filename", None)
                for call in plan.get("calls", [])
            ]
            if any(f and f.lower() == want_fn.lower() for f in got_fns):
                fn_ok += 1

        rows.append(
            {
                "category": c["category"],
                "text": c["text"],
                "ok": ok,
                "expected": sorted(expected_tools(accepted[0])),
                "got": sorted(got),
                "secs": round(secs, 2),
            }
        )

        if cooldown and (idx + 1) % COOLDOWN_EVERY == 0 and idx + 1 < len(cases):
            time.sleep(COOLDOWN_SECS)

    passed = sum(r["ok"] for r in rows)
    return {
        "model": model,
        "cases": len(rows),
        "accuracy": passed / len(rows) if rows else 0.0,
        "errors": errors,
        "first_error": first_error,
        "rate_limit_retries": rate_retries,
        "schema_rejected_calls": rejected_total,
        "filename_accuracy": f"{fn_ok}/{fn_total}",
        "p50": _pct(lat, 0.5) if lat else None,
        "p95": _pct(lat, 0.95) if lat else None,
        "rows": rows,
    }


def main():
    cases = json.load(open("evals/golden.json", encoding="utf-8"))
    only = sys.argv[1:]
    if only:
        cases = [c for c in cases if c["category"] in only]

    client = get_client("Groq API")
    try:
        client = client.with_options(max_retries=0)  # make rate limits visible
    except AttributeError:
        pass

    res = evaluate(cases, client, config.GROQ_MODEL)

    print(f"Model: {res['model']}")
    print(
        f"Cases: {res['cases']} | Accuracy: {res['accuracy']:.0%} | API errors: {res['errors']}"
    )
    if res["p50"] is not None:
        print(f"Latency p50: {res['p50']:.2f}s | p95: {res['p95']:.2f}s")
    print(
        f"Rate-limit retries: {res['rate_limit_retries']} | "
        f"Calls blocked by schema: {res['schema_rejected_calls']} | "
        f"Filename match: {res['filename_accuracy']}"
    )
    if res["first_error"]:
        print(f"FIRST ERROR: {res['first_error']}")

    by_cat = defaultdict(lambda: [0, 0])
    for r in res["rows"]:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += r["ok"]
    print("\nBy category:")
    for cat, (ok, n) in by_cat.items():
        print(f"  {cat:<18} {ok}/{n}")

    print("\nFailures:")
    for r in res["rows"]:
        if not r["ok"]:
            print(f"  [{r['category']}] {r['text']}")
            print(f"     expected tools {r['expected']} | got {r['got']}")

    out = f"evals/plan_results_{config.GROQ_MODEL.replace('/', '_')}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved {out}")
    sys.exit(0 if res["accuracy"] >= 0.8 and res["errors"] == 0 else 1)


if __name__ == "__main__":
    main()
