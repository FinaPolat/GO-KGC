#!/usr/bin/env python3
"""Token counts and estimated cost of the API runs (pipeline and independent extraction).

Tokens come from the runs themselves: the pipeline's report.json per category (the "llm"
counts, written since the token counting was added to go_kgc/llm.py) and the "usage" of every
answer in an independent run's *_responses.jsonl. Costs are tokens x the list price per
million tokens below (thinking tokens are billed as output tokens and are included in them).

Not counted: answers taken from the cache (paid in an earlier run of the same folder), requests
that failed, and retries of answers that could not be read. A one-category test run whose
folder was then used for the full run is cached in the full run and so not counted either.
Compare the total with what the provider billed (for the UvA proxy, the x-litellm-key-spend
header) to see the difference.

    python scripts/api_costs.py            # Markdown tables
    python scripts/api_costs.py --csv      # one CSV row per run
"""
import argparse
import glob
import json
import os

# USD per million tokens (input, output), list prices; check them before quoting.
PRICES = {
    "claude-opus-5.5": (4.00, 20.00),        # platform.claude.com/docs/en/about-claude/pricing
    "claude-haiku-5.5": (0.10, 0.50),        # prompts up to 100,000 tokens
    "gemini-4-neon": (3.00, 15.00),
    "vertex_ai/gemini-4-hydrogen": (1.50, 7.50),
    "gpt-6.2-astra": (8.00, 40.00),
    "gpt-6-luna": (0.10, 0.50),
}

PIPELINE = [  # (label, model, folder with one subfolder per category, who paid)
    ("Claude Opus 5.5", "claude-opus-5.5", "kg_out_api/test/claude-opus-5.5_low", "UvA proxy"),
    ("Gemini 4 Neon", "gemini-4-neon", "kg_out_api/test/gemini-4-neon_low", "UvA proxy"),
    ("Gemini 4 Hydrogen", "vertex_ai/gemini-4-hydrogen", "kg_out_api/test/gemini-4-hydrogen_low", "UvA proxy"),
    ("Claude Haiku 5.5", "claude-haiku-5.5", "kg_out_api/test/claude-haiku-5.5_low", "UvA proxy"),
    ("GPT-6.2 Astra", "gpt-6.2-astra", "kg_out_openai/test/gpt-6.2-astra_low", "OpenAI"),
]
EXTRACTION = [  # (label, model, predictions folder, who paid)
    ("Claude Opus 5.5", "claude-opus-5.5", "predictions/claude-opus-5.5_low", "UvA proxy"),
    ("Gemini 4 Neon", "gemini-4-neon", "predictions/gemini-4-neon_low", "UvA proxy"),
    ("Gemini 4 Hydrogen", "vertex_ai/gemini-4-hydrogen", "predictions/gemini-4-hydrogen_low", "UvA proxy"),
    ("Claude Haiku 5.5", "claude-haiku-5.5", "predictions/claude-haiku-5.5_low", "UvA proxy"),
    ("GPT-6.2 Astra", "gpt-6.2-astra", "predictions/gpt-6.2-astra_low", "OpenAI"),
    ("GPT-6 Luna", "gpt-6-luna", "predictions/gpt-6-luna_low", "OpenAI"),
]


def pipeline_tokens(folder, model):
    n = {"requests": 0, "input": 0, "output": 0, "reasoning": 0, "categories": 0}
    for f in sorted(glob.glob(os.path.join(folder, "*", "report.json"))):
        r = json.load(open(f))
        llm = r.get("llm") or r.get("llms") or {}
        stats = llm.get(model) or (next(iter(llm.values())) if len(llm) == 1 else {})
        n["categories"] += 1
        n["requests"] += stats.get("sent", 0)
        n["input"] += stats.get("input_tokens", 0)
        n["output"] += stats.get("output_tokens", 0)
        n["reasoning"] += stats.get("reasoning_tokens", 0)
    return n


def extraction_tokens(folder):
    n = {"requests": 0, "input": 0, "output": 0, "reasoning": 0, "categories": None}
    for f in glob.glob(os.path.join(folder, "*_responses.jsonl")):
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            u = json.loads(line).get("usage") or {}
            n["requests"] += 1
            n["input"] += u.get("input_tokens") or 0
            n["output"] += u.get("output_tokens") or 0
    return n


def cost(model, n):
    p_in, p_out = PRICES[model]
    return n["input"] / 1e6 * p_in + n["output"] / 1e6 * p_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    rows = []
    for kind, runs, count in (("pipeline", PIPELINE, None), ("extraction", EXTRACTION, None)):
        for label, model, folder, payer in runs:
            if not os.path.isdir(folder):
                rows.append((kind, label, payer, None, None, model))
                continue
            n = pipeline_tokens(folder, model) if kind == "pipeline" else extraction_tokens(folder)
            rows.append((kind, label, payer, n, cost(model, n), model))

    if a.csv:
        print("run,model,paid_by,requests,input_tokens,output_tokens,reasoning_tokens,price_in,price_out,est_cost_usd")
        for kind, label, payer, n, c, model in rows:
            if n:
                print(f"{kind},{label},{payer},{n['requests']},{n['input']},{n['output']},{n['reasoning']},"
                      f"{PRICES[model][0]},{PRICES[model][1]},{c:.2f}")
        return

    for kind, title in (("pipeline", "Full pipeline, test split (237 documents)"),
                        ("extraction", "Independent extraction, 2,101 test texts")):
        print(f"\n{title}\n")
        print("| Model | Paid by | Requests | Input tokens | Output tokens | Price in / out ($/M) | Est. cost ($) |")
        print("|---|---|---|---|---|---|---|")
        for k, label, payer, n, c, model in rows:
            if k != kind:
                continue
            if not n:
                print(f"| {label} | {payer} | not found | | | | |")
                continue
            p = PRICES[model]
            print(f"| {label} | {payer} | {n['requests']:,} | {n['input']/1e6:.2f} M | {n['output']/1e6:.2f} M | "
                  f"{p[0]:g} / {p[1]:g} | {c:,.2f} |")

    print("\nEstimated totals by who paid\n")
    print("| Paid by | Est. cost ($) |")
    print("|---|---|")
    for payer in sorted({r[2] for r in rows}):
        print(f"| {payer} | {sum(r[4] or 0 for r in rows if r[2] == payer):,.2f} |")
    print("\nEstimates from token counts and list prices; see the docstring for what is not counted.")


if __name__ == "__main__":
    main()
