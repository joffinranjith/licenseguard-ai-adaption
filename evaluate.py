"""
LicenseGuard-AI — Dataset Challenge 2026 evaluation harness.

Scores every (prompt, completion) pair in original_dataset.csv against the
45 matching rows of adapted_dataset.csv using a 4-axis domain compliance
rubric, then writes evaluation_results.json.

Rubric (per pair, each axis on a 0-10 scale):
    1. Structure & Scannability      (weight 0.25)
    2. Actionability & Obligations   (weight 0.30)
    3. Edge-Case / Trap Awareness    (weight 0.25)
    4. Critical Legal Term Retention (weight 0.20)

Run:  python evaluate.py
"""

import csv
import json
import re
from statistics import mean

ORIGINAL_PATH = "original_dataset.csv"
ADAPTED_PATH = "adapted_dataset.csv"
RESULTS_PATH = "evaluation_results.json"

# ---------------------------------------------------------------- rubric data
CRITICAL_ENTITIES = [
    "700 million", "section 13", "section 3", "patent", "copyright",
    "attribution", "sharealike", "noncommercial", "copyleft", "warranty",
    "static", "dynamic", "source code", "built with llama", "change date",
    "derivative", "mit", "apache 2.0", "gplv3", "agplv3", "cc-by"
]

OBLIGATION_TERMS = ["must", "require", "provided", "condition", "retain",
                    "include", "prohibit", "restrict"]

TRAP_TERMS = ["however", "unless", "except", "trap", "warning", "note",
              "whereas", "cannot", "trigger"]


def load_csv(path):
    """Load a two-column instruction CSV into a list of dicts."""
    with open(path, mode="r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def score_completion(prompt, text):
    """Score a single completion on the four rubric axes (0-10 each)."""
    text = text or ""
    words = len(text.split())
    low = text.lower()

    # 1. Structure & Scannability (bullet points, numbered steps, section labels)
    has_structure = bool(
        re.search(r"(\n\s*[-*•1-9]\.|verdict|obligation|trap|permitted)", text, re.I)
    )
    structure_score = 1.0 if has_structure else 0.2

    # 2. Actionability (explicitly states conditions / obligations)
    ob_hits = sum(1 for t in OBLIGATION_TERMS if t in low)
    action_score = min(1.0, ob_hits / 3.0)

    # 3. Trap / Edge-Case Awareness
    trap_hits = sum(1 for t in TRAP_TERMS if t in low)
    trap_score = min(1.0, trap_hits / 2.0)

    # 4. Critical Legal Term Retention
    expected = [e for e in CRITICAL_ENTITIES if e in prompt.lower()]
    if expected:
        retained = sum(1 for e in expected if e in low) / len(expected)
    else:
        retained = 1.0

    composite = round(
        (0.25 * structure_score + 0.30 * action_score
         + 0.25 * trap_score + 0.20 * retained) * 10,
        2,
    )
    return {
        "words": words,
        "structure": round(structure_score * 10, 2),
        "actionability": round(action_score * 10, 2),
        "trap_awareness": round(trap_score * 10, 2),
        "term_retention": round(retained * 10, 2),
        "composite": composite,
    }


def adapted_completion(row):
    """Pick the Adaptive-pipeline completion out of an adapted CSV row."""
    return (
        row.get("enhanced_completion")
        or row.get("adapted_completion")
        or row.get("completion")
        or ""
    )


def build_comparisons(orig_rows, adap_rows):
    """Pair originals with their adapted counterparts and score both sides."""
    adap_map = {
        (r.get("prompt") or r.get("original_prompt") or "").strip(): adapted_completion(r).strip()
        for r in adap_rows
    }

    comparisons, orig_scores, adap_scores = [], [], []
    for row in orig_rows:
        prompt = row["prompt"].strip()
        o_c = row["completion"].strip()
        a_c = adap_map.get(prompt, o_c)

        s_o = score_completion(prompt, o_c)
        s_a = score_completion(prompt, a_c)
        orig_scores.append(s_o)
        adap_scores.append(s_a)
        comparisons.append({
            "prompt": prompt,
            "original": o_c,
            "adapted": a_c,
            "orig_score": s_o,
            "adap_score": s_a,
        })
    return comparisons, orig_scores, adap_scores


def summarize(comparisons, orig_scores, adap_scores):
    """Aggregate the per-pair rubric scores into the reported summary block."""
    def avg(key, scores):
        return round(mean(s[key] for s in scores), 2)

    return {
        "total_pairs": len(comparisons),
        "avg_words_before": round(mean(s["words"] for s in orig_scores), 1),
        "avg_words_after": round(mean(s["words"] for s in adap_scores), 1),
        "structure_before": avg("structure", orig_scores),
        "structure_after": avg("structure", adap_scores),
        "actionability_before": avg("actionability", orig_scores),
        "actionability_after": avg("actionability", adap_scores),
        "trap_awareness_before": avg("trap_awareness", orig_scores),
        "trap_awareness_after": avg("trap_awareness", adap_scores),
        "term_retention_before": avg("term_retention", orig_scores),
        "term_retention_after": avg("term_retention", adap_scores),
        "composite_before": avg("composite", orig_scores),
        "composite_after": avg("composite", adap_scores),
    }


def main():
    orig_rows = load_csv(ORIGINAL_PATH)
    adap_rows = load_csv(ADAPTED_PATH)

    comparisons, orig_scores, adap_scores = build_comparisons(orig_rows, adap_rows)
    summary = summarize(comparisons, orig_scores, adap_scores)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": comparisons[:5]}, f,
                  indent=2, ensure_ascii=False)

    print("=== BEFORE vs AFTER EVALUATION SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    return summary


if __name__ == "__main__":
    main()
