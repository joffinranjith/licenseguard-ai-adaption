"""
LicenseGuard-AI — Interactive Compliance Copilot
================================================

A zero-API-key Gradio demo for the Adaption Dataset Challenge 2026.

The app loads the seed dataset (`original_dataset.csv`), the Adaption-adapted
dataset (`adapted_dataset.csv`) and the rubric results
(`evaluation_results.json`) at runtime, then answers free-text developer
licensing questions by retrieving the closest *audited* scenario from the
45-pair knowledge base.

Retrieval is a hybrid of BM25 term weighting and TF-IDF cosine similarity,
with a licence-entity boost so that mentions such as "AGPLv3 Section 13" or
"700 million MAU" rank the right rule first.

Optional live inference
-----------------------
The app ships with the trained AutoScientist model ID as its default, so the
UI always displays real model metadata. To route answers through the live
endpoint, set:

    ADAPTION_API_KEY         bearer token for the Adaption API (required)
    AUTOSCIENTIST_MODEL_ID   overrides the built-in default model ID
    ADAPTION_API_URL         full chat-completions style endpoint URL
    ADAPTION_API_TIMEOUT     optional request timeout in seconds (default 30)

The default model is `adaption_llama_3_3_70b_instru_open_source_license_qa_5aa863f5`
(Meta Llama 3.3 70B Instruct adapter, 77.4% AutoScientist win rate). With no
API key the app runs 100% locally: it transparently serves the audited,
rubric-scored completion instead. No secrets are hardcoded.

Run:  python app.py
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import gradio as gr

from evaluate import score_completion

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
ORIGINAL_CSV = HERE / "original_dataset.csv"
ADAPTED_CSV = HERE / "adapted_dataset.csv"
RESULTS_JSON = HERE / "evaluation_results.json"
ASSETS = HERE / "assets"

CATEGORIES = [
    "OSS Code",
    "AI Model Weights",
    "Dataset License",
    "Cross-License Compatibility",
]
ALL_CATEGORIES = "All categories"

DATASET_ID = "52674c89-5b80-446a-8340-1221b3b3b4f8"

LICENSE_ENTITIES = [
    "mit", "apache 2.0", "gplv2", "gplv3", "agplv3", "lgplv3", "mpl 2.0",
    "bsd-3", "bsl 1.1", "sspl", "epl-2.0", "fair source", "fsl", "unlicense",
    "wtfpl", "polyform", "cc-by-4.0", "cc-by-nc-4.0", "cc-by-sa-4.0",
    "cc-by-nd-4.0", "cc0 1.0", "odbl", "cdla-permissive-2.0",
    "cdla-sharing-1.0", "llama 3.1", "gemma", "openrail-m", "ofl", "dco", "cla",
]

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "can",
    "i", "my", "we", "our", "you", "your", "it", "its", "to", "of", "in", "on",
    "for", "with", "and", "or", "if", "when", "what", "how", "why", "which",
    "that", "this", "be", "been", "have", "has", "had", "not", "no", "as",
    "at", "by", "from", "into", "than", "then", "there", "their", "they",
    "use", "using", "used", "would", "should", "could", "will", "must", "may",
    "about", "under", "over", "also", "any", "all", "some", "such", "so",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict]:
    """Read an instruction CSV, tolerating a UTF-8 BOM."""
    import csv

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# Explicit domain tags for each audited scenario (seed-row order). These are
# hand-assigned from the subject matter rather than guessed by keyword, so
# the domain filter stays accurate as rows are added.
DOMAIN_TAGS = {
    1: "OSS Code", 2: "OSS Code", 3: "OSS Code", 4: "OSS Code",
    5: "OSS Code", 6: "OSS Code", 7: "OSS Code",
    8: "Dataset License", 9: "Dataset License", 10: "Dataset License",
    11: "Dataset License",
    12: "Cross-License Compatibility",
    13: "AI Model Weights", 14: "AI Model Weights", 15: "AI Model Weights",
    16: "AI Model Weights",
    17: "OSS Code", 18: "OSS Code",
    19: "Dataset License", 20: "Dataset License", 21: "Dataset License",
    22: "Cross-License Compatibility", 23: "Cross-License Compatibility",
    24: "Cross-License Compatibility", 25: "Cross-License Compatibility",
    26: "OSS Code", 27: "OSS Code", 28: "OSS Code",
    29: "OSS Code", 30: "OSS Code",
    31: "Dataset License", 32: "OSS Code",
    33: "Cross-License Compatibility", 34: "Cross-License Compatibility",
    35: "OSS Code", 36: "OSS Code",
    37: "Dataset License", 38: "OSS Code", 39: "OSS Code", 40: "OSS Code",
    41: "OSS Code",
    42: "Dataset License",
    43: "AI Model Weights",
    44: "OSS Code", 45: "OSS Code",
}


def classify(index: int, prompt: str, completion: str) -> str:
    """Return the hand-assigned domain tag, with a keyword fallback."""
    if index in DOMAIN_TAGS:
        return DOMAIN_TAGS[index]

    text = f"{prompt} {completion}".lower()
    if any(k in text for k in ("llama", "gemma", "openrail", "model weights",
                               "open-weights", "fine-tun", "embedding model",
                               "monthly active users")):
        return "AI Model Weights"
    if any(k in text for k in ("dataset", "cc-by", "cc0", "odbl", "cdla",
                               "openstreetmap", "creative commons")):
        return "Dataset License"
    if any(k in text for k in ("compatib", "combine", "combined work",
                               "relicens", "dual-licens")):
        return "Cross-License Compatibility"
    return "OSS Code"


def build_scenarios() -> list[dict]:
    """Join seed and adapted rows in seed order and score both sides."""
    originals = load_rows(ORIGINAL_CSV)
    adapted = load_rows(ADAPTED_CSV)

    adapted_by_prompt = {}
    for row in adapted:
        key = (row.get("prompt") or row.get("original_prompt") or "").strip()
        completion = (row.get("enhanced_completion")
                      or row.get("adapted_completion")
                      or row.get("completion") or "").strip()
        adapted_by_prompt[key] = {
            "completion": completion,
            "enhanced_prompt": (row.get("enhanced_prompt") or "").strip(),
            "persona": (row.get("persona_injection") or "").strip(),
            "checklist_total": (row.get("checklist_total_score") or "").strip(),
            "checklist_max": (row.get("checklist_max_score") or "").strip(),
        }

    scenarios = []
    for index, row in enumerate(originals, start=1):
        prompt = (row.get("prompt") or "").strip()
        baseline = (row.get("completion") or "").strip()
        extra = adapted_by_prompt.get(prompt, {})
        enhanced = extra.get("completion") or baseline

        scenarios.append({
            "index": index,
            "prompt": prompt,
            "category": classify(index, prompt, enhanced),
            "baseline": baseline,
            "enhanced": enhanced,
            "enhanced_prompt": extra.get("enhanced_prompt", ""),
            "persona": extra.get("persona", ""),
            "checklist": (f"{extra['checklist_total']} / {extra['checklist_max']}"
                          if extra.get("checklist_max") else "n/a"),
            "baseline_score": score_completion(prompt, baseline),
            "enhanced_score": score_completion(prompt, enhanced),
            "tokens": tokenize(prompt),
            "text": normalize(prompt),
        })
    return scenarios


def load_summary() -> dict:
    """Read the verified rubric summary; fail soft if the file is absent."""
    try:
        with open(RESULTS_JSON, encoding="utf-8") as f:
            return json.load(f).get("summary", {})
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# Text processing & hybrid retrieval
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#/\-]*")


def normalize(text: str) -> str:
    """Lowercase and collapse license spellings so they tokenise cleanly."""
    text = text.lower()
    for raw, canon in (
        ("agplv3", "agplv3 agpl v3 copyleft network"),
        ("lgplv3", "lgplv3 lgpl v3"),
        ("gplv3", "gplv3 gpl v3 copyleft"),
        ("gplv2", "gplv2 gpl v2 copyleft"),
        ("apache 2.0", "apache-2.0 apache2 apache"),
        ("mpl 2.0", "mpl-2.0 mpl2 mozilla"),
        ("cc-by-nc-4.0", "cc-by-nc noncommercial"),
        ("cc-by-sa-4.0", "cc-by-sa sharealike"),
        ("cc-by-4.0", "cc-by attribution"),
        ("700 million", "700m mau monthly-active-users"),
    ):
        text = text.replace(raw, canon)
    return text


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(normalize(text)) if t not in STOPWORDS]


class HybridIndex:
    """BM25 over token counts blended with a TF-IDF cosine similarity."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = documents
        self.k1 = k1
        self.b = b
        self.n = len(documents)
        self.doc_len = [len(d) for d in documents]
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0

        self.tfs = [Counter(d) for d in documents]
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        # L2-normalised TF-IDF vectors for cosine scoring
        self.vectors = []
        for tf in self.tfs:
            vec = {t: tf[t] * self.idf.get(t, 0.0) for t in tf}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})
        self.doc_terms = [set(tf.keys()) for tf in self.tfs]

    # -- component scores ---------------------------------------------------
    def bm25(self, query: list[str], i: int) -> float:
        tf = self.tfs[i]
        length = self.doc_len[i] or 1
        score = 0.0
        for term in query:
            freq = tf.get(term)
            if not freq:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            score += idf * (freq * (self.k1 + 1)) / denom
        return score

    def cosine(self, query_tokens: list[str], i: int) -> float:
        q_tf = Counter(query_tokens)
        q_vec = {t: q_tf[t] * self.idf.get(t, 0.0) for t in q_tf}
        norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {t: v / norm for t, v in q_vec.items()}
        return sum(w * self.vectors[i].get(t, 0.0) for t, w in q_vec.items())

    def search(self, query: str, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        raw = []
        for i in range(self.n):
            if allowed is not None and i not in allowed:
                continue
            raw.append((i, self.bm25(tokens, i), self.cosine(tokens, i)))

        max_bm25 = max((r[1] for r in raw), default=0.0) or 1.0
        scored = []
        for i, bm, cos in raw:
            combined = 0.62 * (bm / max_bm25) + 0.38 * cos
            scored.append((i, combined))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


def entity_boost(query: str, scenario: dict) -> float:
    """Nudge rankings when the question names a licence the scenario covers."""
    q = normalize(query)
    text = normalize(scenario["prompt"] + " " + scenario["enhanced"][:600])
    overlap = [ent for ent in LICENSE_ENTITIES if ent in q and ent in text]
    bonus = 0.035 * len(overlap)

    # Exact numeric / section anchors are strong signals in this domain
    for anchor in ("700 million", "section 13", "section 3", "section 4",
                   "section 6", "section 9", "static", "dynamic", "mau"):
        if anchor in q and anchor in text:
            bonus += 0.02
    return min(bonus, 0.14)


# ---------------------------------------------------------------------------
# Optional live inference (AutoScientist)
# ---------------------------------------------------------------------------

# Completed fine-tuning run: Success, 77.4% vs 22.6% head-to-head win rate.
AUTOSCIENTIST_MODEL_ID = "adaption_llama_3_3_70b_instru_open_source_license_qa_5aa863f5"
AUTOSCIENTIST_BASE_MODEL = "Meta Llama 3.3 70B Instruct"
AUTOSCIENTIST_WIN_RATE = "77.4%"
AUTOSCIENTIST_DATASET_ID = "0a0a91d2-d866-4456-8b43-e922f2992fc9"


def configured_model_id() -> str:
    """Environment override, falling back to the trained adapter."""
    return os.environ.get("AUTOSCIENTIST_MODEL_ID") or AUTOSCIENTIST_MODEL_ID


def autoscientist_status() -> tuple[bool, str]:
    """Report whether a live fine-tuned endpoint is configured."""
    key = os.environ.get("ADAPTION_API_KEY")
    url = os.environ.get("ADAPTION_API_URL")
    if key and url:
        return True, f"Live AutoScientist model · {configured_model_id()}"
    return False, (
        f"Local audited KB · 45 rubric-scored scenarios · "
        f"trained adapter {AUTOSCIENTIST_MODEL_ID} ({AUTOSCIENTIST_WIN_RATE} win rate)"
    )


def call_autoscientist(prompt: str) -> str | None:
    """
    Query the fine-tuned endpoint when configured.

    Returns the model's completion text, or None when unconfigured or on any
    transport/HTTP error so the caller can fall back to the local KB.
    """
    key = os.environ.get("ADAPTION_API_KEY")
    model = configured_model_id()
    url = os.environ.get("ADAPTION_API_URL")
    if not (key and url):
        return None

    try:
        timeout = float(os.environ.get("ADAPTION_API_TIMEOUT", "30"))
    except ValueError:
        timeout = 30.0

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        choices = body.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content") or choices[0].get("text")
            if content:
                return content.strip()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
            ValueError, OSError):
        return None
    return None


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------

def delta(before: float, after: float) -> str:
    if before == 0:
        return "unbounded"
    return f"+{(after - before) / before * 100:.0f}%"


def score_table(scenario: dict) -> str:
    b, a = scenario["baseline_score"], scenario["enhanced_score"]
    rows = [
        ("Structure & Scannability", b["structure"], a["structure"]),
        ("Actionability & Obligations", b["actionability"], a["actionability"]),
        ("Edge-Case / Trap Awareness", b["trap_awareness"], a["trap_awareness"]),
        ("Critical Legal Term Retention", b["term_retention"], a["term_retention"]),
        ("Composite (weighted)", b["composite"], a["composite"]),
    ]
    lines = [
        "| Rubric axis | Before | After | Δ |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, before, after in rows:
        lines.append(f"| {name} | {before:.2f} | {after:.2f} | {delta(before, after)} |")
    return "\n".join(lines)


def word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Core response logic (pure functions — smoke-testable without a server)
# ---------------------------------------------------------------------------

SCENARIOS = build_scenarios()
SUMMARY = load_summary()
INDEX = HybridIndex([s["tokens"] for s in SCENARIOS])
INDEX_BY_PROMPT = {s["prompt"]: i for i, s in enumerate(SCENARIOS)}

LIVE_CONFIGURED, KB_STATUS = autoscientist_status()


def scenario_label(scenario: dict) -> str:
    prompt = scenario["prompt"]
    short = prompt if len(prompt) <= 92 else prompt[:89].rstrip() + "..."
    return f"{scenario['index']:02d} · [{scenario['category']}] {short}"


LABEL_TO_INDEX = {scenario_label(s): i for i, s in enumerate(SCENARIOS)}

PRESET_KEYS = {
    "MIT SaaS bundling": 1,
    "Apache 2.0 patent retaliation": 2,
    "AGPLv3 Section 13 network trigger": 4,
    "Llama 3.1 700M MAU limit": 13,
    "CC-BY-NC-4.0 commercial training": 9,
}


def resolve_scenario(query: str, category: str, scenario_choice: str | None):
    """Return (scenario dict, rank info dict) for the current request."""
    # 1. An explicit scenario selection wins.
    if scenario_choice and scenario_choice in LABEL_TO_INDEX:
        idx = LABEL_TO_INDEX[scenario_choice]
        scenario = SCENARIOS[idx]
        return scenario, {"mode": "curated", "confidence": 1.0, "runner_up": None}

    query = (query or "").strip()
    if not query:
        return None, {"mode": "empty", "confidence": 0.0, "runner_up": None}

    allowed = None
    if category and category != ALL_CATEGORIES:
        allowed = {i for i, s in enumerate(SCENARIOS) if s["category"] == category}

    ranked = INDEX.search(query, allowed)
    if not ranked and allowed is not None:
        # A narrow domain filter can starve retrieval on a very short query;
        # widen to the full knowledge base rather than returning nothing.
        allowed = None
        ranked = INDEX.search(query, None)
    if not ranked:
        return None, {"mode": "empty", "confidence": 0.0, "runner_up": None}

    # 2. Exact prompt hit short-circuits retrieval.
    for i, s in enumerate(SCENARIOS):
        if s["prompt"].strip().lower() == query.lower():
            return s, {"mode": "exact", "confidence": 1.0, "runner_up": None}

    # 3. Hybrid scores plus licence-entity boost.
    boosted = [(i, score + entity_boost(query, SCENARIOS[i])) for i, score in ranked[:12]]
    boosted.sort(key=lambda pair: pair[1], reverse=True)

    top_i, top_score = boosted[0]
    second_i, second_score = boosted[1] if len(boosted) > 1 else (None, 0.0)
    margin = max(0.0, top_score - second_score)
    confidence = min(0.99, 0.45 + 0.42 * min(top_score, 1.0) + 0.10 * min(margin * 4, 1.0))

    info = {
        "mode": "search",
        "confidence": round(confidence, 3),
        "runner_up": (SCENARIOS[second_i], round(second_score, 3)) if second_i is not None else None,
    }
    return SCENARIOS[top_i], info


def respond(query: str, category: str, scenario_choice: str | None):
    """
    Main UI handler.

    Returns: status, matched scenario, before brief, after brief, rubric table,
    metadata panel, catalogue table.
    """
    scenario, info = resolve_scenario(query, category, scenario_choice)

    if scenario is None:
        empty = (
            "### No matching audited scenario\n"
            "Try a concrete developer question such as *\"Can I ship MongoDB under "
            "the SSPL as a managed service?\"*, pick a curated preset above, or "
            "choose a scenario from the explorer."
        )
        return (empty, "", "", "", "", "", catalogue_table(category))

    live_brief = None
    if info["mode"] in ("search", "exact"):
        live_brief = call_autoscientist(query)

    status = render_status(scenario, info, bool(live_brief))

    baseline = scenario["baseline"]
    enhanced = live_brief or scenario["enhanced"]

    matched = (
        f"**Matched audited scenario #{scenario['index']:02d}** · "
        f"domain tag `{scenario['category']}`\n\n"
        f"> {scenario['prompt']}"
    )
    if scenario["enhanced_prompt"]:
        matched += (
            f"\n\n<details><summary>Adaptive prompt rewrite "
            f"(metadata injection)</summary>\n\n{scenario['enhanced_prompt']}\n\n</details>"
        )

    before_md = baseline
    after_md = enhanced

    table = score_table(scenario)

    b, a = scenario["baseline_score"], scenario["enhanced_score"]
    meta = [
        f"**Source:** {'live AutoScientist inference' if live_brief else 'local audited knowledge base'}",
        f"**Words:** {word_count(baseline)} → {word_count(enhanced)} "
        f"({word_count(enhanced) / max(1, word_count(baseline)):.1f}×)",
        f"**Composite:** {b['composite']:.2f} → {a['composite']:.2f}",
        f"**Checklist:** {scenario['checklist']} (Adaption verification)",
        f"**Dataset ID:** `{DATASET_ID}`",
        f"**Trained adapter:** `{configured_model_id()}`",
        f"**Base:** {AUTOSCIENTIST_BASE_MODEL} · **AutoScientist win rate:** "
        f"{AUTOSCIENTIST_WIN_RATE}",
    ]
    if scenario["persona"]:
        persona_line = next(
            (ln.strip() for ln in scenario["persona"].splitlines() if "You are" in ln),
            "",
        )
        if persona_line:
            if len(persona_line) > 150:
                persona_line = persona_line[:147].rstrip() + "..."
            meta.append(f"**Injected persona:** {persona_line}")

    return (
        status,
        matched,
        before_md,
        after_md,
        table,
        "\n\n".join(meta),
        catalogue_table(category),
    )


def render_status(scenario: dict, info: dict, live: bool) -> str:
    mode_label = {
        "curated": "Curated preset",
        "exact": "Exact match",
        "search": "Hybrid BM25 + TF-IDF retrieval",
        "empty": "No match",
    }.get(info["mode"], info["mode"])

    conf = info.get("confidence", 0.0)
    runner = ""
    if info.get("runner_up"):
        other, score = info["runner_up"]
        runner = (f"<span class='lg-muted'>Runner-up #{other['index']:02d} "
                  f"({score:.2f})</span>")

    engine = "live AutoScientist model" if live else "local audited KB"
    return (
        "<div class='lg-status'>"
        f"<span class='lg-pill'>{mode_label}</span>"
        f"<span class='lg-pill lg-pill-conf'>confidence {conf * 100:.0f}%</span>"
        f"<span class='lg-pill lg-pill-tag'>{scenario['category']}</span>"
        f"<span class='lg-muted'>answer source: {engine}</span>{runner}"
        "</div>"
    )


def catalogue_table(category: str) -> str:
    rows = [
        "| # | Domain | Scenario | Baseline | After |",
        "| ---: | :--- | :--- | ---: | ---: |",
    ]
    for s in SCENARIOS:
        if category and category != ALL_CATEGORIES and s["category"] != category:
            continue
        prompt = s["prompt"] if len(s["prompt"]) <= 88 else s["prompt"][:85].rstrip() + "..."
        prompt = prompt.replace("|", "\\|")
        rows.append(
            f"| {s['index']:02d} | {s['category']} | {prompt} | "
            f"{s['baseline_score']['composite']:.2f} | {s['enhanced_score']['composite']:.2f} |"
        )
    return "\n".join(rows)


def stats_header() -> str:
    s = SUMMARY or {}
    pairs = s.get("total_pairs", len(SCENARIOS))
    composite_before = s.get("composite_before", 0)
    composite_after = s.get("composite_after", 0)
    word_before = s.get("avg_words_before", 0)
    word_after = s.get("avg_words_after", 0)
    gain = ((composite_after - composite_before) / composite_before * 100
            if composite_before else 0)
    return (
        "<div class='lg-hero'>"
        "<h1>LicenseGuard-AI</h1>"
        "<p class='lg-sub'>Open-source, AI-model-weight and dataset licence compliance "
        f"copilot · {pairs} audited scenarios · Adaption Dataset Challenge 2026</p>"
        "<div class='lg-stats'>"
        f"<div class='lg-stat'><span>{composite_before:.2f} → {composite_after:.2f}</span>"
        "<label>domain rubric composite</label></div>"
        f"<div class='lg-stat'><span>+{gain:.0f}%</span><label>relative quality gain</label></div>"
        f"<div class='lg-stat'><span>{word_before:.1f} → {word_after:.1f}</span>"
        "<label>avg. completion words</label></div>"
        f"<div class='lg-stat'><span>{AUTOSCIENTIST_WIN_RATE}</span>"
        "<label>AutoScientist win rate</label></div>"
        "</div>"
        f"<p class='lg-kb'>{KB_STATUS}</p>"
        "</div>"
    )


def image_html(filename: str, alt: str) -> str:
    path = ASSETS / filename
    if not path.exists():
        return f"<p class='lg-muted'>{alt} — run <code>generate_charts.py</code> to render.</p>"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f"<img class='lg-chart' alt='{alt}' "
            f"src='data:image/png;base64,{data}' />")


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

CSS = """
:root { --lg-bg:#0b1220; --lg-panel:#121b2e; --lg-line:#2a3550;
        --lg-text:#f2f5fa; --lg-muted:#93a1bb; --lg-teal:#2dd4bf;
        --lg-amber:#f5b942; }
.gradio-container { background:var(--lg-bg) !important; color:var(--lg-text) !important; }
.lg-hero h1 { font-size:2.05rem; margin:0 0 .25rem 0; letter-spacing:-.01em; }
.lg-sub { color:var(--lg-muted); margin:0 0 1rem 0; }
.lg-kb { color:var(--lg-teal); font-size:.82rem; margin:.75rem 0 0 0; }
.lg-stats { display:flex; flex-wrap:wrap; gap:.6rem; }
.lg-stat { background:var(--lg-panel); border:1px solid var(--lg-line);
           border-radius:10px; padding:.6rem .85rem; min-width:160px; }
.lg-stat span { display:block; font-size:1.15rem; font-weight:700; color:var(--lg-text); }
.lg-stat label { font-size:.72rem; color:var(--lg-muted); text-transform:uppercase;
                 letter-spacing:.05em; }
.lg-status { display:flex; flex-wrap:wrap; gap:.45rem; align-items:center;
             padding:.55rem .2rem; }
.lg-pill { border:1px solid var(--lg-line); background:var(--lg-panel);
           border-radius:999px; padding:.2rem .65rem; font-size:.75rem;
           color:var(--lg-text); }
.lg-pill-conf { color:var(--lg-teal); border-color:#1d5f57; }
.lg-pill-tag { color:var(--lg-amber); border-color:#6b5320; }
.lg-muted { color:var(--lg-muted); font-size:.78rem; }
.lg-chart { width:100%; border-radius:12px; border:1px solid var(--lg-line); }
.lg-before { border-left:3px solid #8a94a6; padding-left:.85rem; }
.lg-after { border-left:3px solid var(--lg-teal); padding-left:.85rem; }
.lg-panel-title { font-size:.78rem; text-transform:uppercase; letter-spacing:.08em;
                  color:var(--lg-muted); font-weight:700; margin-bottom:.3rem; }
"""


def gradio_major() -> int:
    """Return the installed Gradio major version (4, 5, 6, ...)."""
    try:
        return int(gr.__version__.split(".")[0])
    except (AttributeError, ValueError):
        return 4


GRADIO_MAJOR = gradio_major()


def build_demo() -> gr.Blocks:
    labels = [scenario_label(s) for s in SCENARIOS]
    default_index = PRESET_KEYS["MIT SaaS bundling"] - 1
    default_scenario = labels[default_index]

    # Gradio 6 moved `css` from the Blocks constructor to launch().
    blocks_kwargs = {"title": "LicenseGuard-AI · Licence Compliance Copilot"}
    if GRADIO_MAJOR < 6:
        blocks_kwargs["css"] = CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(stats_header())

        with gr.Row():
            with gr.Column(scale=3):
                query = gr.Textbox(
                    label="Ask a licensing question",
                    placeholder="e.g. Does running a modified AGPLv3 database on our "
                                "backend require releasing our source code?",
                    lines=2,
                )
            with gr.Column(scale=1, min_width=200):
                category = gr.Dropdown(
                    choices=[ALL_CATEGORIES] + CATEGORIES,
                    value=ALL_CATEGORIES,
                    label="Domain filter",
                )

        with gr.Row():
            analyze = gr.Button("Analyze compliance", variant="primary", scale=2)
            clear = gr.Button("Reset", scale=1)

        gr.Markdown("**Curated high-stakes scenarios**")
        with gr.Row():
            preset_buttons = [
                gr.Button(name, size="sm")
                for name in PRESET_KEYS
            ]

        scenario = gr.Dropdown(
            choices=labels,
            value=default_scenario,
            label="Curated scenario explorer (45 audited pairs)",
            interactive=True,
        )

        status = gr.HTML()

        with gr.Row():
            with gr.Column():
                matched = gr.Markdown()
            with gr.Column(scale=1, min_width=260):
                meta = gr.Markdown()

        with gr.Row():
            with gr.Column():
                gr.HTML("<div class='lg-panel-title'>Before · raw seed dataset</div>")
                before_md = gr.Markdown(elem_classes=["lg-before"])
            with gr.Column():
                gr.HTML("<div class='lg-panel-title'>After · Adaption-enhanced brief</div>")
                after_md = gr.Markdown(elem_classes=["lg-after"])

        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("<div class='lg-panel-title'>Per-row rubric deltas</div>")
                rubric = gr.Markdown()
            with gr.Column(scale=1, min_width=300):
                gr.HTML("<div class='lg-panel-title'>Evaluation evidence</div>")
                gr.HTML(image_html("domain_rubric_comparison.png",
                                   "Domain rubric comparison chart"))
                gr.HTML(image_html("adaption_platform_gains.png",
                                   "Adaption platform gains chart"))

        with gr.Accordion("Knowledge base catalogue (filtered by domain)", open=False):
            catalogue = gr.Markdown(catalogue_table(ALL_CATEGORIES))

        gr.Markdown(
            "<p class='lg-muted'>Educational information only — not legal advice. "
            "Every answer is retrieved from the audited knowledge base unless a live "
            "AutoScientist endpoint is configured.</p>"
        )

        outputs = [status, matched, before_md, after_md, rubric, meta, catalogue]

        analyze.click(
            respond,
            inputs=[query, category, scenario],
            outputs=outputs,
        )
        query.submit(
            respond,
            inputs=[query, category, scenario],
            outputs=outputs,
        )
        scenario.change(
            respond,
            inputs=[query, category, scenario],
            outputs=outputs,
        )
        category.change(
            respond,
            inputs=[query, category, scenario],
            outputs=outputs,
        )
        clear.click(
            lambda: ("", ALL_CATEGORIES, default_scenario),
            outputs=[query, category, scenario],
        ).then(respond, inputs=[query, category, scenario], outputs=outputs)

        for button, name in zip(preset_buttons, PRESET_KEYS):
            index = PRESET_KEYS[name] - 1
            label = labels[index]
            button.click(
                lambda label=label: label,
                outputs=scenario,
            )

        # Populate the initial view with a high-value example.
        demo.load(
            lambda: respond(
                SCENARIOS[default_index]["prompt"], ALL_CATEGORIES, default_scenario
            ),
            outputs=outputs,
        )

    return demo


if __name__ == "__main__":
    launch_kwargs = dict(server_name="127.0.0.1", server_port=7860, show_error=True)
    if GRADIO_MAJOR >= 6:
        launch_kwargs["css"] = CSS
    build_demo().launch(**launch_kwargs)
