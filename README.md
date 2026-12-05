# LicenseGuard-AI

### Open-Source Software, AI Model Weights & Dataset License Compliance Copilot

**Adaption Dataset Challenge 2026** · Hackyard Technologies × Adaption

[![Dataset: CC-BY-4.0](https://img.shields.io/badge/dataset-CC--BY--4.0-2dd4bf)](LICENSE)
[![Code: MIT](https://img.shields.io/badge/code-MIT-f5b942)](LICENSE)
[![Pairs: 45](https://img.shields.io/badge/instruction%20pairs-45-8a94a6)](original_dataset.csv)
[![Quality: 6.0 → 8.8](https://img.shields.io/badge/Adaption%20quality-6.0%20→%208.8-2dd4bf)](assets/adaption_platform_gains.png)
[![Composite: 3.36 → 9.65](https://img.shields.io/badge/rubric%20composite-3.36%20→%209.65-2dd4bf)](evaluation_results.json)
[![AutoScientist: 77.4% win rate](https://img.shields.io/badge/AutoScientist-77.4%25%20win%20rate-2dd4bf)](#5-autoscientist-model-fine-tuning)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](app.py)

> A developer-facing legal reasoning dataset and interactive copilot for the
> questions that actually block shipping: *Can I link this? Can I train on it?
> Does the AGPL network clause reach my API? What happens at 700M MAU?*
>
> **Dataset → adaptive pipeline → deployed model.** A 45-pair seed corpus
> became structured compliance briefs, then trained a Llama 3.3 70B Instruct
> adapter that **beats its own base model 77.4% to 22.6%** in head-to-head
> AutoScientist evaluation.

---

## Table of contents

1. [Visual proof](#1-visual-proof)
2. [Problem statement & domain motivation](#2-problem-statement--domain-motivation)
3. [Dataset design, provenance & licensing](#3-dataset-design-provenance--licensing)
4. [Adaption adaptive data pipeline & blueprint engineering](#4-adaption-adaptive-data-pipeline--blueprint-engineering)
5. [AutoScientist model fine-tuning](#5-autoscientist-model-fine-tuning)
6. [Quantitative before vs. after evaluation](#6-quantitative-before-vs-after-evaluation)
7. [Qualitative side-by-side case studies](#7-qualitative-side-by-side-case-studies)
8. [Interactive demo & quickstart](#8-interactive-demo--quickstart)
9. [Repository structure](#9-repository-structure)
10. [Limitations, legal disclaimer & responsible use](#10-limitations-legal-disclaimer--responsible-use)
11. [Team](#11-team)

---

## 1. Visual proof

Two independent measurement layers agree: the Adaption platform's own
`Measure` tab, and a task-specific compliance rubric run locally over all 45
pairs. A third layer closes the loop — the fine-tuned model's head-to-head
win rate against its own base model.

### Headline result

| Layer | Measurement | Result |
| :--- | :--- | :--- |
| Adaption platform | Quality score / grade | 6.0 → **8.8** · C → **B** · +46.7% |
| Domain rubric (45 pairs) | Composite / 10 | 3.36 → **9.65** · +187.2% |
| AutoScientist (70B adapter) | Head-to-head win rate | **77.4%** vs 22.6% base |

### Domain compliance rubric — 45 audited pairs

The seed dataset answers correctly but tersely. The adapted dataset answers
with the same legal precision in a structure a developer can act on.

![Domain compliance rubric before vs after](assets/domain_rubric_comparison.png)

| Rubric axis | Before | After | Change |
| :--- | ---: | ---: | ---: |
| Structure & Scannability | 2.71 | **10.00** | +269.0% |
| Actionability & Obligations | 2.15 | **9.48** | +340.9% |
| Edge-Case / Trap Awareness | 1.00 | **9.22** | +822.0% |
| Critical Legal Term Retention | 8.93 | **10.00** | +12.0% |
| **Overall Composite** | **3.36** | **9.65** | **+187.2%** |

### Adaption platform `Measure` tab

![Adaption platform gains](assets/adaption_platform_gains.png)

| Platform metric | Before | After | Change |
| :--- | ---: | ---: | ---: |
| **Quality score** | 6.0 / 10 | **8.8 / 10** | +46.7% relative |
| **Dataset grade** | C | **B** | +1 full grade |
| **Legal domain percentile** | 8.2% | **31.5%** | +23.3 pp (3.84×) |
| Average prompt length | 17.4 words | 94.0 words | +440% (metadata injection) |
| Average completion length | 23.6 words | **291.5 words** | **12.4× richer** |

> **Method note.** The platform metrics are read from Adaption's `Measure` tab
> for dataset `open_source_license_qa`. The rubric metrics are computed by
> [`evaluate.py`](evaluate.py) over the same 45 pairs and are reproducible
> byte-for-byte from the committed CSVs — see
> [`evaluation_results.json`](evaluation_results.json).

---

## 2. Problem statement & domain motivation

Licence questions are the highest-friction, lowest-glamour part of shipping
software. They arrive as blockers, not as research projects:

- *"Legal says we can't ship until we know if this GPLv3 dependency infects
  our proprietary service."*
- *"Can we fine-tune Llama 3.1 and put the weights on Hugging Face?"*
- *"Is a CC-BY-NC-4.0 dataset safe to train a model that powers a paid API?"*
- *"Why did our compliance scanner flag the WTFPL?"*
- *"We forked a repo with no LICENSE file. Are we exposed?"*

A general-purpose model answers these plausibly and **unreliably**. It mixes
up static and dynamic linking, treats "open source" as one thing, and
confuses the MIT licence with the AGPL when the question turns to SaaS. In
this domain a confident wrong answer is worse than no answer: it converts a
legal question into an engineering decision with legal consequences.

Three shifts make 2026 the moment this matters:

1. **AI model weights are the new dependency surface.** Llama 3.1's Community
   License, Gemma's Terms of Use and OpenRAIL-M are not OSI-approved
   licences — they impose MAU caps, acceptable-use policies and branding
   duties that no SPDX scanner models.
2. **Datasets carry licences with real teeth.** CC-BY-NC-4.0 and
   CC-BY-SA-4.0 propagate into training pipelines; ODbL and the CDLA family
   govern derived databases; CC0 disclaims patents it never granted.
3. **The interesting failures are cross-licence.** Apache 2.0 into GPLv2-only,
   GPLv3 into MIT, AGPLv3 behind a REST wrapper, MPL files inside a
   proprietary monorepo.

**The gap LicenseGuard-AI fills:** a compact, hand-authored, high-signal
instruction set that teaches a model to answer with a *structured compliance
brief* — verdict first, then permitted uses, then mandatory obligations, then
the trap that catches teams — while retaining every legal threshold, version
number and statutory section verbatim.

---

## 3. Dataset design, provenance & licensing

**Dataset name:** `open_source_license_qa`
**Dataset ID:** `52674c89-5b80-446a-8340-1221b3b3b4f8`
**Size:** 45 instruction pairs · 100% hand-authored and original
**Released under:** **CC-BY-4.0** (data) · **MIT** (code)

### Provenance

Every prompt and completion was written from first principles against the
licence texts themselves. There are **no scraped, licensed-in, third-party
restricted or proprietary records**. That matters for two reasons: the corpus
can be released under CC-BY-4.0 without encumbrance, and every legal claim
can be traced to a specific clause rather than to a secondary summary.

### Schema

`original_dataset.csv` — the seed corpus (two columns):

| Column | Type | Description |
| :--- | :--- | :--- |
| `prompt` | string | A concrete developer licensing question, 17.4 words average |
| `completion` | string | A concise, correct baseline answer, 23.6 words average |

`adapted_dataset.csv` — the Adaptive-pipeline output, joined on `prompt`:

| Column | Description |
| :--- | :--- |
| `prompt` | Original seed prompt (join key) |
| `completion` | Original seed answer, retained for audit |
| `enhanced_prompt` | Metadata-injected, scope-expanded rewrite (94.0 words avg) |
| `enhanced_completion` | Structured 4-part compliance brief (291.5 words avg) |
| `checklist_total_score` / `checklist_max_score` | Adaption checklist verification outcome |
| `checklist_markdown` / `checklist_reasoning` | Full checklist audit trail |
| `persona_injection` | Domain-expert system constraint used for generation |

Across the 45 rows the Adaption `Checklist Verification` recipe scored
**1069 / 1151** possible points, with **16 rows at a perfect score**.

### Composition (Adaption domain classifier)

| Dimension | Distribution |
| :--- | :--- |
| **Domain** | Legal 98% · Code 2% |
| **Language** | English 98% · German 2% |
| **Baseline tone** | Informative 42% · Cautious 40% · Analytical 9% · other 9% |

<sub>**Two footnotes, stated plainly.** The composition figures above are
Adaption's classifier output, reported as-is. The German 2% slice lands below
the classifier's per-row visibility in the rendered text — a word-boundary
scan of both CSVs finds no German-dominant row — so treat it as a
classifier-level signal rather than a bilingual subset. The tone row is
likewise a classifier summary and does not sum to a clean 100% in the
platform UI.</sub>

The corpus is deliberately legal-dominant with a thin code slice, because the
failure mode being trained against is *legal reasoning presented as code
advice* — a model that pattern-matches on library names instead of reading
the licence.

### Coverage taxonomy

**30 distinct licences and legal instruments** appear across the corpus,
verified by word-boundary scan of the adapted completions.

**Open-source software licences**

| Family | Licences covered |
| :--- | :--- |
| Permissive | MIT · Apache 2.0 · BSD 3-Clause · Unlicense · WTFPL |
| Weak copyleft | LGPLv3 · MPL 2.0 · EPL-2.0 |
| Strong copyleft | GPLv2 · GPLv3 · AGPLv3 |
| Source-available / delayed | BSL 1.1 · SSPL · Fair Source (FSL) · PolyForm Noncommercial |
| Governance instruments | DCO · CLA |

**AI model-weight licences**

| Licence | Key constraint covered |
| :--- | :--- |
| Meta Llama 3.1 Community License | 700M MAU cap, affiliate aggregation, "Built with Llama" |
| Google Gemma Terms of Use | Prohibited-use policy, redistribution terms |
| OpenRAIL-M | Use restrictions that travel with weights and derivatives |

**Dataset licences**

| Licence | Key constraint covered |
| :--- | :--- |
| CC-BY-4.0 · CC-BY-SA-4.0 | Attribution · share-alike propagation |
| CC-BY-NC-4.0 | Non-commercial boundary for training and inference |
| CC-BY-ND-4.0 | No-derivatives boundary applied to fine-tuning |
| CC0 1.0 | Public-domain dedication and its patent gap |
| ODbL | Derived-database and produced-work obligations |
| CDLA-Permissive-2.0 · CDLA-Sharing-1.0 | Data sharing and enhanced-version duties |

**Cross-licence compatibility edge cases**

Apache 2.0 ↔ GPLv2-only · Apache 2.0 ↔ GPLv3 · GPLv3 → MIT code copying ·
MIT helper into GPLv3 · AGPLv3 + commercial dual licensing · MPL files in a
proprietary repo · AGPLv3 CLI behind a proprietary REST API · vendored
LICENSE handling · JS bundler licence-header stripping · container image
source obligations · `THIRD_PARTY_NOTICES` assembly.

---

## 4. Adaption adaptive data pipeline & blueprint engineering

**Dataset ID:** `52674c89-5b80-446a-8340-1221b3b3b4f8`

Four recipes were enabled on the platform:

| Recipe | What it did here |
| :--- | :--- |
| **Prompt Deduplication** | Confirmed all 45 prompts were unique and removed near-duplicate phrasings before transformation |
| **Prompt Metadata Injection** | Expanded terse prompts into scoped questions naming licence, version and the decision at stake (17.4 → 94.0 words) |
| **Checklist Verification** | Scored every generated pair against a quality checklist (1069 / 1151 total) |
| **House Special** | Applied the custom blueprint below to reshape answers into developer briefs |

### The custom blueprint constraint

The core engineering decision was to **not** let the model free-write. A
verbatim-preserving structural constraint was defined:

> Transform each concise 18–26 word legal baseline answer into a structured
> **4-part developer compliance brief** — **Verdict**, **Permitted Uses**,
> **Mandatory Obligations**, **Common Trap** — while preserving every legal
> threshold, version number and statutory section accurately.

Four properties make this constraint do real work:

1. **The verdict moves first.** A developer scanning a Slack thread gets the
   yes/no in the first line instead of the last paragraph.
2. **Obligations are separated from permissions.** "You may" and "you must"
   are the two things a compliance reviewer needs distinct.
3. **A trap section is mandatory.** This is what lifted Edge-Case awareness
   from 1.00 to 9.22 — the model is forced to name the mistake teams make.
4. **Numbers are load-bearing.** 700 million MAU, Section 13, Section 3, the
   "or later" in GPLv2-or-later. The constraint forbids paraphrasing them
   away, which is why term retention held at 10.00 with zero drift.

The result is a dataset where the *information* is unchanged but the
*fitness for use* changes completely — 3.36 → 9.65 composite with no
relaxation of legal accuracy.

---

## 5. AutoScientist model fine-tuning

**Status: `Success`** — the fine-tuning run completed and was evaluated by
AutoScientist's head-to-head judge on the augmented dataset.

The run tested whether the adapted corpus teaches the brief structure to a
model directly, rather than only documenting it.

![AutoScientist training dashboard: win rate, loss, learning rate and gradient norm](screenshots/04_autoscientist_gain_77_4.png)

### Head-to-head result

| Model | AutoScientist win rate |
| :--- | ---: |
| **Fine-tuned adapter** (`adapted`) | **77.4%** |
| Unadapted base model (`base`) | 22.6% |

**3.42× preference win rate** over base Llama 3.3 70B Instruct. This is the
strongest single result in the project: the adapter is preferred by the judge
roughly three times out of four when answering these licence questions.

### Run configuration

| Parameter | Value |
| :--- | :--- |
| **Run status** | `Success` |
| **Model name / ID** | `adaption_llama_3_3_70b_instru_open_source_license_qa_5aa863f5` |
| **Base architecture** | Meta Llama 3.3 70B Instruct |
| **Task** | Instruction Tuning |
| **Model scope** | All sizes (sweep) |
| **Augmented dataset** | `open_source_license_qa (augmented)` |
| **Augmented dataset ID** | `0a0a91d2-d866-4456-8b43-e922f2992fc9` |
| **Total rows** | **19,877** |
| **Composition** | 45 adaptive compliance briefs + domain-matched augmentation (Legal 98% / Code 2%) |
| **Avg. prompt length** | 235 words |
| **Avg. completion length** | 571 words |

### Instruction training curves (304 steps)

| Metric | Observed behaviour |
| :--- | :--- |
| **Train & validation loss** | Smooth convergence from **~1.45 → ~0.65**; validation tracks training closely — **no overfitting** |
| **Learning rate** | Linear warmup, then smooth cosine decay from **~2.0e-4 → 0.0** |
| **Gradient norm** | Stable **~0.05–0.15** across all 304 steps |

### Export & deployment

| Option | Detail |
| :--- | :--- |
| **Weights export** | Full adapter weights downloadable from Adaption |
| **Adaption API** | `ADAPTION_API_KEY` + model ID `adaption_llama_3_3_70b_instru_open_source_license_qa_5aa863f5` |
| **Kaggle Connect** | One-click notebook integration |

**Why augment to 19,877 rows?** Forty-five examples teach a *format* but not a
*distribution*. Mixing in same-domain legal and code rows preserves general
legal reasoning while the 45 adapted rows act as the structural anchor. The
77.4% win rate is evidence the anchor held: the model kept the brief structure
without collapsing into it on unrelated questions.

The demo (`app.py`) ships with this model ID as its default metadata and runs
100% locally with no API key — see
[the AutoScientist hook](#autoscientist-endpoint-hook).

---

## 6. Quantitative before vs. after evaluation

### 6a. Adaption platform `Measure` tab

| Metric | Original seed | Adaption adaptive | Delta |
| :--- | ---: | ---: | :--- |
| Quality score (/10) | 6.0 | **8.8** | **+46.7% relative** |
| Grade | C | **B** | +1 grade |
| Legal domain percentile | 8.2% | **31.5%** | **+23.3 pp · 3.84×** |
| Avg. prompt length | 17.4 words | 94.0 words | +440% |
| Avg. completion length | 23.6 words | 291.5 words | **12.4×** |
| Dataset size | 45 rows | 45 rows | unchanged |

The percentile move is the headline: the corpus went from the **8.2nd
percentile** of the legal domain to the **31.5th percentile** — a 3.84×
improvement in relative standing — without adding a single row. (A 31.5th
percentile still leaves 68.5% of legal datasets scoring higher, so this is
meaningful progress rather than a claim of domain leadership.)

### 6b. Custom domain compliance rubric — all 45 pairs

Computed by [`evaluate.py`](evaluate.py), reproducible from the committed CSVs.

| Axis | Weight | Before | After | Relative gain |
| :--- | ---: | ---: | ---: | ---: |
| Structure & Scannability | 0.25 | 2.71 | **10.00** | **+269.0%** |
| Actionability & Obligations | 0.30 | 2.15 | **9.48** | **+340.9%** |
| Edge-Case / Trap Awareness | 0.25 | 1.00 | **9.22** | **+822.0%** |
| Critical Legal Term Retention | 0.20 | 8.93 | **10.00** | **+12.0%** |
| **Composite** | 1.00 | **3.36** | **9.65** | **+187.2%** |

**Reading the numbers honestly.** The largest relative gain is in trap
awareness (+822%) because the baseline *had no trap section at all* — the
starting score was 1.00, not a good score being beaten. The most important
number is the smallest gain: term retention moved 8.93 → 10.00, i.e. the
restructuring **lost nothing**. A transformation that gained structure by
degrading legal precision would be a net negative; this one didn't.

### 6c. How the rubric works

Each completion is scored on four axes, each normalised to 0–10, then combined:

```
composite = (0.25 × structure
           + 0.30 × actionability
           + 0.25 × trap_awareness
           + 0.20 × term_retention) × 10
```

- **Structure & Scannability** — does the answer expose section labels,
  bullets or numbered steps a reader can navigate?
- **Actionability & Obligations** — does it state explicit conditions with
  obligation language (`must`, `require`, `retain`, `prohibit`)?
- **Edge-Case / Trap Awareness** — does it hedge and bound itself
  (`however`, `unless`, `except`, `trigger`, `cannot`)?
- **Critical Legal Term Retention** — of the critical entities the *prompt*
  implies (700 million, section 13, patent, attribution, …), how many survive
  into the completion?

Actionability carries the heaviest weight because an unfollowable-but-accurate
answer still fails a developer at the moment of need.

---

## 7. Qualitative side-by-side case studies

Pulled verbatim from `original_dataset.csv` and `adapted_dataset.csv`.

### Row 1 — MIT licensed library inside a closed-source SaaS product

**Prompt**
> Can I use an MIT-licensed Python library inside a closed-source commercial SaaS product without releasing my source code?

**Before — 23 words, rubric 1.50 / 10**
> Yes. The MIT License permits commercial use, modification, and proprietary distribution as long as you preserve the original copyright notice and license text.

**After — 351 words, rubric 10.00 / 10**
> **Verdict**
> **Yes.** You may integrate an MIT-licensed Python library into a closed-source commercial SaaS product without releasing your proprietary source code. The MIT License is permissive and imposes no "copyleft" obligations that would force the disclosure of your application's code, even in a network-accessible (SaaS) environment.
>
> **Permitted Uses**
> - **Private Modification:** You may modify the library's source code internally to fit your SaaS architecture without publishing those changes.
> - **Proprietary Linking:** You may statically or dynamically link the library with your closed-source code to create a composite work.
> - **Commercial Distribution:** You may offer the resulting software as a paid service or sell copies of the binary without paying royalties to the original authors.
> - **SaaS Deployment:** You may host the software on your servers and provide access to users over a network without triggering any source code release requirements.
>
> **Mandatory Obligations**
> - **Preserve Copyright Notice:** You must retain the original copyright notice and the full text of the MIT License in at least one place within your product distribution (e.g., in an "About" screen, a legal documentation file, or the software's header comments).
> - **Include License Text:** If you distribute binary copies of your software to clients (even if the SaaS logic runs on your server, ensure any client-side components or distributed packages include the license), the license text must accompany them.
> - **No Endorsement Claim:** You cannot use the names of the original authors or contributors to endorse or promote your derived product without specific prior written permission (a standard clause in the MIT License).
>
> **Common Trap**
> **Confusing SaaS with Distribution:** Do not confuse the MIT License with the AGPL (Affero GPL). While the AGPL requires source code release if the software is accessed over a network, the MIT License does not. However, a frequent compliance failure occurs when developers strip the license header from the source files during minification, bundling, or container optimization. Even if the code is not "distributed" in the traditional sense, maintaining the license notice within the deployed artifact or accompanying documentation is a strict requirement to maintain the license grant.

**What changed:** the baseline says "preserve the notice" — true, but it does
not tell you *where*, *how*, or *what usually goes wrong*. The brief names the
SaaS/AGPL confusion as the trap and the bundler header-strip as the actual
failure mode.

---

### Row 4 — AGPLv3 Section 13 network trigger

**Prompt**
> Does running a modified AGPLv3 database on our backend servers without distributing binaries require releasing our modified source code?

**Before — 22 words, rubric 3.08 / 10**
> Yes. Unlike standard GPLv3, AGPLv3 Section 13 triggers source-code disclosure whenever users interact with the modified software remotely over a computer network.

**After — 214 words, rubric 10.00 / 10**
> **Verdict**
> **Source code disclosure is mandatory.** Under the GNU Affero General Public License version 3 (AGPLv3), modifying the database software and enabling remote user interaction over a network triggers copyleft obligations, irrespective of binary distribution status.
>
> **Permitted Uses**
> Deployment of modified versions on backend servers is permitted. You may operate the software as a network service, charge for access, and integrate it into your infrastructure, provided all license conditions are satisfied. Internal deployment where no external users interact with the software over a network is also allowed.
>
> **Mandatory Obligations**
> Pursuant to **Section 13 (Remote Network Interaction)**, because the modified software is interacted with remotely, you must offer all users interacting with it a mechanism to obtain the complete "Corresponding Source" of the modified version. This offer must be made via a network-accessible medium (e.g., a visible link in the user interface or a documented API endpoint) at no charge, and all copyright and license notices must be preserved.
>
> **Common Trap**
> **The "SaaS Loophole" Assumption:** Developers often mistakenly believe that because they are not "distributing" or "conveying" binaries (as defined in GPLv3), they are exempt from copyleft obligations. AGPLv3 specifically closes this loophole; remote network interaction is a distinct trigger for source disclosure, independent of whether a binary is ever transferred to the user's hardware.

**What changed:** the baseline is correct but only states the trigger. The
brief adds the *mechanism* of compliance — a network-accessible offer of
Corresponding Source, at no charge — and the internal-use carve-out that lets
a team run the software privately. "Section 13" survives verbatim.

---

### Row 13 — Meta Llama 3.1 Community License, 700M MAU limit

**Prompt**
> When does Meta's Llama 3.1 Community License prohibit a company from using Llama models?

**Before — 28 words, rubric 3.50 / 10**
> If the licensee or its affiliates had greater than 700 million monthly active users in the preceding calendar month, they must request a separate commercial license from Meta.

**After — 391 words, rubric 10.00 / 10**
> **Verdict**
> The Meta Llama 3.1 Community License generally permits commercial use but imposes an immediate prohibition on any entity (including its affiliates) that has **more than 700 million monthly active users (MAUs)** globally in the preceding calendar month. If your company exceeds this threshold, you are strictly prohibited from using, reproducing, or distributing the model without a separate, negotiated commercial license from Meta.
>
> **Permitted Uses**
> Entities with fewer than 700 million MAUs may freely use Llama 3.1 models to:
> - Develop, train, and run derivative models or applications for internal or commercial purposes.
> - Generate content, perform inference, and fine-tune the model on proprietary data.
> - Distribute derivative works, provided all distribution includes the required license notices and adheres to the "Acceptable Use Policy" restrictions.
> - Use the model for research purposes without user count restrictions, provided the output is not used in a product serving the general public that triggers the MAU cap.
>
> **Mandatory Obligations**
> To maintain compliance, licensees must:
> - **Display Notices:** Clearly display the text "Built with Llama" and include the full Llama 3.1 Community License terms in any user-facing documentation, website, or application interface where the model is utilized.
> - **Pass Down Terms:** Ensure any downstream recipients of the model or derivative works are bound by the same license terms.
> - **Adhere to Acceptable Use:** Strictly avoid using the model for violence, illegal activities, hate speech, harassment, malware generation, or exploiting vulnerabilities in software systems.
> - **Data Privacy:** If using the model to process personal data, you must comply with applicable privacy laws; the license explicitly states it does not grant rights to use others' data in violation of such laws.
>
> **Common Trap**
> The most frequent compliance failure involves the **Affiliate Aggregation Rule**. Companies often calculate their MAU count based solely on their primary operating entity, ignoring subsidiaries, parent companies, or other entities under common control. The license defines the 700 million MAU threshold based on the combined total of the licensee *and* its affiliates. Exceeding this limit even by a single user across the corporate family instantly revokes the right to use the model under the community license, potentially exposing the entire organization to copyright infringement claims. Additionally, failing to update the "Built with Llama" attribution when releasing updated versions of an application is a frequent technical oversight that constitutes a breach.

**What changed:** the baseline gives the threshold and nothing else. The brief
adds the affiliate-aggregation trap — the single most common way large
companies miscalculate their exposure — plus the "Built with Llama" display
duty and the downstream pass-through requirement. "700 million" appears three
times, unmodified.

---

## 8. Interactive demo & quickstart

### Requirements

Python 3.10+ (developed and verified on 3.12). No API key. No model download.
The 45-row knowledge base ships in the repo.

```bash
git clone https://github.com/joffinranjith/licenseguard-ai-adaption.git
cd licenseguard-ai-adaption
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:7860>.

### What the app does

| Feature | Implementation |
| :--- | :--- |
| **Semantic matching** | Hybrid scorer: BM25 (k₁=1.5, b=0.75) blended 62/38 with TF-IDF cosine, plus licence-entity and numeric-anchor boosts |
| **Confidence + domain tag** | Every answer shows a confidence score, the matched scenario number, and a domain tag (`OSS Code`, `AI Model Weights`, `Dataset License`, `Cross-License Compatibility`) |
| **Before / after view** | Side-by-side: raw seed baseline on the left, Adaption-enhanced brief on the right |
| **Per-row rubric deltas** | Composite and all four axes, recomputed live via `evaluate.score_completion` |
| **Curated presets** | One click for Llama 3.1 700M MAU, AGPLv3 Section 13, Apache 2.0 patent retaliation, CC-BY-NC-4.0 training, MIT SaaS bundling |
| **Scenario explorer** | All 45 audited pairs, filterable by domain |
| **Evidence panel** | Both evaluation charts embedded directly in the UI |

Example questions the matcher handles well:

- *"Can I use MongoDB under SSPL as a managed cloud database service?"* → row 18
- *"Does AGPLv3 Section 13 force me to publish code if users hit my API?"* → row 44
- *"My startup has 700 million MAU — can I still use Llama?"* → row 13
- *"What happens if I file a patent lawsuit against an Apache 2.0 contributor?"* → row 2

### AutoScientist endpoint hook

`app.py` is structured so live fine-tuned inference can be enabled without
code changes. The trained model ID is already the built-in default, so the UI
displays real model metadata while continuing to run 100% locally.

| Variable | Purpose |
| :--- | :--- |
| `ADAPTION_API_KEY` | Bearer token for the Adaption API — **the only required variable** |
| `AUTOSCIENTIST_MODEL_ID` | Overrides the default `adaption_llama_3_3_70b_instru_open_source_license_qa_5aa863f5` |
| `ADAPTION_API_URL` | Chat-completions style endpoint URL |
| `ADAPTION_API_TIMEOUT` | Optional request timeout in seconds (default 30) |

```bash
# Live inference against the fine-tuned 70B adapter
set ADAPTION_API_KEY=...          # Windows (PowerShell: $env:ADAPTION_API_KEY="...")
python app.py

# Optional: point at a different model or endpoint
set AUTOSCIENTIST_MODEL_ID=adaption_llama_3_3_70b_instru_open_source_license_qa_5aa863f5
set ADAPTION_API_URL=...
```

When the key (and URL) are present, free-text questions are answered by the
live model; when any is missing — **or the call fails for any reason** — the
app falls back to the local audited knowledge base automatically and labels
the answer source in the UI. No secrets are hardcoded anywhere in the
repository.

### Reproduce the evaluation

```bash
python evaluate.py            # rewrites evaluation_results.json, prints summary
python generate_charts.py     # regenerates both charts from that JSON
```

`evaluate.py` imports cleanly, so the app reuses the exact same rubric
functions rather than duplicating them — the charts, the JSON and the in-app
deltas cannot drift apart.

---

## 9. Repository structure

```
licenseguard-ai-adaption/
├── README.md                     # this document
├── LICENSE                        # MIT (code) + CC-BY-4.0 (data)
├── requirements.txt               # gradio, matplotlib
├── .gitignore
│
├── original_dataset.csv           # 45 seed pairs (prompt, completion)
├── adapted_dataset.csv            # 45 adapted pairs + pipeline metadata
│
├── evaluate.py                    # 4-axis compliance rubric → evaluation_results.json
├── evaluation_results.json        # committed rubric summary + 5 sample pairs
├── generate_charts.py             # matplotlib figures → assets/
├── app.py                         # Gradio compliance copilot
│
├── assets/
│   ├── domain_rubric_comparison.png
│   └── adaption_platform_gains.png
│
└── screenshots/
    ├── 01_adaption_profile_and_settings.png
    ├── 02_baseline_evaluation_grade_C.png
    ├── 03_measure_tab_after_quality_8_8.png
    └── 04_autoscientist_gain_77_4.png
```

---

## 10. Limitations, legal disclaimer & responsible use

### Limitations

- **45 rows is a format corpus, not a legal corpus.** It teaches a response
  shape and preserves the facts it was given; it is not a substitute for
  reading the licence text for your specific use.
- **Licence versions move.** Llama, Gemma, BSL and the CDLA family have all
  changed terms. The dataset reflects the versions named in each prompt; check
  the current text before relying on a threshold.
- **Rubric scores measure answer *shape and retention*, not legal correctness.**
  A structurally perfect answer to a mis-scoped question still scores well.
  The rubric is a training signal, not a validity proof.
- **Retrieval demo, not a general assistant.** The app matches against 45
  audited scenarios. Off-domain questions will still return the nearest
  neighbour; read the confidence and the matched row.
- **The 77.4% win rate is judge preference, not legal accuracy.** AutoScientist
  compares two answers against each other on this dataset; it does not verify
  either one against the licence text. Treat it as evidence the brief format is
  preferred, not as a correctness guarantee.
- **The fine-tuned model is not bundled in this repo.** Only the dataset,
  rubric, and demo are here; weights live on Adaption. The demo therefore runs
  against the audited knowledge base unless you supply an API key.
- **Licence questions are jurisdiction-specific.** The corpus reasons about
  licence text, not about copyright exhaustion, fair use, or local statutory
  exceptions.

### Legal disclaimer

**This repository is educational technical material. It is not legal advice
and does not create an attorney-client relationship.** Licence interpretation
depends on facts a dataset cannot see — how code is linked, what is
distributed, who the users are, which jurisdiction applies. Consult qualified
counsel before making business, product or distribution decisions.

### Responsible use

- Do not present generated briefs to a client or regulator as legal opinion.
- Keep the "not legal advice" framing in any downstream deployment.
- Verify thresholds (MAU caps, conversion dates, section numbers) against the
  primary licence text before acting.
- If you fine-tune on this dataset, preserve the disclaimer in your system
  prompt and surface the matched source.

---

## 11. Team

**Joffin Ranjith A G**
Adaption Dataset Challenge 2026 · Hackyard Technologies × Adaption

- GitHub: [@joffinranjith](https://github.com/joffinranjith)
- Email: joffinranjith@gmail.com

**Sabari Murugesh S**
Adaption Dataset Challenge 2026 · Hackyard Technologies × Adaption

---

### Acknowledgements

Built on the **Adaption** adaptive data platform (Dataset ID
`52674c89-5b80-446a-8340-1221b3b3b4f8`) for the **Adaption Dataset Challenge
2026**, organized by **Hackyard Technologies**. Charts rendered with
matplotlib; demo served with Gradio.

<p align="center">
  <sub>Dataset <a href="LICENSE">CC-BY-4.0</a> · Code <a href="LICENSE">MIT</a> · Not legal advice</sub>
</p>
