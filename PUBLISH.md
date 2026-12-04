# Publish LicenseGuard-AI to GitHub

Everything is built, tested and committed locally on `main` (commit `89108bd`).
The only remaining step needs **your** GitHub login — this workspace has no
`gh` session, no `GITHUB_TOKEN`, and no stored git credential for github.com.

Pick either route below. Both end at the same public repository:
**https://github.com/joffinranjith/licenseguard-ai-adaption**

---

## Route A — GitHub CLI (recommended)

```powershell
# 1. Authenticate once. Choose: GitHub.com -> HTTPS -> Login with a web browser
gh auth login

# 2. Create the public repo, wire up `origin`, and push in one shot
gh repo create licenseguard-ai-adaption --public --source=. --remote=origin --push

# 3. Confirm
gh repo view --web
```

If the repo already exists in your account, use the fallback instead:

```powershell
git remote add origin https://github.com/joffinranjith/licenseguard-ai-adaption.git
git push -u origin main
```

---

## Route B — fine-grained personal access token

Use this if you'd rather not do the browser flow.

```powershell
# 1. Create a token with "Repository: Administration + Contents: Read and write"
#    at https://github.com/settings/tokens?type=beta
$env:GH_TOKEN = "<paste-token-here>"

# 2. Same command as Route A — gh picks the token up from the environment
gh repo create licenseguard-ai-adaption --public --source=. --remote=origin --push
```

Or with plain git (create the empty repo on github.com first, then):

```powershell
git remote add origin https://github.com/joffinranjith/licenseguard-ai-adaption.git
git push -u origin main
```

---

## Route C — SSH, if you already have a key

```powershell
git remote add origin git@github.com:joffinranjith/licenseguard-ai-adaption.git
git push -u origin main
```

(Create the empty public repo on github.com first; don't initialise it with a
README, or the push will be rejected as non-fast-forward.)

---

## What gets published

15 files, 2.4 MB:

```
.gitignore
LICENSE                          MIT (code) + CC-BY-4.0 (data)
README.md                        11 sections, both charts, 3 case studies
requirements.txt                 gradio>=4.0.0, matplotlib>=3.7.0
original_dataset.csv             45 seed pairs
adapted_dataset.csv              45 adapted pairs + pipeline metadata
evaluate.py                      4-axis rubric -> evaluation_results.json
evaluation_results.json          committed summary + 5 sample pairs
generate_charts.py               both figures -> assets/
app.py                           Gradio copilot
assets/domain_rubric_comparison.png
assets/adaption_platform_gains.png
screenshots/01_adaption_profile_and_settings.png
screenshots/02_baseline_evaluation_grade_C.png
screenshots/03_measure_tab_after_quality_8_8.png
```

---

## After pushing — suggested repo settings

| Setting | Recommended value |
| :--- | :--- |
| Description | `Licence compliance copilot for OSS, AI model weights & datasets — Adaption Dataset Challenge 2026` |
| Topics | `adaption` `dataset-challenge` `licensing` `open-source` `llm` `gradio` `legal-tech` `ai-governance` |
| About → Website | your Space/HF demo URL, once hosted |
| Include in home page | tick "Releases", "Packages", "Deployments" off for a clean landing |

```powershell
gh repo edit --add-topic adaption,dataset-challenge,licensing,open-source,llm,gradio,legal-tech,ai-governance
gh repo edit --description "Licence compliance copilot for OSS, AI model weights & datasets — Adaption Dataset Challenge 2026"
```

---

## Optional: host the demo so judges can click it

`app.py` is plain Gradio with no secrets, so a Hugging Face Space works with
no code changes:

1. Create a new Space → **Gradio** SDK.
2. Upload `app.py`, `evaluate.py`, `original_dataset.csv`,
   `adapted_dataset.csv`, `evaluation_results.json`, `requirements.txt`, and the
   `assets/` folder.
3. The Space serves the same UI; leave the `ADAPTION_*` env vars unset so it
   uses the local audited knowledge base.

> Note: `screenshots/` and `generate_charts.py` aren't needed for the Space.

---

## When AutoScientist training finishes

Two places need the final numbers — both are clearly marked as pending:

1. **`README.md` → Section 5**, the two tables under
   *AutoScientist model fine-tuning*. Replace the `_pending training
   completion_` cells with the Model ID, winning architecture, final training
   loss, eval loss, and held-out rubric composite.
2. **`.env` / Space secrets**, only if you want live inference in the demo:

   ```
   ADAPTION_API_KEY=<token>
   AUTOSCIENTIST_MODEL_ID=<model-id>
   ADAPTION_API_URL=<endpoint>
   ```

   Never commit these. `.gitignore` already excludes `.env` and `.env.*`.

Then:

```powershell
git add README.md
git commit -m "AutoScientist: append final training metrics and model ID"
git push
```
