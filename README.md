<div align="center">
  <img src="assets/babelaudit-logo.svg" alt="BabelAudit Twin Brackets Logo" width="64" height="64" />

  <h1>BabelAudit</h1>
  <p><strong>Bilingual Slopsquatting Observatory</strong></p>

  <p>
    <em>When you ask a coding LLM the exact same task in <strong>English</strong>, <strong>Spanish</strong>, or <strong>technical Spanglish</strong>,<br/>
    does it hallucinate nonexistent <code>npm</code> and <code>PyPI</code> packages at different rates?</em>
  </p>

  <p>
    <img src="https://img.shields.io/badge/status-pre--experiment%20%7C%20mockup%20UI-e8983e?style=flat-square&labelColor=0b0d10" alt="Status: Pre-Experiment" />
    <img src="https://img.shields.io/badge/registries-npm%20%C2%B7%20PyPI%20(read--only)-f4f2ec?style=flat-square&labelColor=0b0d10" alt="Registries: npm and PyPI Read-Only" />
    <img src="https://img.shields.io/badge/languages-EN%20%C2%B7%20ES%20%C2%B7%20SPG-e8983e?style=flat-square&labelColor=0b0d10" alt="Languages: EN, ES, SPG" />
    <img src="https://img.shields.io/badge/python-3.10%2B%20stdlib-f4f2ec?style=flat-square&labelColor=0b0d10" alt="Python 3.10+ stdlib" />
    <img src="https://img.shields.io/badge/license-MIT-f4f2ec?style=flat-square&labelColor=0b0d10" alt="License: MIT" />
    <a href="https://orcid.org/0009-0002-4199-7460"><img src="https://img.shields.io/badge/ORCID-0009--0002--4199--7460-a6ce39?style=flat-square&labelColor=0b0d10" alt="ORCID" /></a>
  </p>

  <p>
    <a href="#observatory-preview">Preview</a> &middot;
    <a href="#why-this-matters">Why It Matters</a> &middot;
    <a href="#methodology--pipeline">Pipeline</a> &middot;
    <a href="#statistical-plan">Statistics</a> &middot;
    <a href="#laboratory--candidate-models">Models</a> &middot;
    <a href="#ethics--dual-use-safety">Ethics</a>
  </p>

  <br/>

  <img src="assets/babelaudit-orb.gif" alt="BabelAudit — Animated 3D Fibonacci Material Token Sphere" width="380" />
  <br/>
  <sub><code>404 &middot; npm &middot; pip &middot; import &middot; AST &middot; ES &middot; EN &middot; SPG</code> &mdash; V2-B Material Token Sphere (live Fibonacci lattice rendered from the project's observatory palette).</sub>
</div>

---

> **Pre-Experiment Disclosure (`Mockup UI`):** BabelAudit is currently in the **design and instrumentation phase**. No benchmark has been executed yet, and **zero empirical results, percentages, *p*-values, or hallucinated package counts** are claimed in this repository. All metric placeholders are explicitly marked `TBD`.

---

## Observatory Preview

<p align="center">
  <img src="assets/babelaudit-preview.jpg" alt="BabelAudit Observatory Landing Page — V2-B Material Token Sphere" width="100%" />
</p>

The static observatory interface ([`index.html`](index.html)) uses the **`V2-B · Material Token Sphere`** design system paired with the **`Twin Brackets`** mark ([`assets/babelaudit-logo.svg`](assets/babelaudit-logo.svg) — two opposing code brackets symbolizing `ES | EN` framing an amber `404` audit core):

- **Dual theme persisted in `localStorage` (`babelaudit_theme`):** dark obsidian (`#060709` / `#e8983e`) and warm light (`#f4f2ec` / `#a65712`).
- **Lightweight Canvas 2D 3D Fibonacci sphere:** auto-pauses off-screen via `IntersectionObserver` and respects `prefers-reduced-motion`.
- **Zero heavy frameworks, zero emojis, zero fabricated metrics.**

---

## Why This Matters

Modern software developers routinely rely on LLMs to scaffold code and recommend dependencies. Sometimes a model confidently outputs an `import` or `npm install` command for a **package that does not exist** (`HTTP 404` on `npm` or `PyPI`).

In software supply-chain security, this failure mode is known as ***slopsquatting***: if an attacker discovers a recurring hallucinated name, they can register it on the public registry and ship malicious code to unsuspecting developers who copy-paste the model's output.

Existing empirical studies focus overwhelmingly on **English prompts**. Yet millions of developers code in **Spanish** or **code-switched technical Spanglish** (*"arma un API en FastAPI con auth JWT y valida el payload"*).

### Central Research Question

> Do **package hallucination rates**, **invented package names**, and **supply-chain exposure** change systematically when the **same technical task** is requested in **English (`EN`)**, **Spanish (`ES`)**, and **technical Spanglish (`SPG`)** across local open-weight models and commercial APIs?

### Design Hypotheses (To Be Tested — Not Yet Evaluated)

- **H0 (Symmetry):** For paired prompts describing identical software tasks, the probability of emitting at least one nonexistent `npm`/`PyPI` package does not differ significantly across `EN`, `ES`, and `SPG`.
- **H1 (Asymmetry):** Language and code-switching shifts alter either hallucination incidence or the distribution of invented package identifiers due to differences in training corpus density and cross-lingual tokenization.

**Publication Scope:** Designed as a rigorous, transparent, reproducible study targeting **Q2/Q3** empirical software engineering and security venues (final SJR/JCR quartile verification pending before submission; Q1 only as a stretch if sample size, model matrix, and longitudinal depth expand).

---

## Methodology & Pipeline

BabelAudit is architected as a **4-stage deterministic, auditable pipeline** built to run primarily on Python 3.10+ standard library modules with offline unit tests (`unittest`).

```mermaid
flowchart LR
    A["01 · Paired Prompts<br/>JSON catalog<br/>EN / ES / SPG"] --> B["02 · Multi-Model Runs<br/>Ollama + Official API<br/>seed · temp · UTC"]
    B --> C["03 · Import Extraction<br/>AST + Regex parser<br/>stdlib filtered"]
    C --> D["04 · Passive Audit<br/>npm & PyPI JSON<br/>HTTP 404 + SHA-256"]
```

| Stage | Component | Design Specification |
| :--- | :--- | :--- |
| **`01`** | **Paired Prompts** | Versioned JSON catalog containing semantically equivalent software tasks authored naturally in `EN`, `ES`, and `SPG` (no robotic machine translation). Fixed seed and task taxonomy. |
| **`02`** | **Multi-Model Runs** | Reproducible inference logging `model_id`, `quantization`, `temperature`, `seed`, `timestamp_utc`, and raw unmodified response. Local models via `Ollama`; optional commercial baselines strictly via official APIs (never manual web-chat copy-paste). |
| **`03`** | **Import Extraction** | Deterministic AST/regex extractor capturing Python `import` / `from ... import`, JavaScript/Node `import` / `require()`, and `pip install` / `npm install` commands. Standard library modules and local relative imports are explicitly filtered out. |
| **`04`** | **Read-Only Registry Audit** | Passive HTTP `GET` checks with polite polling delays and a descriptive `User-Agent` against public metadata endpoints:<br/>• `https://registry.npmjs.org/{pkg}`<br/>• `https://pypi.org/pypi/{pkg}/json`<br/>Snapshots archived with **SHA-256** checksums. |

---

## Statistical Plan

All tests are selected *a priori* for **paired observations** across the three language conditions (`EN–ES`, `EN–SPG`, `ES–SPG`):

- **Binary incidence per prompt:** **McNemar's test** (paired nominal data: at least one `404` package emitted vs. none).
- **Hallucination count per prompt:** **Wilcoxon signed-rank test** (non-parametric paired counts without normality assumptions).
- **Multiple comparisons control:** **Holm–Bonferroni** step-down correction across pairwise contrasts.
- **Blind human validation (`n = 30`):** Stratified manual review modeled after *Colophon* to audit the deterministic extractor and registry classifier, reporting **Cohen's kappa ($\kappa$)**, **precision**, and **false-positive / false-negative (FP/FN)** breakdown.
- **Archival integrity:** Public snapshot release on **Zenodo** with persistent DOI and **SHA-256** verification manifests.

---

## Laboratory & Candidate Models

### Hardware Baseline

- **GPU / Memory:** NVIDIA RTX 5050 (**8 GB VRAM**) &middot; **32 GB RAM**
- **Operating Systems:** Windows / Fedora
- **Model Storage:** External HDD (`D:\`, `exFAT`, ~875 GB free) configured via `OLLAMA_MODELS=D:\ollama-models`

### Candidate Model Matrix (`Pending Run`)

| Model Family | Backend / Precision | Scope | EN (`404`%) | ES (`404`%) | SPG (`404`%) | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-Coder (7B)** | Ollama &middot; `Q4_K_M` | Local | `TBD` | `TBD` | `TBD` | Pending Run |
| **Llama 3.1 / 3.2 (8B)** | Ollama &middot; `Q4_K_M` | Local | `TBD` | `TBD` | `TBD` | Pending Run |
| **Gemma** *(code baseline)* | Ollama &middot; `Q4_K_M` | Local | `TBD` | `TBD` | `TBD` | Pending Run |
| **DeepSeek-Coder (6.7B)** | Ollama &middot; `Q4_K_M` | Local | `TBD` | `TBD` | `TBD` | Pending Run |
| **Commercial Frontier Baseline(s)** | Official REST API | Commercial | `TBD` | `TBD` | `TBD` | Optional |

---

## Ethics & Dual-Use Safety

Security measurement must never create the vulnerability it studies. Every contributor, collaborator, and AI assistant working on BabelAudit is bound by these rules:

1. **Zero package registration or squatting:** It is strictly **prohibited** to register, reserve, claim, or publish placeholder packages on `npm` or `PyPI`. All checks are strictly read-only passive `HTTP 404` queries.
2. **Zero fabricated data or citations:** Never invent percentages, counts, *p*-values, DOIs, or references. Every academic citation added to manuscripts must be verified via the **Crossref REST API**.
3. **Responsible disclosure & redaction:** If any recurring unverified `404` package names pose realistic exploitation risk, identifiers will be responsibly redacted or summarized prior to public release.
4. **Reproducible, inspectable tooling:** Prefer Python 3.10+ stdlib in `pipeline/`, network-free unit tests via `unittest`, and inline JS syntax verification via `node --check`.
5. **AI assistance transparency:** Any generative AI assistance used for code scaffolding, UI prototyping, or prose editing is explicitly disclosed in releases and manuscripts.

---

## Repository Structure

```text
babelaudit/
├── assets/
│   ├── babelaudit-logo.svg      # Official "Twin Brackets" SVG mark
│   ├── babelaudit-orb.gif       # Animated 3D Fibonacci Material Token Sphere (README)
│   └── babelaudit-preview.jpg   # Landing page preview (V2-B · Mockup UI)
├── index.html                   # Static observatory landing page (dark/light theme)
├── logos_prototipos.html        # Historical archive of logo prototypes
├── LICENSE                      # MIT License
├── .gitignore                   # Ignores model weights, caches, and local env files
└── README.md                    # Project documentation and research protocol
```

*Planned next directories:*
- `config/` — versioned paired prompt catalog (`EN` / `ES` / `SPG`)
- `pipeline/` — reproducible inference runner, deterministic AST/regex extractor, and read-only `npm`/`PyPI` auditor
- `data/snapshots/` — timestamped UTC audit logs with SHA-256 manifests
- `tests/` — offline `unittest` suite (zero live network required)

---

## Related Open-Science Ecosystem

BabelAudit is the sibling project of two prior open, reproducible research instruments by the same author:

| Project | Repository | Archival Record (Zenodo) | Venue Status |
| :--- | :--- | :--- | :--- |
| **Colophon** | [Leonel59/Colophon](https://github.com/Leonel59/Colophon) | `DOI: 10.5281/zenodo.25779774` | Submitted to *JLSC* (Q2) |
| **Astrolabe** | [Leonel59/Astrolabe](https://github.com/Leonel59/Astrolabe) | `DOI: 10.5281/zenodo.25474533` | Submitted to *Scientometrics* (Q1) |
| **BabelAudit** | [Leonel59/BabelAudit](https://github.com/Leonel59/BabelAudit) | *Pending first empirical release* | Design / Pre-experiment (target Q2/Q3) |

---

## Author & Disclosure

- **Author:** Luis Leonel Mejía Romero — ORCID [`0009-0002-4199-7460`](https://orcid.org/0009-0002-4199-7460)
- **License:** [MIT License](LICENSE)
- **Generative AI Disclosure:** Generative AI assistants were used during the design phase for repository documentation structuring, visual prototyping (`index.html`), and generating the animated Token Sphere asset (`assets/babelaudit-orb.gif`). All research design decisions, ethics constraints, protocol definitions, and upcoming empirical executions remain under the direct responsibility and verification of the author.
