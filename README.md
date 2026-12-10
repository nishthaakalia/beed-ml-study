<div align="center">

# BEED ML Study

### Shortcuts and Temporal Leakage in the Bangalore EEG Epilepsy Dataset: a Provenance Audit and Leakage-Aware Benchmark of Lightweight Seizure-Type Classifiers

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-02569B)
![Dataset](https://img.shields.io/badge/data-UCI%20BEED%20(included)-success)
![License](https://img.shields.io/badge/license-MIT-blue)

[![Live results explorer](https://img.shields.io/badge/Live-results%20explorer-2E4FA8?style=for-the-badge&logo=githubpages&logoColor=white)](https://nishthaakalia.github.io/beed-ml-study/)
[![SSRN preprint](https://img.shields.io/badge/Preprint-SSRN%207736139-1F3A8A?style=for-the-badge&logo=readthedocs&logoColor=white)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139)
[![Portfolio website](https://img.shields.io/badge/Portfolio-nishthaakalia.github.io-E8B04A?style=for-the-badge&logo=googlechrome&logoColor=0F1B3D)](https://nishthaakalia.github.io/)

[![Screenshot of the live BEED ML Study results explorer](docs/screenshots/site_top.png)](https://nishthaakalia.github.io/beed-ml-study/)

</div>

> Research work carried out as part of the **6-Month Industrial Training & Certification Program in Artificial Intelligence and Machine Learning**, jointly offered by [IIT Ropar](https://www.iitrpr.ac.in/) and [NIELIT Ropar](https://www.nielit.gov.in/ropar/), under MeitY, Govt. of India.

---

## What I built
This is my research archive for the BEED study, published and maintained by me, **Nishtha Kalia**.

- **Co-authored** the preprint [*Seizure Types or Recording Fingerprints?*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139) (SSRN, 2026), which reports the provenance audit and the leakage-aware benchmark in this repository.
- **Published** the complete research archive: the BEED data, the full pipeline (`Version 1/code_v1/`), manuscripts, supplements, presentations and documentation.
- **Packaged** a reproducible [`quickstart/`](quickstart/) pipeline with `requirements.txt` that re-runs the core finding (random vs blocked evaluation, leakage vs block size) end to end in under a minute, and **ran it on the real data** (results below).
- **Built** an [interactive results explorer](https://nishthaakalia.github.io/beed-ml-study/) (static site, no backend) from the real result files, with a block-size leakage slider, a real-EEG row viewer and a model size/latency table.
- **Documented** the work with an extended `docs/` set and a figure gallery in [`docs/screenshots/`](docs/screenshots/).

## Research highlights
This repository is part of my research portfolio: see **[Research Experience on my profile](https://github.com/nishthaakalia/nishthaakalia#research-experience)** for all my projects and publications.
- Co-authored the preprint [Seizure Types or Recording Fingerprints? A Provenance Audit and Leakage-aware Benchmark of Classifiers on the Bangalore EEG Epilepsy Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139) ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139)).
- Published the research archive, a reproducible quickstart and the [live results explorer](https://nishthaakalia.github.io/beed-ml-study/).
- Research carried out during the joint IIT Ropar × NIELIT Ropar 6-Month Industrial Training and Certification Program in AI & ML.

## Overview
The Bangalore EEG Epilepsy Dataset (BEED, UCI doi:10.24432/C5K33B) is used to report very high seizure-type
classification scores. This study audits the dataset's **provenance** (its healthy class appears to be taken from the
Bonn EEG data), measures **temporal leakage** from row-level random splits, and benchmarks lightweight classifiers
under a **leakage-aware protocol** (grouped/blocked splits with purging, nested tuning, rolling-origin evaluation,
cluster bootstrap).

## Key findings
*(numbers from `Version 2/CHANGES_v2.md` and `Version 1/code_v1/results/`)*

| Item | Result |
|---|---|
| Dataset structure | 8,000 rows, 2,000 per class, 0 duplicate rows; class-0 rows match Bonn segments (16–23 rows per segment) |
| Primary model (pre-specified) | LightGBM on raw values |
| Rolling-origin macro-F1 | **0.748 ± 0.080** (4 classes); **0.677 ± 0.104** (3 seizure types) |
| Blocked CV | **0.777 ± 0.048** / **0.720 ± 0.053** |
| Final-20% hold-out | **0.810** (CI 0.771–0.845) / **0.752** (0.694–0.806) |
| Random row-level split | about **0.98**, inflated by temporal leakage |
| Recording fingerprint (\|x\| only) | 0.720 / 0.648 (LightGBM), about 85–95% of the primary model's above-chance performance |
| Windowed setting (separate) | 0.97 hold-out (CI 0.90–1.00); blocked CV 0.92 / 0.67 |
| CPU footprint | 0.05–0.74 ms per sample (Python); 16 kB–2.3 MB ONNX |

See [`docs/results.md`](docs/results.md).

## Screenshots and figures
All figures were produced by the study code or the quickstart; the page screenshots were taken from the deployed site.

| | |
|---|---|
| ![Hold-out macro-F1 for random and blocked splits](docs/screenshots/study_holdout_bars.png) | ![Macro-F1 versus held-out block size](docs/screenshots/study_block_curve.png) |
| ![Provenance audit: BEED healthy rows match Bonn segments](docs/screenshots/study_provenance.png) | ![Reliability diagrams](docs/screenshots/study_calibration.png) |
| ![Quickstart: random vs blocked macro-F1](docs/screenshots/quickstart_random_vs_blocked.png) | ![Quickstart: 1-NN macro-F1 vs block size](docs/screenshots/quickstart_block_size.png) |
| ![Explorer: leakage versus block size](docs/screenshots/site_explorer_blocksize.png) | ![Explorer: real EEG rows](docs/screenshots/site_explorer_eeg.png) |

## Quickstart
```bash
git clone https://github.com/nishthaakalia/beed-ml-study.git
cd beed-ml-study/quickstart
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python run_quickstart.py            # about 30 s on 8 CPU cores; writes results/ and figures/
python run_quickstart.py --quick    # smoke test
```
Quickstart results on the real BEED file (5 folds, macro-F1, 4 classes; run on 8 CPU cores, see [`quickstart/results/run_log.txt`](quickstart/results/run_log.txt)):

| Model | Random row split | Blocked split + 50-row purge |
|---|---|---|
| kNN (k=1) | 0.989 | 0.711 |
| Random forest | 0.969 | 0.770 |
| Gradient boosting | 0.978 | 0.792 |

The blocked protocol in the quickstart uses temporal order inside each class; the full pipeline additionally groups class-0 rows by Bonn segment, uses nested tuning and cluster bootstrap, so its numbers differ slightly.

Full study pipeline (about 1–1.5 h on 8 CPU cores):
```bash
cd "beed-ml-study/Version 1/code_v1"
pip install -r requirements.txt     # torch CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu
python run_all.py
```
Details: [`docs/reproducing.md`](docs/reproducing.md).

## Live results explorer
[https://nishthaakalia.github.io/beed-ml-study/](https://nishthaakalia.github.io/beed-ml-study/) is a static page (HTML, CSS and JavaScript only; no backend, no sign-up). Its data file is built from the real result CSVs by [`web/build_data.py`](web/build_data.py).

## Repository structure
```
index.html, web/              static results explorer (GitHub Pages)
quickstart/                   reproducible quickstart pipeline, requirements.txt, results and figures
IJCRT/                        journal-format paper, supplement, cover letter, figures, notes
Version 1/
  code_v1/                    full pipeline: run_all.py, src/beed/, data/, results/, figures/, analysis.ipynb, manuscript/
  paper_v1/                   review (anonymised) and camera-ready manuscripts
  supplementary_v1/           supplement and code archive S1
  presentation_v1/            conference deck and speaker notes
Version 2/
  paper_v2/, supplementary_v2/ (incl. extended-analysis code archive), presentation_v2/, cover_letter/, explainer_v2/
docs/                         extended documentation and screenshots
```

## Documentation
| Page | Contents |
|---|---|
| [docs/data.md](docs/data.md) | BEED and Bonn data, structure, provenance, licences |
| [docs/methodology.md](docs/methodology.md) | Groups, protocols, models, statistics |
| [docs/results.md](docs/results.md) | Headline results and result files |
| [docs/reproducing.md](docs/reproducing.md) | Environment, stages, commands |
| [docs/versions.md](docs/versions.md) | What Version 1, Version 2 and IJCRT contain |
| [docs/faq.md](docs/faq.md) | FAQ and limitations |

## Papers

- [Seizure Types or Recording Fingerprints? A Provenance Audit and Leakage-aware Benchmark of Classifiers on the Bangalore EEG Epilepsy Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139), 2026. *(this project)*
- [Memorised, Not Diagnosed? Auditing Near-duplicate Leakage, Calibration and Explanation Faithfulness in Brain Tumour MRI Classification](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736020). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736020), 2026.
- [Seizure Types or Recording Fingerprints? A Provenance Audit and Leakage-aware Benchmark of Classifiers on the Bangalore EEG Epilepsy Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736139), 2026.
- [Leakage Hidden Behind the Ceiling? Equivalence, Conformal Reliability and Data Efficiency on the UCI TCGA Pan-Cancer RNA-Seq Dataset](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178). [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7736178), 2026.
- [An Integrated Responsible AI Framework for Fairness, Interpretability, and Ethical Governance: A Provenance-Anchored, Auditable Evaluation on the UCI Adult Benchmark](https://zenodo.org/records/23959426). [Zenodo](https://zenodo.org/records/23959426), 2026.
- [From Rule-Based Systems to Retrieval-Augmented LLMs: A Comparative Review of AI Approaches for Maize Pest and Disease Management in Punjab](https://ceapress.org/index.php/cpgdpe/article/view/428). [Cadernos de Pós-Graduação em Direito Político e Econômico](https://ceapress.org/index.php/cpgdpe/article/view/428), 2026.
- [Wind-Aware Multi-Agent UAV Coordination for Targeted Pesticide Application: A Chemical Exposure and Occupational Health Risk Assessment for Fall Armyworm Management in Spring Maize, Punjab](https://jchr.org/index.php/JCHR/article/view/16788). [Journal of Chemical Health Risks](https://jchr.org/index.php/JCHR/article/view/16788), 2026.

## Citation

**Author · Profile:** [Nishtha Kalia](https://github.com/nishthaakalia)
See [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## Licence
Code and documentation: MIT © 2026 Nishtha Kalia. Datasets remain under their original licences (see `docs/data.md`).

## Other repositories by Nishtha Kalia

| Repository | Description | Live |
|---|---|---|
| [nishthaakalia](https://github.com/nishthaakalia/nishthaakalia) | My GitHub profile: Computer Vision & medical imaging AI portfolio, projects, publications and preprints | [profile](https://github.com/nishthaakalia) |
| [nishthaakalia.github.io](https://github.com/nishthaakalia/nishthaakalia.github.io) | Portfolio website: Computer Vision & Deep Learning Engineer (Medical Imaging AI), projects, research and publications | [Open](https://nishthaakalia.github.io/) |
| [brain-tumor-mri-classification](https://github.com/nishthaakalia/brain-tumor-mri-classification) | Brain tumour MRI classification (glioma, meningioma, pituitary, no tumour): near-duplicate leakage audit, calibrated EfficientNet-B0, 6 sanity-checked XAI methods, in-browser ONNX demo | [Open](https://nishthaakalia.github.io/brain-tumor-mri-classification/) |
| [beed-ml-study](https://github.com/nishthaakalia/beed-ml-study) | Bangalore EEG Epilepsy Dataset (BEED): provenance audit, temporal-leakage analysis and leakage-aware benchmark of seizure-type classifiers, with an interactive results explorer | [Open](https://nishthaakalia.github.io/beed-ml-study/) |
| [pan-cancer-classification](https://github.com/nishthaakalia/pan-cancer-classification) | Pan-cancer tumour-type classification on UCI TCGA RNA-Seq: leakage, equivalence, calibration, conformal reliability and data efficiency, with an interactive results explorer | [Open](https://nishthaakalia.github.io/pan-cancer-classification/) |
| [potato-leaf-disease-yolo11](https://github.com/nishthaakalia/potato-leaf-disease-yolo11) | Potato leaf disease classification (early blight, late blight, healthy) with YOLO11n-cls on PlantVillage: leakage-checked group split, 99.69% held-out test top-1, Grad-CAM explanations and an interactive explorer | [Open](https://nishthaakalia.github.io/potato-leaf-disease-yolo11/) |
| [responsible-ai-uci-adult](https://github.com/nishthaakalia/responsible-ai-uci-adult) | Responsible AI audit on UCI Adult: fairness with bootstrap CIs, SHAP/LIME/permutation explanation audit, governance crosswalk | — |
| [Agentic-Engineering-Ebook](https://github.com/nishthaakalia/Agentic-Engineering-Ebook) | *Agentic Engineering*: a practical notebook-book on building secure, human-centred multi-tenant SaaS with AI coding agents (my role: contributor) | — |
