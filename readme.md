# WikipediaGenderAnalyzer

Pipeline for analyzing Wikipedia revision histories with a focus on **gender-related sentence changes** and **bias indicators**. The project includes:

- Extraction from Wikipedia dumps (`pages-meta-history`) into a SQLite database (streaming/SAX, multiprocessing)
- Gender/bias analysis of sentence modifications (heuristics + patterns + vandalism flags)
- Corpus building & labeling workflow (optionally with zero-shot NLI via Hugging Face Transformers)
- Training a SentenceTransformer-based model with **interpretable subvectors**
- Streamlit dashboard for exploration & reporting

---

## Quickstart

### 1) Setup

**Prerequisites**
- Python (recommended: 3.10+; this project is also used with 3.12)
- Enough disk (SQLite DB can become very large) and RAM (Wikipedia dumps are huge)

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# NLTK tokenizer (needed for sentence splitting)
python -c "import nltk; nltk.download('punkt')"
```

Optional (recommended for faster NLI scoring in `corpus_builder.py`):
```bash
pip install datasets
```

### 2) Process a Wikipedia dump (Pass 1: Extraction)

Minimal test run (small subset, fast to validate):
```bash
python main.py --extract-sentences --max-dumps 1 --max-pages 200 --workers 2
```

Notes:
- `--extract-sentences` is **required** if you want to run the gender-change analysis later.
- The default dump URL is set in `main.py` (currently `https://dumps.wikimedia.org/enwiki/20251201/`) and can be overridden:
  ```bash
  python main.py --extract-sentences --base-url https://dumps.wikimedia.org/enwiki/20250201/
  ```
- The CLI exposes `--extension .bz2|.7z`, but the processor currently implements `.bz2` parsing; use `.bz2`.

### 3) Gender change analysis (Pass 2)

```bash
python analyze_gender_changes.py --db wikipedia_analysis.db --filter-mode precision --min-relevance 0.5 --results-dir ./results
```

Optional: generate a PCA-based bias report (projections):
```bash
python analyze_gender_changes.py --db wikipedia_analysis.db --enable-bias-report --bias-model-name sentence-transformers/all-MiniLM-L6-v2
```

### 4) Build a corpus (Pool -> (Auto-)Label -> Export)

Typical workflow:
```bash
# Merge pools from CSV exports (results/gender_changes*_clean.csv)
python corpus_builder.py --action combine --csv-dir ./results --output-dir ./corpus

# Optional: zero-shot NLI scoring (Hugging Face)
python corpus_builder.py --action classify --model nli --nli-model base --output-dir ./corpus

# Auto-labeling (patterns + optional NLI)
python corpus_builder.py --action auto-label --use-nli --output-dir ./corpus

# Interactive manual labeling (if needed)
python corpus_builder.py --action label --output-dir ./corpus
```

### 5) Train the model (subvectors)

```bash
python training_pipeline.py --corpus-dir ./corpus --output-dir ./models --embedding-model small --epochs 3 --analyze
```

### 6) Evaluate on mini-gold

```bash
python evaluate_on_gold.py --model-path models/run_3b20bfb9/model --gold-file corpus_gold/labeled_pool.json --output results/mini_gold_eval.json
```

### 7) Start the dashboard

```bash
streamlit run wikipedia_dashboard.py
```

---

## Pipeline details

### Stage A: Dump extraction (`main.py`, `dump_processor.py`, `tag_handler.py`)

**Goal:** Stream Wikipedia `pages-meta-history` dumps, parse revisions, extract tags, and store sentence changes.

**Key CLI flags (`main.py`)**
- `--dump-dir`: download directory (`./dumps`)
- `--db-path`: SQLite DB path (`./wikipedia_analysis.db`)
- `--extract-sentences`: extract sentence changes (required for gender analysis)
- `--max-dumps`, `--max-pages`, `--max-revisions`: limits for testing/debugging
- `--workers`: multiprocessing (auto if unset)
- `--biography-only`: process only biographies (via `gender_tag_handler.py` / `BiographyDetector`)
- `--base-url`: dump base URL (Wikimedia dumps)

**Output:** `wikipedia_analysis.db` (tables include `sentence_changes`, `article_metadata`, `tags`, ...)

### Stage B: Gender change analysis (`analyze_gender_changes.py`, `gender_processor.py`)

**Goal:** Filter and enrich gender-relevant edits from `sentence_changes` (only `change_type = modification`).

The analysis writes to `gender_changes` (among others):
- `change_type` (e.g. `bias_introduced`, `bias_removed`, `pronoun_change`, ...)
- `relevance_score` and signal details (JSON)
- `is_vandalism` + `vandalism_reason`
- `article_gender` / `is_biography` (from `article_metadata`)

**Filter modes**
- `precision`: strict (fewer but cleaner candidates)
- `balanced`: middle ground
- `recall`: more candidates (more noise)

**CSV exports**
After a run, versioned CSVs are created in `./results`:
- `gender_changes<N>.csv` (includes vandalism)
- `gender_changes<N>_clean.csv` (excludes vandalism)

### Stage C: Corpus building & labeling (`corpus_builder.py`)

**Goal:** Build a consistent training/eval pool across multiple analysis runs.

Typical artifacts in `--output-dir`:
- `combined_pool.json`: merged + deduplicated
- `filtered_pool.json`: after quality filters
- `classified_pool.json`: with NLI scores/labels (optional)
- `labeled_pool.json`: (auto-)labeled and/or manually curated

**Actions (CLI)**
- `combine`: merge CSVs
- `filter`: quality filtering (`--filter-mode strict|balanced|recall`)
- `classify`: `--model nli|heuristic` (for `nli` -> Transformers pipeline)
- `auto-label`: apply rules (patterns +/- NLI) for auto_positive/auto_negative
- `label`: interactive manual labeling
- `export`: export as `jsonl`, `csv`, or `huggingface`
- `stats`: pool statistics
- `import-gold`: re-apply curated labels to a newly built pool

Notes:
- Disable GPU for NLI: `--no-gpu`
- NLI model sizes: `--nli-model base|large|bart|xlarge` (VRAM requirements increase with size)

### Stage D: Training (interpretable subvectors) (`training_pipeline.py`)

**Goal:** Train a SentenceTransformer-based model whose embedding is decomposed into interpretable subspaces (subvectors).

Default subvectors:
- `gender_polarity`
- `bias_direction`
- `content_similarity`

Outputs:
- `models/run_<id>/model/` (trained model)
- `models/run_<id>/training_config.json`
- optional `subvector_analysis_report.json` + `subvector_visualization.png` when using `--analyze`

### Stage E: Evaluation on mini-gold (`evaluate_on_gold.py`)

This project evaluates embeddings via a **linear probe classifier** (logistic regression) on features derived from (sub-)embeddings.

Modes:
- `corpus-probe`: train probe on corpus split, then evaluate on gold
- `gold-cv`: cross-validation only on gold (useful if you have no/limited corpus labels)

### Stage F: Dashboard (`wikipedia_dashboard.py`)

Streamlit UI for:
- tag/edit analysis
- exploration of `gender_changes` including pattern/signal details
- corpus and labeling statistics
- model/subvector analysis and visualization (if models are present)

---

## SQLite database: key tables

The database is initialized/migrated by `dump_processor.py`. Key tables:

- `processed_dumps`: processed dump tracking
- `tags`: tag frequencies per dump
- `tagged_revisions`: revisions with extracted tags
- `sentence_changes`: sentence-level diffs (add/delete/modify), including similarity
- `article_metadata`: `is_biography`, `article_gender`, `first_revision_id`, ...
- `gender_changes`: output of the gender analysis (Pass 2)

Quick check:
```bash
python -c "import sqlite3; c=sqlite3.connect('wikipedia_analysis.db'); print(c.execute('select count(*) from sentence_changes').fetchone());"
```

---

## Optional tools

### Wikidata gender migration (`wikidata_gender_migration.py`)

If `article_metadata.article_gender` is missing, you can fetch it from Wikidata (P21):
```bash
python wikidata_gender_migration.py --db wikipedia_analysis.db --batch-size 50 --delay 0.5
```

---

## Typical folders / artifacts

```
./dumps/                 # Wikipedia dump files (download/cache)
./results/               # CSV exports, bias reports, eval outputs
./corpus/                # pools (combined/filtered/classified/labeled)
./corpus_gold/           # mini-gold / curated labels
./models/                # training runs (run_<id>/...)
./wikipedia_analysis.db  # SQLite database (can become very large)
```

---

## Troubleshooting

**NLTK error ("punkt not found")**
- `python -c "import nltk; nltk.download('punkt')"`

**RAM / performance**
- Test with `--max-pages` / `--max-revisions`
- Reduce `--workers` (multiprocessing scales RAM usage)

**GPU OOM (NLI or embeddings)**
- For NLI: `corpus_builder.py ... --no-gpu` or use a smaller `--nli-model`
- For embeddings: use a smaller SentenceTransformer (e.g. `all-MiniLM-L6-v2`)

**Missing dependencies**
- Reinstall: `pip install -r requirements.txt`

**Hugging Face cache/symlink warning (Windows)**
- Disable warning: `HF_HUB_DISABLE_SYMLINKS_WARNING=1`

---

## Code map (where to look)

- Tag parsing & sentence diffing: `tag_handler.py` (constants: `MAX_TEXT_SIZE`, `FUZZY_MATCH_THRESHOLD`, `MEMORY_CHECK_INTERVAL`)
- Dump orchestration/DB: `dump_processor.py` (e.g. `DB_COMMIT_THRESHOLD`, indices, WAL settings)
- Gender heuristics/patterns: `gender_processor.py` (vocabulary + `bias_patterns`)
- Corpus workflow: `corpus_builder.py`
- Training/eval: `training_pipeline.py`, `evaluate_on_gold.py`
- UI: `wikipedia_dashboard.py`

