#!/usr/bin/env python3
"""
Wikipedia Gender Bias Analysis Dashboard

An interactive Streamlit dashboard for visualizing and analyzing:
- Wikipedia edit histories and NPOV changes
- Gender bias corpus statistics and patterns
- Trained model evaluation with interpretable subvectors
- Embedding space exploration

For Master's Thesis: Automatic Identification of Gender-Specific Changes
in Wikipedia Article Revisions
"""

# Suppress torch/streamlit compatibility warnings (must be before imports)
import os
import warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*torch.classes.*")
warnings.filterwarnings("ignore", message=".*no running event loop.*")

import streamlit as st
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import json
import difflib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from wordcloud import WordCloud
import numpy as np
from datetime import datetime
import time
import base64
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
from typing import Any, Dict, List

# Optional imports for ML features
try:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    # Import torch before sentence_transformers to avoid path issues
    import torch
    from sentence_transformers import SentenceTransformer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Page config
st.set_page_config(
    layout="wide",
    page_title="Wikipedia Gender Bias Analysis",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling (works with both light and dark mode)
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .bias-introduced {
        background-color: #5c1a1a;
        color: #ffcccc;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ff4444;
    }
    .bias-removed {
        background-color: #1a4d1a;
        color: #ccffcc;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #44aa44;
    }
    .neutral-change {
        background-color: #2d2d2d;
        color: #e0e0e0;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #888888;
    }
    .pattern-tag {
        display: inline-block;
        background-color: #3730a3;
        color: #e0e7ff;
        padding: 2px 8px;
        border-radius: 12px;
        margin: 2px;
        font-size: 0.85rem;
    }
    .highlight-word {
        background-color: #fef08a;
        color: #333;
        padding: 1px 4px;
        border-radius: 3px;
    }
    /* Label colors for corpus browser */
    .label-positive {
        background-color: #5c1a1a;
        color: #ffcccc;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ff4444;
    }
    .label-negative {
        background-color: #1a4d1a;
        color: #ccffcc;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #44aa44;
    }
</style>
""", unsafe_allow_html=True)

# Constants
DB_PATH = "wikipedia_analysis.db"
CORPUS_DIR = Path("corpus")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
CORPUS_GOLD_DIR = Path("corpus_gold")

# Bias pattern descriptions for tooltips
BIAS_PATTERNS = {
    'diminutive': 'Use of diminishing language (e.g., "young woman", "little girl")',
    'appearance_focus': 'Emphasis on physical appearance over achievements',
    'emotional_attribution': 'Attributing emotional characteristics (e.g., "hysterical")',
    'sexualization': 'Sexual or objectifying language',
    'double_standards': 'Different standards for same behavior (e.g., "bossy" vs "assertive")',
    'role_stereotypes': 'Traditional gender role assumptions',
    'family_focus': 'Emphasis on family/relationships over career',
    'masculine_defaults': 'Assuming male as default',
    'passive_voice_women': 'Using passive voice more for women',
    'achievement_attribution': 'Attributing success to luck vs skill',
    'relationship_framing': 'Defining women through relationships',
    'professional_titles': 'Inconsistent use of professional titles',
    'age_references': 'Age mentioned more for women',
    'appearance_adjectives': 'Appearance-related adjectives',
    'competence_questioning': 'Questioning competence implicitly',
    'domestic_associations': 'Associating with domestic sphere',
    'emotional_language': 'Emotional vs neutral language',
    'gendered_occupations': 'Gender-stereotyped job references',
    'marital_status': 'Emphasizing marital status',
    'physical_descriptions': 'Physical descriptions unrelated to topic',
    'victimization_framing': 'Framing as victim rather than agent'
}

# =============================================================================
# Data Loading Functions
# =============================================================================

@st.cache_data(ttl=3600)
def get_table_count(table_name: str) -> int:
    """Efficiently get row count for a table without loading all data"""
    if not os.path.exists(DB_PATH):
        return 0
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        count = cursor.fetchone()[0]
    except:
        count = 0
    finally:
        conn.close()
    return count

@st.cache_data(ttl=3600)
def get_dumps_processed() -> int:
    """Get the number of processed dumps from the database"""
    if not os.path.exists(DB_PATH):
        return 0
    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM processed_dumps")
        count = cursor.fetchone()[0]
    except:
        count = 0
    finally:
        conn.close()
    return count

@st.cache_data(ttl=3600)
def load_tagged_revisions(limit: int = 10000):
    """Loads a sample of tagged revisions from the database

    Args:
        limit: Maximum number of rows to load (default 10000 for memory safety)
    """
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        # Load most recent rows (fast - no full table scan)
        # tagged_revisions has no 'id' column, use rowid instead
        query = f"SELECT rowid, * FROM tagged_revisions ORDER BY rowid DESC LIMIT {limit}"
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        st.warning(f"Error loading revisions: {e}")
        df = pd.DataFrame()
    finally:
        conn.close()
    if not df.empty:
        df['tags_list'] = df['tags'].apply(lambda x: json.loads(x) if x else [])
    return df

@st.cache_data(ttl=3600)
def load_sentence_changes(limit: int = 10000):
    """Loads a sample of sentence changes from the database

    Args:
        limit: Maximum number of rows to load (default 10000 for memory safety)
    """
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        # Load most recent rows (fast - no full table scan)
        # This is much faster than random sampling on 70M rows
        query = f"SELECT * FROM sentence_changes ORDER BY id DESC LIMIT {limit}"
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        st.warning(f"Error loading sentence changes: {e}")
        df = pd.DataFrame()
    finally:
        conn.close()
    if not df.empty:
        df['tags_list'] = df['tags'].apply(lambda x: json.loads(x) if x else [])
    return df

def load_sentence_changes_page(page: int, page_size: int = 50):
    """Loads a specific page of sentence changes for dynamic browsing

    Args:
        page: Page number (1-indexed)
        page_size: Number of rows per page
    """
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        offset = (page - 1) * page_size
        query = f"SELECT * FROM sentence_changes ORDER BY id DESC LIMIT {page_size} OFFSET {offset}"
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        df = pd.DataFrame()
    finally:
        conn.close()
    if not df.empty:
        df['tags_list'] = df['tags'].apply(lambda x: json.loads(x) if x else [])
    return df

def load_tagged_revisions_page(page: int, page_size: int = 50):
    """Loads a specific page of tagged revisions for dynamic browsing

    Args:
        page: Page number (1-indexed)
        page_size: Number of rows per page
    """
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        offset = (page - 1) * page_size
        query = f"SELECT rowid, * FROM tagged_revisions ORDER BY rowid DESC LIMIT {page_size} OFFSET {offset}"
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        df = pd.DataFrame()
    finally:
        conn.close()
    if not df.empty:
        df['tags_list'] = df['tags'].apply(lambda x: json.loads(x) if x else [])
    return df

@st.cache_data(ttl=3600)
def load_gender_changes():
    """Loads gender-specific changes from the database"""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        query = "SELECT * FROM gender_changes"
        df = pd.read_sql_query(query, conn)
    except:
        df = pd.DataFrame()
    conn.close()
    return df

@st.cache_data(ttl=3600)
def load_corpus_data():
    """Loads the labeled corpus for training"""
    corpus_files = {
        'labeled_pool': CORPUS_DIR / 'labeled_pool.json',
        'classified_pool': CORPUS_DIR / 'classified_pool.json',
        'combined_pool': CORPUS_DIR / 'combined_pool.json',
        'train': CORPUS_DIR / 'gender_bias_train.json',
        'test': CORPUS_DIR / 'gender_bias_test.json',
        'validation': CORPUS_DIR / 'gender_bias_validation.json'
    }

    data = {}
    for name, path in corpus_files.items():
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                data[name] = json.load(f)
        else:
            data[name] = []

    return data

@st.cache_data(ttl=3600)
def load_model_results():
    """Loads trained model results and analysis reports"""
    results = {}

    # Find all model runs
    if MODELS_DIR.exists():
        for model_dir in MODELS_DIR.iterdir():
            if model_dir.is_dir():
                model_name = model_dir.name
                results[model_name] = {}

                # Load training config
                config_path = model_dir / 'training_config.json'
                if config_path.exists():
                    with open(config_path, 'r') as f:
                        results[model_name]['config'] = json.load(f)

                # Load subvector analysis
                analysis_path = model_dir / 'subvector_analysis_report.json'
                if analysis_path.exists():
                    with open(analysis_path, 'r') as f:
                        results[model_name]['analysis'] = json.load(f)

                # Load subvector config
                subvector_config_path = model_dir / 'model' / 'subvector_config.json'
                if subvector_config_path.exists():
                    with open(subvector_config_path, 'r') as f:
                        results[model_name]['subvector_config'] = json.load(f)

                # Check for visualization
                viz_path = model_dir / 'subvector_visualization.png'
                if viz_path.exists():
                    results[model_name]['visualization_path'] = str(viz_path)

    return results


@st.cache_data(ttl=3600)
def load_gold_labeled_pool() -> List[Dict[str, Any]]:
    """Load manually labeled mini-gold pool (if present)."""
    path = CORPUS_GOLD_DIR / "labeled_pool.json"
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _infer_model_run_id(model_path: str) -> str:
    """Infer run_id (models/<run_id>/...) from a stored model path."""
    if not model_path:
        return ""
    mp = str(model_path).replace("\\", "/")
    parts = [p for p in mp.split("/") if p]
    if "models" in parts:
        i = parts.index("models")
        if i + 1 < len(parts):
            return parts[i + 1]
    return ""


@st.cache_data(ttl=60)
def load_mini_gold_results() -> Dict[str, List[Dict[str, Any]]]:
    """Load mini-gold evaluation outputs from ./results (evaluate_on_gold.py)."""
    results_by_run: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    if not RESULTS_DIR.exists():
        return {}

    for path in sorted(RESULTS_DIR.glob("mini_gold*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        if not isinstance(data, dict):
            continue

        data["result_path"] = str(path)
        run_id = _infer_model_run_id(data.get("model_path", ""))
        if run_id:
            results_by_run[run_id].append(data)
        else:
            results_by_run["_unknown"].append(data)

    return dict(results_by_run)


def extract_val_test_metrics(config: dict):
    """Backward-compatible helper to read metrics.

    Newer training runs store metrics as:
        config['metrics'] = {'val': {...}, 'test': {...}}
    Older runs store a flat dict:
        config['metrics'] = {'accuracy': ..., 'f1_macro': ..., ...}

    Returns:
        (val_metrics, test_metrics)
    """
    if not isinstance(config, dict):
        return {}, {}

    metrics = config.get('metrics', {}) or {}
    if isinstance(metrics, dict) and ('val' in metrics or 'test' in metrics):
        val_m = metrics.get('val', {}) or {}
        test_m = metrics.get('test', {}) or {}
        return val_m, test_m

    # legacy
    return metrics, {}

@st.cache_data
def get_tag_statistics():
    """Calculates tag statistics"""
    df = load_tagged_revisions()
    if df.empty:
        return pd.DataFrame(columns=['tag', 'count'])
    all_tags = []
    for tags in df['tags_list']:
        all_tags.extend(tags)

    tag_counts = pd.Series(all_tags).value_counts().reset_index()
    tag_counts.columns = ['tag', 'count']
    return tag_counts

def get_download_link(df, filename, text):
    """Creates a download link for a DataFrame"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href

def highlight_differences(old_text, new_text):
    """Create highlighted HTML showing text differences"""
    if not old_text or not new_text:
        return old_text or "", new_text or ""

    diff = difflib.ndiff(old_text.split(), new_text.split())
    old_parts = []
    new_parts = []

    for word in diff:
        if word.startswith('- '):
            old_parts.append(f'<span style="background-color:#ffcccc;text-decoration:line-through;">{word[2:]}</span>')
        elif word.startswith('+ '):
            new_parts.append(f'<span style="background-color:#ccffcc;font-weight:bold;">{word[2:]}</span>')
        elif word.startswith('  '):
            old_parts.append(word[2:])
            new_parts.append(word[2:])

    return ' '.join(old_parts), ' '.join(new_parts)

# =============================================================================
# Sidebar
# =============================================================================

st.sidebar.title("Gender Bias Analysis")
st.sidebar.markdown("---")

# Data status
st.sidebar.subheader("Data Status")

# Load sampled data for visualization (not full tables due to memory)
revisions_df = load_tagged_revisions(limit=10000)
changes_df = load_sentence_changes(limit=10000)
corpus_data = load_corpus_data()
model_results = load_model_results()

# Show actual database counts (not sampled DataFrame lengths)
total_revisions = get_table_count("tagged_revisions")
total_sentences = get_table_count("sentence_changes")

col1, col2 = st.sidebar.columns(2)
with col1:
    st.metric("Revisions", f"{total_revisions:,}")
with col2:
    st.metric("Sentences", f"{total_sentences:,}")

# Corpus stats
labeled_count = len([x for x in corpus_data.get('labeled_pool', []) if x.get('human_label')])
st.sidebar.metric("Labeled Examples", labeled_count)

st.sidebar.markdown("---")

# Navigation
st.sidebar.subheader("Navigation")

# =============================================================================
# Main Content
# =============================================================================

st.markdown('<h1 class="main-header">Wikipedia Gender Bias Analysis Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Automatic Identification of Gender-Specific Changes in Wikipedia Article Revisions</p>', unsafe_allow_html=True)

# Tabs
tab_names = [
    "Pipeline Overview",
    "Gender Bias Corpus",
    "Model Evaluation",
    "Embedding Explorer",
    "Bias Patterns",
    "Change Explorer",
    "Tag Analysis",
    "Network Analysis",
    "Data Validation"
]

tabs = st.tabs(tab_names)

# =============================================================================
# Tab 0: Pipeline Overview
# =============================================================================
with tabs[0]:
    st.header("Research Pipeline Overview")

    st.markdown("""
    This dashboard visualizes the results of the research pipeline for automatic identification
    of gender-specific changes in Wikipedia article revisions.
    """)

    # Pipeline stages visualization
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("### 1. Extraction")
        st.markdown("**Wikipedia Dumps**")
        dumps_processed = get_dumps_processed()
        st.metric("Dumps Processed", dumps_processed)
        st.metric("Tagged Revisions", f"{total_revisions:,}")
        st.metric("Sentence Changes", f"{total_sentences:,}")

    with col2:
        st.markdown("### 2. Gender Analysis")
        st.markdown("**Bias Detection**")
        gender_changes = load_gender_changes()
        st.metric("Gender Candidates", f"{len(gender_changes):,}" if not gender_changes.empty else "N/A")

        # Count by type in corpus
        if corpus_data.get('labeled_pool'):
            change_types = Counter(x.get('change_type', '') for x in corpus_data['labeled_pool'])
            st.metric("Bias Introduced", change_types.get('bias_introduced', 0))
            st.metric("Bias Removed", change_types.get('bias_removed', 0))

    with col3:
        st.markdown("### 3. Corpus Building")
        st.markdown("**Training Data**")
        if corpus_data.get('labeled_pool'):
            labels = Counter(x.get('human_label', '') for x in corpus_data['labeled_pool'])
            st.metric("Positive Labels", labels.get('positive', 0))
            st.metric("Negative Labels", labels.get('negative', 0))
            st.metric("Needs Review", labels.get('', 0))

    with col4:
        st.markdown("### 4. Model Training")
        st.markdown("**Sentence Embedding**")
        if model_results:
            latest_model = list(model_results.keys())[-1]
            if 'config' in model_results[latest_model]:
                val_metrics, test_metrics = extract_val_test_metrics(model_results[latest_model]['config'])
                st.metric("Val Accuracy", f"{val_metrics.get('accuracy', 0)*100:.1f}%")
                st.metric("Val F1 (Macro)", f"{val_metrics.get('f1_macro', 0)*100:.1f}%")
                if test_metrics:
                    st.metric("Test Accuracy", f"{test_metrics.get('accuracy', 0)*100:.1f}%")
                st.metric("Model Runs", len(model_results))

    st.markdown("---")

    # Research methodology
    st.subheader("Research Methodology")

    methodology_col1, methodology_col2 = st.columns(2)

    with methodology_col1:
        st.markdown("""
        #### Interpretable Subvectors

        The model uses **Contrastive Learning** with interpretable subvector decomposition:

        | Subvector | Dimensions | Purpose |
        |-----------|------------|---------|
        | `gender_polarity` | 128 | Captures male/female associations |
        | `bias_direction` | 128 | Bias introduced vs. removed |
        | `content_similarity` | 128 | Semantic similarity |

        **Total embedding dimension: 384**
        """)

    with methodology_col2:
        st.markdown("""
        #### 21 Bias Pattern Types

        The system detects these bias patterns:
        """)

        patterns_per_col = 7
        pattern_list = list(BIAS_PATTERNS.keys())

        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            for p in pattern_list[:7]:
                st.markdown(f"- `{p}`")
        with p_col2:
            for p in pattern_list[7:14]:
                st.markdown(f"- `{p}`")
        with p_col3:
            for p in pattern_list[14:]:
                st.markdown(f"- `{p}`")

    # Data quality metrics
    st.markdown("---")
    st.subheader("Data Quality Metrics")

    if corpus_data.get('labeled_pool'):
        pool = corpus_data['labeled_pool']

        # Calculate quality metrics
        quality_col1, quality_col2, quality_col3, quality_col4 = st.columns(4)

        with quality_col1:
            auto_labeled = len([x for x in pool if 'auto:' in x.get('label_notes', '')])
            st.metric("Auto-Labeled", auto_labeled, help="Examples labeled automatically by high-confidence rules")

        with quality_col2:
            manual_labeled = len([x for x in pool if x.get('human_label') and 'auto:' not in x.get('label_notes', '')])
            st.metric("Manually Labeled", manual_labeled, help="Examples labeled by human annotators")

        with quality_col3:
            nli_scores = [x.get('nli_score', 0) for x in pool if x.get('nli_score')]
            avg_nli = np.mean(nli_scores) if nli_scores else 0
            st.metric("Avg NLI Score", f"{avg_nli:.2f}", help="Average NLI confidence score")

        with quality_col4:
            relevance_scores = [x.get('relevance_score', 0) for x in pool if x.get('relevance_score')]
            avg_relevance = np.mean(relevance_scores) if relevance_scores else 0
            st.metric("Avg Relevance", f"{avg_relevance:.2f}", help="Average relevance score from pattern matching")


# =============================================================================
# Tab 1: Gender Bias Corpus Analysis
# =============================================================================
with tabs[1]:
    st.header("Gender Bias Corpus Analysis")

    if not corpus_data.get('labeled_pool'):
        st.warning("No corpus data found. Please run the corpus building pipeline first.")
    else:
        pool = corpus_data['labeled_pool']
        pool_df = pd.DataFrame(pool)

        # Overview metrics
        st.subheader("Corpus Overview")

        metrics_col1, metrics_col2, metrics_col3, metrics_col4, metrics_col5 = st.columns(5)

        with metrics_col1:
            st.metric("Total Examples", len(pool))

        with metrics_col2:
            positive = len([x for x in pool if x.get('human_label') == 'positive'])
            st.metric("Positive (Bias)", positive, help="Examples with confirmed gender bias")

        with metrics_col3:
            negative = len([x for x in pool if x.get('human_label') == 'negative'])
            st.metric("Negative (No Bias)", negative, help="Examples without gender bias")

        with metrics_col4:
            unlabeled = len([x for x in pool if not x.get('human_label')])
            st.metric("Unlabeled", unlabeled, help="Examples awaiting annotation")

        with metrics_col5:
            if positive + negative > 0:
                ratio = positive / (positive + negative)
                st.metric("Positive Ratio", f"{ratio:.1%}")

        st.markdown("---")

        # Charts row
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("Label Distribution")

            with st.expander("ℹ️ How are labels generated?", expanded=False):
                st.markdown("""
                **Labels are generated automatically by `corpus_builder.py` using two methods:**

                1. **Pattern-based labeling** (5 rules):
                   - Rule 1: `bias_introduced` patterns detected → positive
                   - Rule 2: `bias_removed` patterns detected → positive
                   - Rule 3: Vandalism detected → negative
                   - Rule 4: `occupation_change` → NLI-based (≥0.70 = positive, <0.45 = negative)
                   - Rule 5: No patterns & low similarity → negative

                2. **NLI-based labeling** (for remaining candidates):
                   - Uses `microsoft/deberta-xlarge-mnli` model
                   - NLI score ≥ 0.85 → positive (bias detected)
                   - NLI score ≤ 0.20 → negative (no bias)
                   - In between → unlabeled (uncertain)

                **Positive** = Gender bias present in the change
                **Negative** = No gender bias (neutral change or vandalism)
                """)

            label_counts = pool_df['human_label'].fillna('unlabeled').value_counts()

            fig = px.pie(
                values=label_counts.values,
                names=label_counts.index,
                color=label_counts.index,
                color_discrete_map={
                    'positive': '#ef4444',
                    'negative': '#22c55e',
                    'unlabeled': '#94a3b8'
                },
                title="Human Label Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        with chart_col2:
            st.subheader("Change Type Distribution")

            change_types = pool_df['change_type'].value_counts()

            fig = px.bar(
                x=change_types.index,
                y=change_types.values,
                color=change_types.index,
                title="Distribution of Change Types"
            )
            fig.update_layout(showlegend=False, xaxis_title="Change Type", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # NLI Analysis
        st.subheader("NLI Classification Analysis")

        nli_col1, nli_col2 = st.columns(2)

        with nli_col1:
            # NLI label distribution
            nli_labels = pool_df['nli_label'].fillna('unknown').value_counts()

            fig = px.bar(
                x=nli_labels.index,
                y=nli_labels.values,
                color=nli_labels.index,
                title="NLI Label Distribution"
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with nli_col2:
            # NLI score distribution
            nli_scores = pool_df['nli_score'].dropna()

            if len(nli_scores) > 0:
                fig = px.histogram(
                    nli_scores,
                    nbins=20,
                    title="NLI Confidence Score Distribution"
                )
                fig.update_layout(xaxis_title="NLI Score", yaxis_title="Count")
                st.plotly_chart(fig, use_container_width=True)

        # Confusion matrix: NLI vs Human labels
        st.subheader("NLI vs Human Label Agreement")

        with st.expander("ℹ️ What does this show?", expanded=False):
            st.markdown("""
            **This compares two labeling methods:**

            1. **NLI Label** (`nli_label`): Raw classification from the NLI model
               - `contains gender bias change` → Bias (1)
               - `neutral edit without gender bias` → No Bias (0)
               - `vandalism or error` → No Bias (0)

            2. **Human Label** (`human_label`): Final labels from pattern+NLI rules
               - `positive` → Bias (1)
               - `negative` → No Bias (0)

            **Agreement** shows how often both methods agree. Disagreements occur when:
            - NLI detected bias but patterns/thresholds said no (False Positive)
            - NLI missed bias that patterns detected (False Negative)
            - NLI score was in uncertain range but patterns gave a label
            """)

        labeled_df = pool_df[pool_df['human_label'].isin(['positive', 'negative'])].copy()

        if len(labeled_df) > 10:
            # Create binary labels
            labeled_df['human_binary'] = labeled_df['human_label'].map({'positive': 1, 'negative': 0})
            # Map actual NLI label values from corpus_builder.py
            labeled_df['nli_binary'] = labeled_df['nli_label'].map({
                'contains gender bias change': 1,      # Bias detected
                'neutral edit without gender bias': 0,  # No bias
                'vandalism or error': 0,                # Treated as no bias
                # Legacy labels (in case old data exists)
                'likely_bias': 1,
                'vandalism': 0,
                'neutral': 0,
                'other': 0
            }).fillna(0).astype(int)

            agreement = (labeled_df['human_binary'] == labeled_df['nli_binary']).mean()

            agree_col1, agree_col2 = st.columns([1, 2])

            with agree_col1:
                st.metric("NLI-Human Agreement", f"{agreement:.1%}")

                # Detailed breakdown
                st.markdown("**Agreement Breakdown:**")
                st.markdown(f"- True Positives: {((labeled_df['human_binary'] == 1) & (labeled_df['nli_binary'] == 1)).sum()}")
                st.markdown(f"- True Negatives: {((labeled_df['human_binary'] == 0) & (labeled_df['nli_binary'] == 0)).sum()}")
                st.markdown(f"- False Positives: {((labeled_df['human_binary'] == 0) & (labeled_df['nli_binary'] == 1)).sum()}")
                st.markdown(f"- False Negatives: {((labeled_df['human_binary'] == 1) & (labeled_df['nli_binary'] == 0)).sum()}")

            with agree_col2:
                if HAS_SKLEARN:
                    cm = confusion_matrix(labeled_df['human_binary'], labeled_df['nli_binary'])

                    fig = px.imshow(
                        cm,
                        labels=dict(x="NLI Prediction", y="Human Label", color="Count"),
                        x=['No Bias', 'Bias'],
                        y=['No Bias', 'Bias'],
                        text_auto=True,
                        color_continuous_scale='Blues',
                        title="Confusion Matrix: NLI vs Human Labels"
                    )
                    st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Bias pattern analysis
        st.subheader("Detected Bias Patterns")

        # Extract all patterns
        all_patterns_introduced = []
        all_patterns_removed = []

        for item in pool:
            if item.get('bias_introduced'):
                all_patterns_introduced.extend(item['bias_introduced'].keys())
            if item.get('bias_removed'):
                all_patterns_removed.extend(item['bias_removed'].keys())

        pattern_col1, pattern_col2 = st.columns(2)

        with pattern_col1:
            st.markdown("**Patterns in Bias Introduced:**")
            if all_patterns_introduced:
                pattern_counts = Counter(all_patterns_introduced)
                pattern_df = pd.DataFrame(pattern_counts.most_common(10), columns=['Pattern', 'Count'])

                fig = px.bar(
                    pattern_df,
                    x='Count',
                    y='Pattern',
                    orientation='h',
                    color='Count',
                    color_continuous_scale='Reds',
                    title="Top 10 Bias Patterns (Introduced)"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No bias_introduced patterns found")

        with pattern_col2:
            st.markdown("**Patterns in Bias Removed:**")
            if all_patterns_removed:
                pattern_counts = Counter(all_patterns_removed)
                pattern_df = pd.DataFrame(pattern_counts.most_common(10), columns=['Pattern', 'Count'])

                fig = px.bar(
                    pattern_df,
                    x='Count',
                    y='Pattern',
                    orientation='h',
                    color='Count',
                    color_continuous_scale='Greens',
                    title="Top 10 Bias Patterns (Removed)"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No bias_removed patterns found")

        st.markdown("---")

        # Example browser
        st.subheader("Corpus Example Browser")

        # Filters
        filter_col1, filter_col2, filter_col3 = st.columns(3)

        with filter_col1:
            label_filter = st.selectbox(
                "Filter by Label",
                ["All", "positive", "negative", "unlabeled"]
            )

        with filter_col2:
            change_type_filter = st.selectbox(
                "Filter by Change Type",
                ["All"] + list(pool_df['change_type'].unique())
            )

        with filter_col3:
            pattern_filter = st.selectbox(
                "Filter by Pattern",
                ["All"] + list(set(all_patterns_introduced + all_patterns_removed))
            )

        # Apply filters
        filtered_pool = pool.copy()

        if label_filter != "All":
            if label_filter == "unlabeled":
                filtered_pool = [x for x in filtered_pool if not x.get('human_label')]
            else:
                filtered_pool = [x for x in filtered_pool if x.get('human_label') == label_filter]

        if change_type_filter != "All":
            filtered_pool = [x for x in filtered_pool if x.get('change_type') == change_type_filter]

        if pattern_filter != "All":
            filtered_pool = [x for x in filtered_pool if
                           pattern_filter in (x.get('bias_introduced', {}).keys()) or
                           pattern_filter in (x.get('bias_removed', {}).keys())]

        st.info(f"Showing {len(filtered_pool)} examples")

        # Pagination
        items_per_page = 5
        total_pages = max(1, (len(filtered_pool) - 1) // items_per_page + 1)
        page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, key="corpus_page")

        start_idx = (page - 1) * items_per_page
        end_idx = min(start_idx + items_per_page, len(filtered_pool))

        for i, item in enumerate(filtered_pool[start_idx:end_idx], start=start_idx+1):
            with st.expander(f"Example {i}: {item.get('page_title', 'Unknown')} - {item.get('change_type', 'N/A')}", expanded=False):

                # Metadata
                meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
                with meta_col1:
                    label = item.get('human_label', 'unlabeled') or 'unlabeled'
                    label_color = {'positive': '🔴', 'negative': '🟢', 'unlabeled': '⚪'}.get(label, '⚪')
                    st.markdown(f"**Label:** {label_color} {label}")
                with meta_col2:
                    st.markdown(f"**NLI:** {item.get('nli_label', 'N/A')} ({item.get('nli_score', 0):.2f})")
                with meta_col3:
                    st.markdown(f"**Relevance:** {item.get('relevance_score', 0):.2f}")
                with meta_col4:
                    st.markdown(f"**Similarity:** {item.get('similarity', 0):.2f}")

                # Sentences
                st.markdown("**Old Sentence:**")
                st.markdown(f'<div class="bias-removed">{item.get("old_sentence", "N/A")}</div>', unsafe_allow_html=True)

                st.markdown("**New Sentence:**")
                st.markdown(f'<div class="bias-introduced">{item.get("new_sentence", "N/A")}</div>', unsafe_allow_html=True)

                # Patterns
                patterns_intro = item.get('bias_introduced', {})
                patterns_removed = item.get('bias_removed', {})

                if patterns_intro:
                    st.markdown("**Bias Patterns Introduced:**")
                    for pattern, matches in patterns_intro.items():
                        st.markdown(f'<span class="pattern-tag">{pattern}</span> {matches}', unsafe_allow_html=True)

                if patterns_removed:
                    st.markdown("**Bias Patterns Removed:**")
                    for pattern, matches in patterns_removed.items():
                        st.markdown(f'<span class="pattern-tag">{pattern}</span> {matches}', unsafe_allow_html=True)

                # Notes
                if item.get('label_notes'):
                    st.markdown(f"**Notes:** {item.get('label_notes')}")


# =============================================================================
# Tab 2: Model Evaluation
# =============================================================================
with tabs[2]:
    st.header("Model Evaluation & Interpretable Subvectors")

    if not model_results:
        st.warning("No trained models found. Please run the training pipeline first.")
    else:
        # Model selector
        model_names = list(model_results.keys())
        selected_model = st.selectbox("Select Model", model_names, index=len(model_names)-1)

        model_data = model_results[selected_model]

        st.markdown("---")

        # Model overview
        st.subheader("Model Configuration")

        if 'config' in model_data:
            config = model_data['config']

            config_col1, config_col2, config_col3 = st.columns(3)

            with config_col1:
                st.markdown("**Base Model:**")
                st.code(config.get('base_model', 'N/A'))

                if 'subvector_config' in config:
                    sv_config = config['subvector_config']
                    st.markdown(f"**Subvector Dimension:** {sv_config.get('dim', 'N/A')}")
                    st.markdown(f"**Total Dimension:** {sv_config.get('dim', 128) * len(sv_config.get('names', []))}")

            with config_col2:
                training = config.get('training', {})
                st.markdown("**Training Parameters:**")
                st.markdown(f"- Epochs: {training.get('epochs', 'N/A')}")
                st.markdown(f"- Batch Size: {training.get('batch_size', 'N/A')}")
                st.markdown(f"- Learning Rate: {training.get('learning_rate', 'N/A')}")
                st.markdown(f"- Training Examples: {training.get('train_examples', 'N/A')}")

            with config_col3:
                val_metrics, test_metrics = extract_val_test_metrics(config)
                st.markdown("**Evaluation Metrics (Probe):**")

                st.metric("Val Accuracy", f"{val_metrics.get('accuracy', 0)*100:.1f}%")
                st.metric("Val F1 (Macro)", f"{val_metrics.get('f1_macro', 0)*100:.1f}%")
                st.metric("Val F1 (Positive)", f"{val_metrics.get('f1_positive', 0)*100:.1f}%")

                if test_metrics:
                    st.markdown("**Held-out Test:**")
                    st.metric("Test Accuracy", f"{test_metrics.get('accuracy', 0)*100:.1f}%")
                    st.metric("Test F1 (Macro)", f"{test_metrics.get('f1_macro', 0)*100:.1f}%")
                    st.metric("Test F1 (Positive)", f"{test_metrics.get('f1_positive', 0)*100:.1f}%")

        st.markdown("---")

        # Mini-gold evaluation (optional; shown if results exist in ./results)
        st.subheader("Mini-Gold Evaluation (Manual Labels)")
        st.caption("Small n → interpret as plausibility check.")

        mini_gold_by_run = load_mini_gold_results()
        mg_results = mini_gold_by_run.get(selected_model, [])

        if not mg_results:
            st.info(
                "No mini-gold results found for this run in `./results/`. "
                "Run `evaluate_on_gold.py` to generate them."
            )
        else:
            # Prefer corpus-probe first, then gold-cv
            def _mode_rank(r: Dict[str, Any]) -> int:
                return 0 if r.get("mode") == "corpus-probe" else 1

            mg_results = sorted(mg_results, key=_mode_rank)

            def _mg_label(r: Dict[str, Any]) -> str:
                mode = r.get("mode", "unknown")
                result_path = r.get("result_path", "")
                name = Path(result_path).name if result_path else "mini-gold"
                bac = (r.get("metrics", {}) or {}).get("balanced_accuracy", None)
                if isinstance(bac, (int, float)):
                    return f"{mode}: {name} (bal_acc={bac*100:.1f}%)"
                return f"{mode}: {name}"

            mg_labels = [_mg_label(r) for r in mg_results]
            sel_mg = st.selectbox(
                "Mini-gold result file",
                mg_labels,
                index=0,
                key=f"mini_gold_result_{selected_model}",
            )
            r = mg_results[mg_labels.index(sel_mg)]

            mode = r.get("mode", "unknown")
            result_path = r.get("result_path", "")

            gold_info = r.get("gold_info", {}) or {}
            gold_n = gold_info.get("n_samples", 0)
            gold_dist = r.get("gold_label_dist", {}) or {}

            metrics = r.get("metrics", {}) or {}
            cm = metrics.get("confusion_matrix", {}) or {}

            st.markdown(f"- **Gold n:** {gold_n}  |  **Gold dist:** {gold_dist}")

            if mode == "corpus-probe":
                train_info = r.get("train_info", {}) or {}
                st.markdown(
                    f"- **Probe trained on corpus:** `{r.get('probe_train', 'train')}` "
                    f"(n={train_info.get('n_samples', 'N/A')}, pos_ratio={train_info.get('positive_ratio', 0):.3f})"
                )
            if result_path:
                st.markdown(f"- **Result file:** `{result_path}`")

            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            with mcol1:
                st.metric("Balanced Acc", f"{metrics.get('balanced_accuracy', 0)*100:.1f}%")
            with mcol2:
                st.metric("F1 (Macro)", f"{metrics.get('f1_macro', 0)*100:.1f}%")
            with mcol3:
                st.metric("Precision (pos)", f"{metrics.get('precision_pos', 0)*100:.1f}%")
            with mcol4:
                st.metric("Recall (pos)", f"{metrics.get('recall_pos', 0)*100:.1f}%")

            cm_matrix = [
                [cm.get("tn", 0), cm.get("fp", 0)],
                [cm.get("fn", 0), cm.get("tp", 0)],
            ]
            fig = px.imshow(
                cm_matrix,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["No Bias", "Bias"],
                y=["No Bias", "Bias"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix (Mini-Gold)",
            )
            st.plotly_chart(fig, use_container_width=True)

            if mode == "gold-cv" and r.get("folds"):
                folds = r.get("folds", [])
                try:
                    folds_df = pd.DataFrame(
                        [
                            {
                                "fold": f.get("fold"),
                                "balanced_accuracy": f.get("balanced_accuracy"),
                                "f1_macro": f.get("f1_macro"),
                                "precision_pos": f.get("precision_pos"),
                                "recall_pos": f.get("recall_pos"),
                            }
                            for f in folds
                        ]
                    )
                    st.markdown("**Per-fold metrics:**")
                    st.dataframe(folds_df, use_container_width=True)
                except Exception:
                    pass

        st.markdown("---")

        # Subvector analysis
        st.subheader("Interpretable Subvector Analysis")

        if 'analysis' in model_data:
            analysis = model_data['analysis']

            # Probing results
            st.markdown("### Probing Classifier Results")
            st.markdown("""
            Probing classifiers test whether each subvector captures its intended semantic feature.
            Higher accuracy indicates better interpretability.
            """)

            if 'probing_results' in analysis:
                probing = analysis['probing_results']

                probing_data = []
                for subvector, results in probing.items():
                    probing_data.append({
                        'Subvector': subvector,
                        'Train Accuracy': results.get('train_accuracy', 0),
                        'Test Accuracy': results.get('test_accuracy', 0),
                        'Test F1': results.get('test_f1', 0),
                        'N Train': results.get('n_train', 0),
                        'N Test': results.get('n_test', 0)
                    })

                probing_df = pd.DataFrame(probing_data)

                # Bar chart
                fig = go.Figure()

                fig.add_trace(go.Bar(
                    name='Train Accuracy',
                    x=probing_df['Subvector'],
                    y=probing_df['Train Accuracy'],
                    marker_color='#3b82f6'
                ))

                fig.add_trace(go.Bar(
                    name='Test Accuracy',
                    x=probing_df['Subvector'],
                    y=probing_df['Test Accuracy'],
                    marker_color='#22c55e'
                ))

                fig.add_trace(go.Bar(
                    name='Test F1',
                    x=probing_df['Subvector'],
                    y=probing_df['Test F1'],
                    marker_color='#f59e0b'
                ))

                fig.update_layout(
                    title='Probing Classifier Performance by Subvector',
                    barmode='group',
                    yaxis_title='Score',
                    xaxis_title='Subvector'
                )

                st.plotly_chart(fig, use_container_width=True)

                # Table
                st.dataframe(probing_df.style.format({
                    'Train Accuracy': '{:.2%}',
                    'Test Accuracy': '{:.2%}',
                    'Test F1': '{:.2%}'
                }))

            # Correlations
            st.markdown("### Subvector Correlations")

            if 'correlations' in analysis:
                correlations = analysis['correlations']

                corr_data = []
                for subvector, corr in correlations.items():
                    corr_data.append({
                        'Subvector': subvector,
                        'Corr. with Bias Label': corr.get('correlation_with_bias_label', 0),
                        'Corr. with Similarity': corr.get('correlation_with_similarity', 0),
                        'Mean Norm': corr.get('mean_norm', 0),
                        'Std Norm': corr.get('std_norm', 0)
                    })

                corr_df = pd.DataFrame(corr_data)

                corr_col1, corr_col2 = st.columns(2)

                with corr_col1:
                    fig = px.bar(
                        corr_df,
                        x='Subvector',
                        y='Corr. with Bias Label',
                        color='Corr. with Bias Label',
                        color_continuous_scale='RdYlGn',
                        title='Correlation with Bias Label'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with corr_col2:
                    fig = px.bar(
                        corr_df,
                        x='Subvector',
                        y='Corr. with Similarity',
                        color='Corr. with Similarity',
                        color_continuous_scale='RdYlGn',
                        title='Correlation with Similarity'
                    )
                    st.plotly_chart(fig, use_container_width=True)

            # Visualization image
            if 'visualization_path' in model_data:
                st.markdown("### Subvector Visualization")
                viz_path = model_data['visualization_path']
                if os.path.exists(viz_path):
                    st.image(viz_path, caption="t-SNE visualization of subvector embeddings")

        # Model comparison (if multiple models)
        if len(model_results) > 1:
            st.markdown("---")
            st.subheader("Model Comparison")

            comparison_data = []
            for name, data in model_results.items():
                if 'config' in data and 'metrics' in data['config']:
                    val_metrics, test_metrics = extract_val_test_metrics(data['config'])
                    row = {
                        'Model': name,
                        'Val Accuracy': val_metrics.get('accuracy', 0),
                        'Val F1 Macro': val_metrics.get('f1_macro', 0),
                        'Val F1 Positive': val_metrics.get('f1_positive', 0),
                        'Val Samples': val_metrics.get('n_eval', val_metrics.get('n_samples', 0)),
                    }
                    if test_metrics:
                        row.update({
                            'Test Accuracy': test_metrics.get('accuracy', 0),
                            'Test F1 Macro': test_metrics.get('f1_macro', 0),
                            'Test F1 Positive': test_metrics.get('f1_positive', 0),
                            'Test Samples': test_metrics.get('n_eval', test_metrics.get('n_samples', 0)),
                        })
                    comparison_data.append(row)

            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)

                fig = go.Figure()

                for metric in ['Val Accuracy', 'Val F1 Macro', 'Val F1 Positive']:
                    fig.add_trace(go.Bar(
                        name=metric,
                        x=comparison_df['Model'],
                        y=comparison_df[metric]
                    ))

                fig.update_layout(
                    title='Model Comparison',
                    barmode='group',
                    yaxis_title='Score'
                )

                st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Tab 3: Embedding Explorer
# =============================================================================
with tabs[3]:
    st.header("Embedding Space Explorer")

    if not HAS_SKLEARN or not HAS_TORCH:
        st.warning("This feature requires sklearn and torch. Please install: `pip install scikit-learn torch sentence-transformers`")
    elif not corpus_data.get('labeled_pool'):
        st.warning("No corpus data found for embedding visualization.")
    else:
        st.markdown("""
        Explore the learned embedding space. Visualize how the model separates
        bias-positive from bias-negative examples in the subvector space.
        """)

        # Check if we can compute embeddings
        compute_embeddings = st.checkbox("Compute/Load Embeddings", value=False,
                                         help="This may take a moment for large datasets")

        if compute_embeddings:
            with st.spinner("Loading model and computing embeddings..."):
                try:
                    # Find latest model
                    model_path = None
                    for name in sorted(model_results.keys(), reverse=True):
                        potential_path = MODELS_DIR / name / 'model' / 'sentence_transformer'
                        if potential_path.exists():
                            model_path = str(potential_path)
                            break
                        potential_path = MODELS_DIR / name / 'checkpoints'
                        if potential_path.exists():
                            model_path = str(potential_path)
                            break

                    if model_path is None:
                        # Fall back to base model
                        model_path = "sentence-transformers/all-MiniLM-L6-v2"

                    @st.cache_resource
                    def load_model(path):
                        return SentenceTransformer(path)

                    model = load_model(model_path)

                    # Prepare data
                    pool = corpus_data['labeled_pool']
                    labeled_pool = [x for x in pool if x.get('human_label') in ['positive', 'negative']]

                    if len(labeled_pool) < 10:
                        st.warning("Not enough labeled examples for visualization.")
                    else:
                        # Create sentences (concatenate old and new for pair embedding)
                        sentences = []
                        labels = []
                        change_types = []

                        for item in labeled_pool:
                            # Use new sentence (or combine both)
                            sentence = f"{item.get('old_sentence', '')} [SEP] {item.get('new_sentence', '')}"
                            sentences.append(sentence)
                            labels.append(1 if item.get('human_label') == 'positive' else 0)
                            change_types.append(item.get('change_type', 'unknown'))

                        # Compute embeddings
                        @st.cache_data
                        def compute_embeds(_model, _sentences):
                            return _model.encode(_sentences, show_progress_bar=True)

                        embeddings = compute_embeds(model, sentences)

                        st.success(f"Computed embeddings for {len(embeddings)} examples")

                        # Visualization options
                        viz_col1, viz_col2 = st.columns(2)

                        with viz_col1:
                            viz_method = st.selectbox("Visualization Method", ["t-SNE", "PCA"])

                        with viz_col2:
                            color_by = st.selectbox("Color By", ["Label", "Change Type"])

                        # Dimensionality reduction
                        if viz_method == "t-SNE":
                            perplexity = min(30, len(embeddings) - 1)
                            reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42)
                        else:
                            reducer = PCA(n_components=2)

                        coords = reducer.fit_transform(embeddings)

                        # Create DataFrame for plotting
                        plot_df = pd.DataFrame({
                            'x': coords[:, 0],
                            'y': coords[:, 1],
                            'Label': ['Bias' if l == 1 else 'No Bias' for l in labels],
                            'Change Type': change_types
                        })

                        color_col = 'Label' if color_by == "Label" else 'Change Type'

                        fig = px.scatter(
                            plot_df,
                            x='x',
                            y='y',
                            color=color_col,
                            title=f"{viz_method} Embedding Visualization",
                            hover_data=['Label', 'Change Type'],
                            color_discrete_map={'Bias': '#ef4444', 'No Bias': '#22c55e'} if color_by == "Label" else None
                        )

                        fig.update_layout(
                            xaxis_title=f"{viz_method} Dimension 1",
                            yaxis_title=f"{viz_method} Dimension 2"
                        )

                        st.plotly_chart(fig, use_container_width=True)

                        # Subvector analysis (if model has interpretable subvectors)
                        if embeddings.shape[1] == 384:  # Check for expected dimension
                            st.markdown("---")
                            st.subheader("Subvector-Specific Visualization")

                            subvector_names = ['gender_polarity', 'bias_direction', 'content_similarity']
                            selected_subvector = st.selectbox("Select Subvector", subvector_names)

                            # Extract subvector
                            idx = subvector_names.index(selected_subvector)
                            start = idx * 128
                            end = (idx + 1) * 128
                            subvector_embeddings = embeddings[:, start:end]

                            # Reduce subvector
                            if viz_method == "t-SNE":
                                sub_reducer = TSNE(n_components=2, perplexity=min(30, len(subvector_embeddings) - 1), random_state=42)
                            else:
                                sub_reducer = PCA(n_components=2)

                            sub_coords = sub_reducer.fit_transform(subvector_embeddings)

                            plot_df['sub_x'] = sub_coords[:, 0]
                            plot_df['sub_y'] = sub_coords[:, 1]

                            fig2 = px.scatter(
                                plot_df,
                                x='sub_x',
                                y='sub_y',
                                color=color_col,
                                title=f"{selected_subvector} Subvector ({viz_method})",
                                hover_data=['Label', 'Change Type'],
                                color_discrete_map={'Bias': '#ef4444', 'No Bias': '#22c55e'} if color_by == "Label" else None
                            )

                            st.plotly_chart(fig2, use_container_width=True)

                            # Subvector statistics
                            st.markdown("### Subvector Statistics")

                            stats_col1, stats_col2 = st.columns(2)

                            with stats_col1:
                                # Norm distribution by label
                                norms = np.linalg.norm(subvector_embeddings, axis=1)
                                plot_df['norm'] = norms

                                fig3 = px.histogram(
                                    plot_df,
                                    x='norm',
                                    color='Label',
                                    title=f"{selected_subvector} Norm Distribution",
                                    barmode='overlay',
                                    opacity=0.7
                                )
                                st.plotly_chart(fig3, use_container_width=True)

                            with stats_col2:
                                # Mean vectors comparison
                                bias_mask = np.array(labels) == 1

                                bias_mean = subvector_embeddings[bias_mask].mean(axis=0)
                                no_bias_mean = subvector_embeddings[~bias_mask].mean(axis=0)

                                cosine_sim = np.dot(bias_mean, no_bias_mean) / (np.linalg.norm(bias_mean) * np.linalg.norm(no_bias_mean))

                                st.metric("Cosine Similarity (Bias vs No-Bias centroids)", f"{cosine_sim:.3f}")
                                st.metric("Bias Mean Norm", f"{np.linalg.norm(bias_mean):.3f}")
                                st.metric("No-Bias Mean Norm", f"{np.linalg.norm(no_bias_mean):.3f}")

                except Exception as e:
                    st.error(f"Error computing embeddings: {str(e)}")
                    st.info("Make sure the model files are available and dependencies are installed.")


# =============================================================================
# Tab 4: Bias Patterns
# =============================================================================
with tabs[4]:
    st.header("Bias Pattern Analysis")

    st.markdown("""
    Detailed analysis of the 21 gender bias patterns detected in Wikipedia edits.
    Each pattern represents a specific type of gendered language or framing.
    """)

    # Pattern catalog
    st.subheader("Bias Pattern Catalog")

    pattern_data = []
    for pattern, description in BIAS_PATTERNS.items():
        pattern_data.append({
            'Pattern': pattern,
            'Description': description
        })

    pattern_catalog_df = pd.DataFrame(pattern_data)

    # Display as expandable sections
    for i in range(0, len(pattern_data), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(pattern_data):
                pattern = pattern_data[i + j]
                with col:
                    with st.expander(f"**{pattern['Pattern']}**"):
                        st.markdown(pattern['Description'])

    st.markdown("---")

    # Pattern statistics from corpus
    if corpus_data.get('labeled_pool'):
        st.subheader("Pattern Frequency in Corpus")

        pool = corpus_data['labeled_pool']

        # Count patterns
        pattern_counts_intro = Counter()
        pattern_counts_removed = Counter()
        pattern_by_label = defaultdict(lambda: {'positive': 0, 'negative': 0, 'unlabeled': 0})

        for item in pool:
            label = item.get('human_label', 'unlabeled') or 'unlabeled'

            for pattern in item.get('bias_introduced', {}).keys():
                pattern_counts_intro[pattern] += 1
                pattern_by_label[pattern][label] += 1

            for pattern in item.get('bias_removed', {}).keys():
                pattern_counts_removed[pattern] += 1
                pattern_by_label[pattern][label] += 1

        # Combined chart
        all_patterns = set(pattern_counts_intro.keys()) | set(pattern_counts_removed.keys())

        if all_patterns:
            combined_data = []
            for pattern in all_patterns:
                combined_data.append({
                    'Pattern': pattern,
                    'Introduced': pattern_counts_intro.get(pattern, 0),
                    'Removed': pattern_counts_removed.get(pattern, 0),
                    'Total': pattern_counts_intro.get(pattern, 0) + pattern_counts_removed.get(pattern, 0)
                })

            combined_df = pd.DataFrame(combined_data).sort_values('Total', ascending=True)

            fig = go.Figure()

            fig.add_trace(go.Bar(
                name='Bias Introduced',
                y=combined_df['Pattern'],
                x=combined_df['Introduced'],
                orientation='h',
                marker_color='#ef4444'
            ))

            fig.add_trace(go.Bar(
                name='Bias Removed',
                y=combined_df['Pattern'],
                x=combined_df['Removed'],
                orientation='h',
                marker_color='#22c55e'
            ))

            fig.update_layout(
                title='Bias Patterns: Introduced vs Removed',
                barmode='group',
                xaxis_title='Count',
                yaxis_title='Pattern',
                height=600
            )

            st.plotly_chart(fig, use_container_width=True)

            # Pattern precision analysis
            st.markdown("---")
            st.subheader("Pattern Precision Analysis")

            gold_pool = load_gold_labeled_pool()
            precision_source_options = ["Corpus labeled_pool (corpus/labeled_pool.json)"]
            if gold_pool:
                precision_source_options.append("Mini-Gold labeled_pool (corpus_gold/labeled_pool.json)")

            precision_source = st.selectbox(
                "Label source for precision",
                precision_source_options,
                index=0,
                help=(
                    "Precision is computed against the selected positive/negative labels. "
                    "If corpus labels are weak-supervised, the precision values can be optimistic."
                ),
            )

            if "Mini-Gold" in precision_source:
                precision_pool = gold_pool
            else:
                precision_pool = pool

            st.markdown(
                "Precision here means: among *labeled* examples where the pattern appears, "
                "what fraction are labeled **positive**."
            )

            # Build per-pattern label counts on the chosen label source
            precision_pattern_by_label = defaultdict(lambda: defaultdict(int))
            total_pos = 0
            total_neg = 0

            for item in precision_pool:
                label = item.get("human_label") or "unlabeled"
                if label == "positive":
                    total_pos += 1
                elif label == "negative":
                    total_neg += 1
                else:
                    label = "unlabeled"

                for pattern in (item.get("bias_introduced") or {}).keys():
                    precision_pattern_by_label[pattern][label] += 1
                for pattern in (item.get("bias_removed") or {}).keys():
                    precision_pattern_by_label[pattern][label] += 1

            base_rate = total_pos / (total_pos + total_neg) if (total_pos + total_neg) > 0 else 0.0

            precision_data = []
            for pattern, label_counts in precision_pattern_by_label.items():
                labeled_total = int(label_counts.get("positive", 0) + label_counts.get("negative", 0))
                if labeled_total <= 0:
                    continue
                precision = label_counts.get("positive", 0) / labeled_total
                precision_data.append(
                    {
                        "Pattern": pattern,
                        "Precision": precision,
                        "Positive": int(label_counts.get("positive", 0)),
                        "Negative": int(label_counts.get("negative", 0)),
                        "Unlabeled": int(label_counts.get("unlabeled", 0)),
                        "Total Labeled": labeled_total,
                    }
                )

            if precision_data:
                precision_df = pd.DataFrame(precision_data).sort_values('Precision', ascending=False)

                fig = px.bar(
                    precision_df,
                    x='Pattern',
                    y='Precision',
                    color='Precision',
                    color_continuous_scale='RdYlGn',
                    title='Pattern Precision (PPV)',
                    hover_data=['Positive', 'Negative', 'Total Labeled']
                )

                if (total_pos + total_neg) > 0:
                    fig.add_hline(
                        y=float(base_rate),
                        line_dash="dash",
                        line_color="gray",
                        annotation_text=f"Base rate (positives): {base_rate:.1%}",
                    )

                st.plotly_chart(fig, use_container_width=True)

                # Table
                st.dataframe(precision_df.style.format({
                    'Precision': '{:.1%}'
                }).background_gradient(subset=['Precision'], cmap='RdYlGn'))

        # Pattern co-occurrence
        st.markdown("---")
        st.subheader("Pattern Co-occurrence")

        # Build co-occurrence matrix
        pattern_list = list(all_patterns)
        cooccurrence = np.zeros((len(pattern_list), len(pattern_list)))

        for item in pool:
            patterns_in_item = list(item.get('bias_introduced', {}).keys()) + list(item.get('bias_removed', {}).keys())
            for i, p1 in enumerate(pattern_list):
                for j, p2 in enumerate(pattern_list):
                    if p1 in patterns_in_item and p2 in patterns_in_item:
                        cooccurrence[i, j] += 1

        if cooccurrence.sum() > 0:
            fig = px.imshow(
                cooccurrence,
                labels=dict(x="Pattern", y="Pattern", color="Co-occurrences"),
                x=pattern_list,
                y=pattern_list,
                color_continuous_scale='Blues',
                title='Pattern Co-occurrence Matrix'
            )

            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Load corpus data to see pattern statistics.")


# =============================================================================
# Tab 5: Change Explorer (enhanced)
# =============================================================================
with tabs[5]:
    st.header("Gender Change Explorer")

    # Data source selection
    gender_df = load_gender_changes()
    has_gender_data = not gender_df.empty

    data_source = st.radio(
        "Data Source",
        ["Gender Changes (analyzed)" if has_gender_data else "Gender Changes (none found)",
         "All Sentence Changes (browse full DB)"],
        index=0 if has_gender_data else 1,
        horizontal=True,
        key="change_data_source"
    )

    use_full_db = "All Sentence Changes" in data_source

    if use_full_db:
        # Dynamic pagination mode for full database
        st.info(f"Browsing all {total_sentences:,} sentence changes with dynamic loading")

        # Pagination controls at top
        items_per_page = st.selectbox("Items per page", [10, 25, 50, 100], index=1, key="items_per_page_changes")
        total_pages = max(1, (total_sentences - 1) // items_per_page + 1)

        page_col1, page_col2, page_col3 = st.columns([1, 2, 1])
        with page_col1:
            if st.button("⏮️ First", key="first_page_changes"):
                st.session_state.change_page_dynamic = 1
        with page_col2:
            current_page = st.number_input(
                f"Page (of {total_pages:,})",
                min_value=1,
                max_value=total_pages,
                value=st.session_state.get('change_page_dynamic', 1),
                key="change_page_input"
            )
            st.session_state.change_page_dynamic = current_page
        with page_col3:
            if st.button("Last ⏭️", key="last_page_changes"):
                st.session_state.change_page_dynamic = total_pages

        # Load current page dynamically from DB
        with st.spinner(f"Loading page {current_page}..."):
            explore_df = load_sentence_changes_page(current_page, items_per_page)

        if explore_df.empty:
            st.warning("No data found for this page.")
        else:
            st.success(f"Showing rows {(current_page-1)*items_per_page + 1:,} - {(current_page-1)*items_per_page + len(explore_df):,} of {total_sentences:,}")

            # Display changes
            for i, row in explore_df.iterrows():
                row_num = (current_page - 1) * items_per_page + explore_df.index.get_loc(i) + 1
                with st.expander(f"**#{row_num:,}. {row.get('page_title', 'Unknown')}** - {row.get('change_type', 'N/A')}", expanded=False):
                    # Metadata row
                    meta_col1, meta_col2, meta_col3 = st.columns(3)
                    with meta_col1:
                        if 'timestamp' in row:
                            st.markdown(f"**Time:** {row['timestamp']}")
                        if 'revision_id' in row:
                            st.markdown(f"**Revision:** {row['revision_id']}")
                    with meta_col2:
                        if 'similarity' in row and pd.notna(row['similarity']):
                            st.metric("Similarity", f"{row['similarity']:.2f}")
                    with meta_col3:
                        if 'editor' in row and row['editor']:
                            st.markdown(f"**Editor:** {row['editor']}")

                    # Sentences
                    old_sent = row.get('old_sentence', '') or ''
                    new_sent = row.get('new_sentence', '') or ''

                    st.markdown("**Old Sentence:**")
                    st.markdown(f'<div class="neutral-change">{old_sent}</div>', unsafe_allow_html=True)
                    st.markdown("**New Sentence:**")
                    st.markdown(f'<div class="neutral-change">{new_sent}</div>', unsafe_allow_html=True)

                    # Show diff
                    if old_sent and new_sent:
                        st.markdown("**Word-level Diff:**")
                        diff = list(difflib.ndiff(old_sent.split(), new_sent.split()))
                        diff_html = []
                        for word in diff:
                            if word.startswith('- '):
                                diff_html.append(f'<span style="background-color:#ffcccc;text-decoration:line-through;">{word[2:]}</span>')
                            elif word.startswith('+ '):
                                diff_html.append(f'<span style="background-color:#ccffcc;font-weight:bold;">{word[2:]}</span>')
                            elif word.startswith('  '):
                                diff_html.append(word[2:])
                        st.markdown(f'<div style="background-color:#f5f5f5;padding:10px;border-radius:5px;">{" ".join(diff_html)}</div>',
                                   unsafe_allow_html=True)

    elif has_gender_data:
        # Gender changes mode (small dataset, can filter in memory)
        st.info(f"Showing {len(gender_df):,} gender-specific changes from analysis")
        explore_df = gender_df

        # Filters
        st.subheader("Filters")

        filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

        with filter_col1:
            if 'page_title' in explore_df.columns:
                articles = ["All"] + sorted(explore_df['page_title'].unique().tolist())
                selected_article = st.selectbox("Article", articles, key="change_article")

        with filter_col2:
            if 'change_type' in explore_df.columns:
                change_types = ["All"] + sorted(explore_df['change_type'].unique().tolist())
                selected_change_type = st.selectbox("Change Type", change_types, key="change_type")

        with filter_col3:
            if 'similarity' in explore_df.columns:
                min_sim, max_sim = st.slider(
                    "Similarity Range",
                    0.0, 1.0, (0.0, 1.0),
                    key="sim_range"
                )

        with filter_col4:
            search_query = st.text_input("Search in text", key="change_search")

        # Apply filters
        filtered_df = explore_df.copy()

        if 'page_title' in filtered_df.columns and selected_article != "All":
            filtered_df = filtered_df[filtered_df['page_title'] == selected_article]

        if 'change_type' in filtered_df.columns and selected_change_type != "All":
            filtered_df = filtered_df[filtered_df['change_type'] == selected_change_type]

        if 'similarity' in filtered_df.columns:
            filtered_df = filtered_df[
                (filtered_df['similarity'] >= min_sim) &
                (filtered_df['similarity'] <= max_sim)
            ]

        if search_query:
            mask = (
                filtered_df['old_sentence'].fillna('').str.contains(search_query, case=False) |
                filtered_df['new_sentence'].fillna('').str.contains(search_query, case=False)
            )
            filtered_df = filtered_df[mask]

        st.success(f"Showing {len(filtered_df)} changes")

        # Download
        st.markdown(get_download_link(filtered_df, "filtered_changes.csv", "Download filtered changes"),
                   unsafe_allow_html=True)

        st.markdown("---")

        # Pagination for gender changes
        items_per_page = 10
        total_pages = max(1, (len(filtered_df) - 1) // items_per_page + 1)
        page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, key="change_page")

        start_idx = (page - 1) * items_per_page
        end_idx = min(start_idx + items_per_page, len(filtered_df))

        for i in range(start_idx, end_idx):
            row = filtered_df.iloc[i]

            with st.expander(f"**{i+1}. {row.get('page_title', 'Unknown')}** - {row.get('change_type', 'N/A')}", expanded=False):
                # Metadata row
                meta_col1, meta_col2, meta_col3 = st.columns(3)

                with meta_col1:
                    if 'timestamp' in row:
                        st.markdown(f"**Time:** {row['timestamp']}")
                    if 'revision_id' in row:
                        st.markdown(f"**Revision:** {row['revision_id']}")

                with meta_col2:
                    if 'similarity' in row and pd.notna(row['similarity']):
                        st.metric("Similarity", f"{row['similarity']:.2f}")
                    if 'relevance_score' in row and pd.notna(row['relevance_score']):
                        st.metric("Relevance", f"{row['relevance_score']:.2f}")

                with meta_col3:
                    if 'article_gender' in row and row['article_gender']:
                        st.markdown(f"**Article Gender:** {row['article_gender']}")
                    if 'is_biography' in row:
                        st.markdown(f"**Biography:** {'Yes' if row['is_biography'] else 'No'}")

                # Sentences with diff
                old_sent = row.get('old_sentence', '') or ''
                new_sent = row.get('new_sentence', '') or ''
                change_type = row.get('change_type', '') or ''

                if 'removed' in change_type.lower():
                    st.markdown("**Biased Sentence (Removed):**")
                    st.markdown(f'<div class="bias-introduced">{old_sent}</div>', unsafe_allow_html=True)
                    st.markdown("**Neutral Sentence:**")
                    st.markdown(f'<div class="bias-removed">{new_sent}</div>', unsafe_allow_html=True)
                elif 'introduced' in change_type.lower():
                    st.markdown("**Neutral Sentence:**")
                    st.markdown(f'<div class="bias-removed">{old_sent}</div>', unsafe_allow_html=True)
                    st.markdown("**Biased Sentence (Introduced):**")
                    st.markdown(f'<div class="bias-introduced">{new_sent}</div>', unsafe_allow_html=True)
                else:
                    st.markdown("**Old Sentence:**")
                    st.markdown(f'<div class="neutral-change">{old_sent}</div>', unsafe_allow_html=True)
                    st.markdown("**New Sentence:**")
                    st.markdown(f'<div class="neutral-change">{new_sent}</div>', unsafe_allow_html=True)

                # Show diff
                if old_sent and new_sent:
                    st.markdown("**Word-level Diff:**")
                    diff = list(difflib.ndiff(old_sent.split(), new_sent.split()))
                    diff_html = []
                    for word in diff:
                        if word.startswith('- '):
                            diff_html.append(f'<span style="background-color:#ffcccc;text-decoration:line-through;">{word[2:]}</span>')
                        elif word.startswith('+ '):
                            diff_html.append(f'<span style="background-color:#ccffcc;font-weight:bold;">{word[2:]}</span>')
                        elif word.startswith('  '):
                            diff_html.append(word[2:])
                    st.markdown(f'<div style="background-color:#f5f5f5;padding:10px;border-radius:5px;">{" ".join(diff_html)}</div>',
                               unsafe_allow_html=True)

                # Show bias patterns if available
                if 'bias_introduced' in row and row['bias_introduced']:
                    try:
                        patterns = json.loads(row['bias_introduced']) if isinstance(row['bias_introduced'], str) else row['bias_introduced']
                        if patterns:
                            st.markdown("**Bias Patterns Introduced:**")
                            for pattern, matches in patterns.items():
                                st.markdown(f'<span class="pattern-tag">{pattern}</span>', unsafe_allow_html=True)
                    except:
                        pass

                if 'bias_removed' in row and row['bias_removed']:
                    try:
                        patterns = json.loads(row['bias_removed']) if isinstance(row['bias_removed'], str) else row['bias_removed']
                        if patterns:
                            st.markdown("**Bias Patterns Removed:**")
                            for pattern, matches in patterns.items():
                                st.markdown(f'<span class="pattern-tag">{pattern}</span>', unsafe_allow_html=True)
                    except:
                        pass
    else:
        st.warning("No gender change data found. Run the gender analysis pipeline first.")


# =============================================================================
# Tab 6: Tag Analysis (from original)
# =============================================================================
with tabs[6]:
    st.header("Edit Tag Analysis")

    if revisions_df.empty:
        st.warning("No revision data found. Please run the extraction pipeline first.")
    else:
        st.info(f"Analyzing {len(revisions_df):,} most recent revisions (total in DB: {total_revisions:,})")

        # Filters
        st.sidebar.markdown("---")
        st.sidebar.subheader("Tag Filters")

        # Time filter
        if 'timestamp' in revisions_df.columns:
            revisions_df['date'] = pd.to_datetime(revisions_df['timestamp']).dt.date
            min_date = revisions_df['date'].min()
            max_date = revisions_df['date'].max()

            date_range = st.sidebar.date_input(
                "Date Range",
                [min_date, max_date],
                min_value=min_date,
                max_value=max_date
            )

        # Top tags
        tag_stats = get_tag_statistics()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Top Tags")

            if not tag_stats.empty:
                top_tags = tag_stats.head(15)

                fig = px.bar(
                    top_tags,
                    x='count',
                    y='tag',
                    orientation='h',
                    title="Top 15 Edit Tags"
                )

                fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Tag WordCloud")

            all_tags = []
            for tags in revisions_df['tags_list']:
                all_tags.extend(tags)

            if all_tags:
                wordcloud = WordCloud(
                    width=800,
                    height=400,
                    background_color='white',
                    colormap='viridis'
                ).generate(' '.join(all_tags))

                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)

        # Tags over time
        st.markdown("---")
        st.subheader("Tags Over Time")

        if 'date' in revisions_df.columns:
            # Count tags per day
            daily_tags = []
            for date, group in revisions_df.groupby('date'):
                tags_on_day = []
                for tags in group['tags_list']:
                    tags_on_day.extend(tags)

                tag_counts = Counter(tags_on_day)
                for tag, count in tag_counts.items():
                    daily_tags.append({'date': date, 'tag': tag, 'count': count})

            if daily_tags:
                daily_df = pd.DataFrame(daily_tags)

                # Top 5 tags for visualization
                top_5_tags = tag_stats.head(5)['tag'].tolist()
                plot_df = daily_df[daily_df['tag'].isin(top_5_tags)]

                if not plot_df.empty:
                    fig = px.line(
                        plot_df,
                        x='date',
                        y='count',
                        color='tag',
                        title="Trend of Top 5 Tags Over Time"
                    )
                    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Tab 7: Network Analysis (from original)
# =============================================================================
with tabs[7]:
    st.header("Tag Network Analysis")

    if revisions_df.empty:
        st.warning("No revision data found.")
    else:
        # Parameters
        param_col1, param_col2 = st.columns(2)

        with param_col1:
            min_tag_count = st.slider("Minimum tag occurrences", 5, 50, 10)

        with param_col2:
            edge_threshold = st.slider("Minimum co-occurrences for edge", 2, 20, 3)

        if st.button("Build Network"):
            with st.spinner("Building tag network..."):
                # Count tags
                all_tags = []
                for tags in revisions_df['tags_list']:
                    all_tags.extend(tags)

                tag_counts = Counter(all_tags)
                filtered_tags = {t for t, c in tag_counts.items() if c >= min_tag_count}

                if len(filtered_tags) < 3:
                    st.warning("Not enough tags meet the threshold. Try lowering the minimum.")
                else:
                    # Build co-occurrence
                    tag_pairs = []
                    for tags in revisions_df['tags_list']:
                        filtered = [t for t in tags if t in filtered_tags]
                        if len(filtered) > 1:
                            for i, t1 in enumerate(filtered):
                                for t2 in filtered[i+1:]:
                                    tag_pairs.append(tuple(sorted([t1, t2])))

                    pair_counts = Counter(tag_pairs)

                    # Build graph
                    G = nx.Graph()

                    for tag in filtered_tags:
                        G.add_node(tag, weight=tag_counts[tag])

                    for (t1, t2), count in pair_counts.items():
                        if count >= edge_threshold:
                            G.add_edge(t1, t2, weight=count)

                    # Remove isolated nodes
                    G.remove_nodes_from(list(nx.isolates(G)))

                    if len(G.nodes()) == 0:
                        st.warning("No connected nodes found. Try lowering thresholds.")
                    else:
                        st.success(f"Network: {len(G.nodes())} nodes, {len(G.edges())} edges")

                        # Network metrics
                        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)

                        with metrics_col1:
                            st.metric("Nodes", len(G.nodes()))
                        with metrics_col2:
                            st.metric("Edges", len(G.edges()))
                        with metrics_col3:
                            st.metric("Density", f"{nx.density(G):.4f}")
                        with metrics_col4:
                            avg_deg = sum(dict(G.degree()).values()) / len(G.nodes())
                            st.metric("Avg Degree", f"{avg_deg:.2f}")

                        # Visualization
                        pos = nx.spring_layout(G, seed=42, k=2)

                        # Edge traces
                        edge_x = []
                        edge_y = []
                        for edge in G.edges():
                            x0, y0 = pos[edge[0]]
                            x1, y1 = pos[edge[1]]
                            edge_x.extend([x0, x1, None])
                            edge_y.extend([y0, y1, None])

                        edge_trace = go.Scatter(
                            x=edge_x, y=edge_y,
                            line=dict(width=0.5, color='#888'),
                            hoverinfo='none',
                            mode='lines'
                        )

                        # Node traces
                        node_x = [pos[n][0] for n in G.nodes()]
                        node_y = [pos[n][1] for n in G.nodes()]
                        node_degrees = [G.degree(n) for n in G.nodes()]

                        node_trace = go.Scatter(
                            x=node_x, y=node_y,
                            mode='markers+text',
                            text=list(G.nodes()),
                            textposition="top center",
                            hoverinfo='text',
                            marker=dict(
                                showscale=True,
                                colorscale='YlGnBu',
                                size=[d * 3 + 10 for d in node_degrees],
                                color=node_degrees,
                                colorbar=dict(
                                    thickness=15,
                                    title='Degree',
                                    xanchor='left'
                                )
                            )
                        )

                        fig = go.Figure(
                            data=[edge_trace, node_trace],
                            layout=go.Layout(
                                title='Tag Co-occurrence Network',
                                showlegend=False,
                                hovermode='closest',
                                margin=dict(b=0, l=0, r=0, t=40),
                                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                height=600
                            )
                        )

                        st.plotly_chart(fig, use_container_width=True)

                        # Centrality analysis
                        st.markdown("---")
                        st.subheader("Centrality Analysis")

                        centrality_type = st.selectbox(
                            "Centrality Measure",
                            ["Degree", "Betweenness", "Closeness", "Eigenvector"]
                        )

                        if centrality_type == "Degree":
                            centrality = nx.degree_centrality(G)
                        elif centrality_type == "Betweenness":
                            centrality = nx.betweenness_centrality(G)
                        elif centrality_type == "Closeness":
                            centrality = nx.closeness_centrality(G)
                        else:
                            try:
                                centrality = nx.eigenvector_centrality(G, max_iter=1000)
                            except:
                                centrality = nx.degree_centrality(G)
                                st.warning("Eigenvector centrality failed, showing degree centrality")

                        # Top nodes
                        sorted_centrality = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:10]
                        central_df = pd.DataFrame(sorted_centrality, columns=['Tag', 'Centrality'])

                        fig = px.bar(
                            central_df,
                            x='Centrality',
                            y='Tag',
                            orientation='h',
                            title=f"Top 10 Tags by {centrality_type} Centrality"
                        )
                        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Tab 8: Data Validation & Export
# =============================================================================
with tabs[8]:
    st.header("Data Validation & Export")

    st.markdown("""
    This tab allows you to export raw data behind all statistics for validation.
    Each section shows the calculation method and allows CSV export of the underlying data.
    """)

    if not corpus_data.get('labeled_pool'):
        st.warning("No corpus data found. Load corpus first.")
    else:
        pool = corpus_data['labeled_pool']
        pool_df = pd.DataFrame(pool)

        # =================================================================
        # Section 1: Label Distribution Validation
        # =================================================================
        st.subheader("1. Label Distribution")

        with st.expander("Label Distribution Details", expanded=True):
            # Raw counts
            label_counts = pool_df['human_label'].fillna('unlabeled').value_counts()

            st.markdown("**Raw Label Counts:**")
            label_df = pd.DataFrame({
                'Label': label_counts.index,
                'Count': label_counts.values,
                'Percentage': (label_counts.values / len(pool_df) * 100).round(2)
            })
            st.dataframe(label_df)

            # Validation check
            total_check = label_df['Count'].sum()
            if total_check != len(pool_df):
                st.error(f"⚠️ VALIDATION ERROR: Sum of labels ({total_check}) != Total rows ({len(pool_df)})")
            else:
                st.success(f"✅ Validation passed: {total_check} total examples")

            # Export
            csv_labels = label_df.to_csv(index=False)
            st.download_button(
                "Download Label Distribution CSV",
                csv_labels,
                "label_distribution.csv",
                "text/csv"
            )

            # Show sample of each label type
            st.markdown("**Sample Examples per Label:**")
            for label in ['positive', 'negative', 'unlabeled']:
                if label == 'unlabeled':
                    samples = [x for x in pool if not x.get('human_label')][:3]
                else:
                    samples = [x for x in pool if x.get('human_label') == label][:3]

                if samples:
                    st.markdown(f"*{label}* ({len([x for x in pool if (x.get('human_label') or 'unlabeled') == label])} total):")
                    for s in samples:
                        st.text(f"  - {s.get('old_sentence', '')[:80]}...")

        # =================================================================
        # Section 2: NLI-Human Agreement Validation
        # =================================================================
        st.subheader("2. NLI vs Human Label Agreement")

        with st.expander("NLI-Human Agreement Details", expanded=True):
            # Show NLI label mapping
            st.markdown("**NLI Label Mapping Used:**")
            nli_mapping = {
                'contains gender bias change': 'Bias (1)',
                'neutral edit without gender bias': 'No Bias (0)',
                'vandalism or error': 'No Bias (0)'
            }
            mapping_df = pd.DataFrame([
                {'NLI Label': k, 'Mapped To': v}
                for k, v in nli_mapping.items()
            ])
            st.dataframe(mapping_df)

            # Check actual NLI labels in data
            st.markdown("**Actual NLI Labels in Corpus:**")
            nli_label_counts = pool_df['nli_label'].fillna('MISSING').value_counts()
            nli_counts_df = pd.DataFrame({
                'NLI Label': nli_label_counts.index,
                'Count': nli_label_counts.values
            })
            st.dataframe(nli_counts_df)

            # Validation: Check for unknown labels
            known_labels = set(nli_mapping.keys()) | {'MISSING'}
            unknown_labels = set(nli_label_counts.index) - known_labels
            if unknown_labels:
                st.warning(f"⚠️ Unknown NLI labels found: {unknown_labels}")
            else:
                st.success("✅ All NLI labels are mapped correctly")

            # Compute agreement matrix
            labeled_only = pool_df[pool_df['human_label'].isin(['positive', 'negative'])].copy()

            if len(labeled_only) > 0:
                labeled_only['human_binary'] = labeled_only['human_label'].map({'positive': 1, 'negative': 0})
                labeled_only['nli_binary'] = labeled_only['nli_label'].map({
                    'contains gender bias change': 1,
                    'neutral edit without gender bias': 0,
                    'vandalism or error': 0
                }).fillna(0).astype(int)

                # Confusion matrix
                tp = ((labeled_only['human_binary'] == 1) & (labeled_only['nli_binary'] == 1)).sum()
                tn = ((labeled_only['human_binary'] == 0) & (labeled_only['nli_binary'] == 0)).sum()
                fp = ((labeled_only['human_binary'] == 0) & (labeled_only['nli_binary'] == 1)).sum()
                fn = ((labeled_only['human_binary'] == 1) & (labeled_only['nli_binary'] == 0)).sum()

                agreement = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0

                st.markdown("**Confusion Matrix:**")
                conf_df = pd.DataFrame({
                    'Metric': ['True Positives (both=bias)', 'True Negatives (both=no bias)',
                              'False Positives (NLI=bias, human=no)', 'False Negatives (NLI=no, human=bias)',
                              'Total', 'Agreement'],
                    'Value': [str(tp), str(tn), str(fp), str(fn), str(tp+tn+fp+fn), f"{agreement:.1%}"]
                })
                st.dataframe(conf_df)

                # Validation check
                if tp == 0 and fp == 0:
                    st.error("⚠️ VALIDATION ERROR: NLI never predicts 'Bias' - check label mapping!")
                elif tn == 0 and fn == 0:
                    st.error("⚠️ VALIDATION ERROR: NLI never predicts 'No Bias' - check label mapping!")
                elif agreement < 0.5:
                    st.warning(f"⚠️ Low agreement ({agreement:.1%}) - labels may be inconsistent")
                else:
                    st.success(f"✅ Agreement looks reasonable: {agreement:.1%}")

                # Export disagreements for manual review
                st.markdown("**Export Disagreements for Review:**")

                false_positives = labeled_only[(labeled_only['human_binary'] == 0) & (labeled_only['nli_binary'] == 1)]
                false_negatives = labeled_only[(labeled_only['human_binary'] == 1) & (labeled_only['nli_binary'] == 0)]

                col1, col2 = st.columns(2)
                with col1:
                    if len(false_positives) > 0:
                        fp_export = false_positives[['old_sentence', 'new_sentence', 'nli_label', 'nli_score', 'human_label', 'change_type']].head(100)
                        csv_fp = fp_export.to_csv(index=False)
                        st.download_button(
                            f" False Positives ({len(false_positives)})",
                            csv_fp,
                            "false_positives.csv",
                            "text/csv"
                        )
                    else:
                        st.info("No false positives")

                with col2:
                    if len(false_negatives) > 0:
                        fn_export = false_negatives[['old_sentence', 'new_sentence', 'nli_label', 'nli_score', 'human_label', 'change_type']].head(100)
                        csv_fn = fn_export.to_csv(index=False)
                        st.download_button(
                            f" False Negatives ({len(false_negatives)})",
                            csv_fn,
                            "false_negatives.csv",
                            "text/csv"
                        )
                    else:
                        st.info("No false negatives")

        # =================================================================
        # Section 3: Change Type Distribution
        # =================================================================
        st.subheader("3. Change Type Distribution")

        with st.expander("Change Type Details", expanded=False):
            change_type_counts = pool_df['change_type'].fillna('unknown').value_counts()

            ct_df = pd.DataFrame({
                'Change Type': change_type_counts.index,
                'Count': change_type_counts.values,
                'Percentage': (change_type_counts.values / len(pool_df) * 100).round(2)
            })
            st.dataframe(ct_df)

            # Cross-tabulation with labels
            st.markdown("**Change Type × Human Label Cross-Tab:**")
            cross_tab = pd.crosstab(
                pool_df['change_type'].fillna('unknown'),
                pool_df['human_label'].fillna('unlabeled'),
                margins=True
            )
            st.dataframe(cross_tab)

            csv_ct = cross_tab.to_csv()
            st.download_button(
                " Download Change Type × Label CSV",
                csv_ct,
                "change_type_cross_tab.csv",
                "text/csv"
            )

        # =================================================================
        # Section 4: NLI Score Analysis
        # =================================================================
        st.subheader("4. NLI Score Distribution")

        with st.expander("NLI Score Details", expanded=False):
            nli_scores = pool_df['nli_score'].dropna()

            if len(nli_scores) > 0:
                score_stats = pd.DataFrame({
                    'Statistic': ['Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max'],
                    'Value': [
                        str(len(nli_scores)),
                        f"{nli_scores.mean():.4f}",
                        f"{nli_scores.std():.4f}",
                        f"{nli_scores.min():.4f}",
                        f"{nli_scores.quantile(0.25):.4f}",
                        f"{nli_scores.quantile(0.50):.4f}",
                        f"{nli_scores.quantile(0.75):.4f}",
                        f"{nli_scores.max():.4f}"
                    ]
                })
                # Ensure all columns are strings to avoid Arrow serialization issues
                score_stats = score_stats.astype(str)
                st.dataframe(score_stats)

                # Distribution by label
                st.markdown("**NLI Score by Human Label:**")
                score_by_label = pool_df.groupby(pool_df['human_label'].fillna('unlabeled'))['nli_score'].agg(['count', 'mean', 'std', 'min', 'max'])
                st.dataframe(score_by_label.round(4))

                # Threshold analysis
                st.markdown("**Threshold Analysis:**")
                thresholds = [0.20, 0.45, 0.70, 0.85]
                threshold_analysis = []
                for t in thresholds:
                    below = (nli_scores < t).sum()
                    above = (nli_scores >= t).sum()
                    threshold_analysis.append({
                        'Threshold': t,
                        f'Below (<{t})': below,
                        f'Above (>={t})': above
                    })
                st.dataframe(pd.DataFrame(threshold_analysis))

                # Export NLI scores
                st.markdown("**Export NLI Score Data:**")
                nli_export_df = pool_df[['old_sentence', 'new_sentence', 'nli_score', 'nli_label', 'human_label', 'change_type']].copy()
                nli_export_df = nli_export_df.dropna(subset=['nli_score'])
                csv_nli = nli_export_df.to_csv(index=False)
                st.download_button(
                    f" Download NLI Scores CSV ({len(nli_export_df)} rows)",
                    csv_nli,
                    "nli_scores.csv",
                    "text/csv"
                )

        # =================================================================
        # Section 5: Bias Pattern Analysis
        # =================================================================
        st.subheader("5. Bias Pattern Analysis")

        with st.expander("Pattern Details", expanded=False):
            # Extract patterns
            patterns_intro = Counter()
            patterns_removed = Counter()

            for item in pool:
                if item.get('bias_introduced'):
                    for p in item['bias_introduced'].keys():
                        patterns_intro[p] += 1
                if item.get('bias_removed'):
                    for p in item['bias_removed'].keys():
                        patterns_removed[p] += 1

            st.markdown("**Bias Introduced Patterns:**")
            intro_df = pd.DataFrame(patterns_intro.most_common(), columns=['Pattern', 'Count'])
            st.dataframe(intro_df)

            st.markdown("**Bias Removed Patterns:**")
            removed_df = pd.DataFrame(patterns_removed.most_common(), columns=['Pattern', 'Count'])
            st.dataframe(removed_df)

            # Combined export
            all_patterns = set(patterns_intro.keys()) | set(patterns_removed.keys())
            combined_patterns = pd.DataFrame([{
                'Pattern': p,
                'Introduced': patterns_intro.get(p, 0),
                'Removed': patterns_removed.get(p, 0),
                'Total': patterns_intro.get(p, 0) + patterns_removed.get(p, 0)
            } for p in all_patterns]).sort_values('Total', ascending=False)

            csv_patterns = combined_patterns.to_csv(index=False)
            st.download_button(
                " Download Pattern Analysis CSV",
                csv_patterns,
                "bias_patterns.csv",
                "text/csv"
            )

        # =================================================================
        # Section 6: Full Corpus Export
        # =================================================================
        st.subheader("6. Full Corpus Export")

        with st.expander("💾 Export Full Corpus", expanded=False):
            st.markdown(f"**Total examples in corpus:** {len(pool_df)}")

            # Select columns to export
            available_cols = list(pool_df.columns)
            default_cols = ['old_sentence', 'new_sentence', 'human_label', 'nli_label', 'nli_score', 'change_type', 'page_title']
            default_cols = [c for c in default_cols if c in available_cols]

            selected_cols = st.multiselect(
                "Select columns to export",
                available_cols,
                default=default_cols
            )

            if selected_cols:
                export_df = pool_df[selected_cols]

                # Filter options
                filter_label = st.selectbox(
                    "Filter by label",
                    ["All", "positive", "negative", "unlabeled"]
                )

                if filter_label != "All":
                    if filter_label == "unlabeled":
                        export_df = export_df[pool_df['human_label'].isna()]
                    else:
                        export_df = export_df[pool_df['human_label'] == filter_label]

                st.info(f"Exporting {len(export_df)} rows, {len(selected_cols)} columns")

                csv_full = export_df.to_csv(index=False)
                st.download_button(
                    " Download Corpus CSV",
                    csv_full,
                    f"corpus_export_{filter_label}.csv",
                    "text/csv"
                )

        # =================================================================
        # Section 7: Validation Summary
        # =================================================================
        st.subheader("7. Validation Summary")

        validation_results = []

        # Check 1: Label completeness
        labeled_count = len([x for x in pool if x.get('human_label')])
        labeled_pct = labeled_count / len(pool) * 100
        validation_results.append({
            'Check': 'Label Completeness',
            'Value': f"{labeled_count}/{len(pool)} ({labeled_pct:.1f}%)",
            'Status': '✅' if labeled_pct > 50 else '⚠️'
        })

        # Check 2: NLI score coverage
        nli_count = len([x for x in pool if x.get('nli_score') is not None])
        nli_pct = nli_count / len(pool) * 100
        validation_results.append({
            'Check': 'NLI Score Coverage',
            'Value': f"{nli_count}/{len(pool)} ({nli_pct:.1f}%)",
            'Status': '✅' if nli_pct > 90 else '⚠️'
        })

        # Check 3: Class balance
        pos_count = len([x for x in pool if x.get('human_label') == 'positive'])
        neg_count = len([x for x in pool if x.get('human_label') == 'negative'])
        if pos_count > 0 or neg_count > 0:
            balance = min(pos_count, neg_count) / max(pos_count, neg_count) if max(pos_count, neg_count) > 0 else 0
            validation_results.append({
                'Check': 'Class Balance (pos/neg)',
                'Value': f"{pos_count}/{neg_count} (ratio: {balance:.2f})",
                'Status': '✅' if balance > 0.3 else '⚠️'
            })

        # Check 4: NLI-Human agreement (compute directly)
        if pos_count > 0 or neg_count > 0:
            # Compute agreement here to avoid variable scope issues
            nli_map = {
                'contains gender bias change': 1,
                'neutral edit without gender bias': 0,
                'vandalism or error': 0
            }
            tp = tn = fp = fn = 0
            for item in pool:
                if item.get('human_label') in ['positive', 'negative']:
                    human = 1 if item.get('human_label') == 'positive' else 0
                    nli = nli_map.get(item.get('nli_label'), 0)
                    if human == 1 and nli == 1:
                        tp += 1
                    elif human == 0 and nli == 0:
                        tn += 1
                    elif human == 0 and nli == 1:
                        fp += 1
                    elif human == 1 and nli == 0:
                        fn += 1

            total = tp + tn + fp + fn
            agreement_val = (tp + tn) / total if total > 0 else 0
            validation_results.append({
                'Check': 'NLI-Human Agreement',
                'Value': f"{agreement_val:.1%} (TP:{tp}, TN:{tn}, FP:{fp}, FN:{fn})",
                'Status': '✅' if agreement_val > 0.7 else '⚠️'
            })

        summary_df = pd.DataFrame(validation_results)
        st.dataframe(summary_df)

        # Overall status
        warnings = sum(1 for r in validation_results if r['Status'] == '⚠️')
        if warnings == 0:
            st.success("✅ All validation checks passed!")
        else:
            st.warning(f"⚠️ {warnings} validation warning(s) detected")


# =============================================================================
# Footer
# =============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>Wikipedia Gender Bias Analysis Dashboard</p>
    <p>Master's Thesis: Automatic Identification of Gender-Specific Changes in Wikipedia Article Revisions</p>
</div>
""", unsafe_allow_html=True)
