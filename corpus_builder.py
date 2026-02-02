#!/usr/bin/env python3
"""
Corpus Builder for Gender Bias Detection Training Data

This module provides tools for:
1. Combining and deduplicating multiple analysis runs
2. Stratified sampling for labeling
3. Zero-shot NLI baseline classification
4. Labeling interface (pattern-based and NLI-based)
5. Active learning support
6. Final corpus generation

Actions:
    combine      - Combine CSV files from results/, deduplicate
    filter       - Apply quality filters (strict/balanced/recall)
    classify     - Run NLI classification on candidates
    auto-label   - Auto-label using patterns and/or NLI scores
    sample       - Stratified sampling for manual labeling
    label        - Interactive labeling interface
    export       - Export corpus for training
    stats        - Show corpus statistics
    import-gold  - Import labels from gold standard file (preserves curated labels across rebuilds)
    merge-old    - [Legacy] Merge labels from old training files (gender_bias_*.json)
    fix-occupation - [Optional] Re-fix occupation_change labels with custom thresholds

Usage:
    # Standard workflow (from scratch)
    python corpus_builder.py --action combine --csv-dir ./results --output-dir ./corpus
    python corpus_builder.py --action classify --model nli --nli-model xlarge
    python corpus_builder.py --action auto-label --use-nli --nli-pos-threshold 0.85
    python corpus_builder.py --action export --format jsonl

    # Workflow with gold standard (after new data extraction)
    python corpus_builder.py --action combine --csv-dir ./results --output-dir ./corpus
    python corpus_builder.py --action classify --model nli --nli-model xlarge
    python corpus_builder.py --action import-gold                   # Re-apply curated gold labels
    python corpus_builder.py --action auto-label --use-nli          # Auto-label remaining
    python corpus_builder.py --action export --format jsonl

    # Auto-labeling options
    python corpus_builder.py --action auto-label                    # Pattern-based only
    python corpus_builder.py --action auto-label --use-nli          # Pattern + NLI (recommended)
    python corpus_builder.py --action auto-label --use-nli --nli-pos-threshold 0.80 --nli-neg-threshold 0.25
    python corpus_builder.py --action auto-label --use-nli --require-pattern  # NLI + require pattern
    python corpus_builder.py --action auto-label --dry-run          # Preview without saving

    # Gold standard management
    python corpus_builder.py --action import-gold                           # Import default gold_standard_300.json
    python corpus_builder.py --action import-gold --gold-file my_gold.json  # Import custom gold file
    python corpus_builder.py --action import-gold --add-missing             # Also add entries not in pool (for new dumps!)
    python corpus_builder.py --action import-gold --dry-run                 # Preview without saving

    # Legacy/Optional
    python corpus_builder.py --action merge-old                     # Merge from old training files
    python corpus_builder.py --action fix-occupation --fix-occupation-thresholds 0.70,0.45
"""

import argparse
import json
import sqlite3
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import csv
import random

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('CorpusBuilder')


@dataclass
class GenderChangeCandidate:
    """Represents a candidate gender change for labeling."""
    id: int
    revision_id: str
    page_id: str
    page_title: str
    old_sentence: str
    new_sentence: str
    change_type: str
    similarity: float
    relevance_score: float
    old_gender: str
    new_gender: str
    bias_introduced: dict
    bias_removed: dict
    signal_details: dict
    is_vandalism: bool
    vandalism_reason: str
    # Article metadata for pronoun direction validation
    article_gender: str = ""  # "male", "female", or ""
    is_biography: bool = False
    # Computed fields
    content_hash: str = ""
    nli_score: float = -1.0
    nli_label: str = ""
    human_label: str = ""  # "positive", "negative", "uncertain", ""
    label_confidence: float = 0.0
    label_notes: str = ""

    def compute_hash(self) -> str:
        """Compute a hash for deduplication based on content."""
        content = f"{self.old_sentence.strip().lower()}|||{self.new_sentence.strip().lower()}"
        return hashlib.md5(content.encode()).hexdigest()


class CorpusBuilder:
    """Main class for building the gender bias training corpus."""

    def __init__(self, db_path: str, output_dir: str = "./corpus"):
        self.db_path = db_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.candidates: List[GenderChangeCandidate] = []
        self.labeled_pool: List[GenderChangeCandidate] = []

        # NLI model (lazy loading)
        self._nli_model = None
        self._embedding_model = None

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # =========================================================================
    # STEP 1: Load and Combine Data
    # =========================================================================

    def load_from_database(self, include_vandalism: bool = False) -> int:
        """Load candidates from database."""
        conn = self._get_connection()
        cursor = conn.cursor()

        query = """
            SELECT * FROM gender_changes
            WHERE 1=1
        """
        if not include_vandalism:
            query += " AND (is_vandalism = 0 OR is_vandalism IS NULL)"

        cursor.execute(query)
        rows = cursor.fetchall()

        for row in rows:
            candidate = GenderChangeCandidate(
                id=row['id'],
                revision_id=str(row['revision_id']),
                page_id=str(row['page_id']),
                page_title=row['page_title'] or "",
                old_sentence=row['old_sentence'] or "",
                new_sentence=row['new_sentence'] or "",
                change_type=row['change_type'] or "",
                similarity=row['similarity'] or 0.0,
                relevance_score=row['relevance_score'] or 0.0,
                old_gender=row['old_gender'] or "",
                new_gender=row['new_gender'] or "",
                bias_introduced=json.loads(row['bias_introduced']) if row['bias_introduced'] else {},
                bias_removed=json.loads(row['bias_removed']) if row['bias_removed'] else {},
                signal_details=json.loads(row['signal_details']) if row['signal_details'] else {},
                is_vandalism=bool(row['is_vandalism']),
                vandalism_reason=row['vandalism_reason'] or "",
                article_gender=row['article_gender'] or "",
                is_biography=bool(row['is_biography']) if row['is_biography'] is not None else False
            )
            candidate.content_hash = candidate.compute_hash()
            self.candidates.append(candidate)

        conn.close()
        logger.info(f"Loaded {len(self.candidates)} candidates from database")
        return len(self.candidates)

    def load_from_csv_files(self, csv_dir: str = "./results") -> int:
        """Load and combine candidates from multiple CSV files."""
        csv_path = Path(csv_dir)
        csv_files = list(csv_path.glob("gender_changes*_clean.csv"))

        seen_hashes: Set[str] = set()
        total_loaded = 0
        duplicates = 0

        for csv_file in sorted(csv_files):
            logger.info(f"Loading {csv_file.name}...")
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    candidate = GenderChangeCandidate(
                        id=int(row.get('id', 0)),
                        revision_id=row.get('revision_id', ''),
                        page_id=row.get('page_id', ''),
                        page_title=row.get('page_title', ''),
                        old_sentence=row.get('old_sentence', ''),
                        new_sentence=row.get('new_sentence', ''),
                        change_type=row.get('change_type', ''),
                        similarity=float(row.get('similarity', 0)),
                        relevance_score=float(row.get('relevance_score', 0)),
                        old_gender=row.get('old_gender', ''),
                        new_gender=row.get('new_gender', ''),
                        bias_introduced=json.loads(row.get('bias_introduced', '{}') or '{}'),
                        bias_removed=json.loads(row.get('bias_removed', '{}') or '{}'),
                        signal_details=json.loads(row.get('signal_details', '{}') or '{}'),
                        is_vandalism=row.get('is_vandalism', '0') == '1',
                        vandalism_reason=row.get('vandalism_reason', ''),
                        article_gender=row.get('article_gender', ''),
                        is_biography=row.get('is_biography', '0') == '1'
                    )
                    candidate.content_hash = candidate.compute_hash()

                    # Deduplicate by content hash
                    if candidate.content_hash not in seen_hashes:
                        seen_hashes.add(candidate.content_hash)
                        self.candidates.append(candidate)
                        total_loaded += 1
                    else:
                        duplicates += 1

        logger.info(f"Loaded {total_loaded} unique candidates, skipped {duplicates} duplicates")
        return total_loaded

    def deduplicate(self) -> Tuple[int, int]:
        """Deduplicate candidates by content hash."""
        before = len(self.candidates)
        seen: Dict[str, GenderChangeCandidate] = {}

        for candidate in self.candidates:
            if candidate.content_hash not in seen:
                seen[candidate.content_hash] = candidate
            else:
                # Keep the one with higher relevance score
                existing = seen[candidate.content_hash]
                if candidate.relevance_score > existing.relevance_score:
                    seen[candidate.content_hash] = candidate

        self.candidates = list(seen.values())
        after = len(self.candidates)

        logger.info(f"Deduplicated: {before} -> {after} ({before - after} removed)")
        return before, after

    # =========================================================================
    # STEP 2: Advanced Filtering
    # =========================================================================

    def apply_quality_filters(self, mode: str = 'balanced') -> Dict[str, int]:
        """
        Apply quality filters to improve precision while maintaining recall.

        Args:
            mode: 'strict' (high precision), 'balanced' (default), 'recall' (catch more bias)
        """
        stats = {
            'total_before': len(self.candidates),
            'pronoun_no_context': 0,
            'high_sim_no_pronoun_diff': 0,
            'revision_dedupe': 0,
            'fragment_patterns': 0,
            'total_after': 0
        }

        # Mode-abhängige Schwellwerte
        if mode == 'strict':
            pronoun_sim_threshold = 0.80  # Strenger
            high_sim_threshold = 0.95
            min_pronoun_delta = 2
        elif mode == 'recall':
            pronoun_sim_threshold = 0.95  # Nur sehr hohe Similarity filtern
            high_sim_threshold = 0.98
            min_pronoun_delta = 1
        else:  # balanced
            pronoun_sim_threshold = 0.90  # Weniger streng als vorher (0.85)
            high_sim_threshold = 0.97     # Weniger streng als vorher (0.95)
            min_pronoun_delta = 1         # Weniger streng als vorher (2)

        filtered = []
        revision_pronoun_counts: Dict[str, int] = defaultdict(int)

        for candidate in self.candidates:
            # WICHTIG: Wenn Bias-Patterns erkannt wurden, NICHT filtern!
            has_bias_signal = bool(candidate.bias_introduced or candidate.bias_removed)

            # Filter 1: Pronoun-change ohne zusätzliche Gender-Signale
            # NUR filtern wenn KEINE Bias-Patterns und hohe Similarity
            if candidate.change_type == 'pronoun_change' and not has_bias_signal:
                signal_details = candidate.signal_details

                has_gender_term_delta = (
                    signal_details.get('male_term_delta', 0) > 0 or
                    signal_details.get('female_term_delta', 0) > 0
                )
                has_occupation_change = signal_details.get('validated_occupation_change', False)
                has_descriptor_change = signal_details.get('validated_descriptor_change', False)

                if not (has_gender_term_delta or has_occupation_change or has_descriptor_change):
                    # Reine Pronomenänderung ohne Kontext
                    if candidate.similarity > pronoun_sim_threshold:
                        stats['pronoun_no_context'] += 1
                        continue

            # Filter 2: High-Sim-Guard - NUR wenn keine Bias-Patterns
            if candidate.similarity > high_sim_threshold and not has_bias_signal:
                pronoun_delta = candidate.signal_details.get('pronoun_delta', {})
                total_delta = abs(pronoun_delta.get('male', 0)) + abs(pronoun_delta.get('female', 0))
                if total_delta < min_pronoun_delta:
                    stats['high_sim_no_pronoun_diff'] += 1
                    continue

            # Filter 3: Fragment-Patterns (typische Vandalismus-Fragmente)
            # Diese sind fast immer Noise
            fragment_patterns = [
                "hers her; his", "she woman", "he man",
                "her she; his he", "She woman", "He man"
            ]
            is_fragment = any(
                p in candidate.old_sentence or p in candidate.new_sentence
                for p in fragment_patterns
            )
            if is_fragment:
                stats['fragment_patterns'] += 1
                continue

            filtered.append(candidate)

        # Filter 4: Revision-Dedupe (max 1 pronoun_change pro revision)
        # NUR für pronoun_change ohne Bias-Patterns
        final_filtered = []
        seen_revisions_pronoun: Set[str] = set()

        for candidate in filtered:
            has_bias_signal = bool(candidate.bias_introduced or candidate.bias_removed)

            if candidate.change_type == 'pronoun_change' and not has_bias_signal:
                if candidate.revision_id in seen_revisions_pronoun:
                    stats['revision_dedupe'] += 1
                    continue
                seen_revisions_pronoun.add(candidate.revision_id)
            final_filtered.append(candidate)

        self.candidates = final_filtered
        stats['total_after'] = len(self.candidates)

        logger.info(f"Quality filters applied (mode={mode}): {stats}")
        return stats

    # =========================================================================
    # STEP 3: Stratified Sampling
    # =========================================================================

    def get_statistics(self) -> Dict:
        """Get statistics about current candidates."""
        stats = {
            'total': len(self.candidates),
            'by_change_type': Counter(c.change_type for c in self.candidates),
            'by_old_gender': Counter(c.old_gender for c in self.candidates),
            'by_new_gender': Counter(c.new_gender for c in self.candidates),
            'avg_similarity': sum(c.similarity for c in self.candidates) / max(len(self.candidates), 1),
            'avg_relevance': sum(c.relevance_score for c in self.candidates) / max(len(self.candidates), 1),
            'with_bias_introduced': sum(1 for c in self.candidates if c.bias_introduced),
            'with_bias_removed': sum(1 for c in self.candidates if c.bias_removed),
            'labeled': sum(1 for c in self.candidates if c.human_label),
            'unlabeled': sum(1 for c in self.candidates if not c.human_label),
        }
        return stats

    def stratified_sample(self, n: int, by_field: str = 'change_type') -> List[GenderChangeCandidate]:
        """Create a stratified sample."""
        # Group by field
        groups: Dict[str, List[GenderChangeCandidate]] = defaultdict(list)
        for candidate in self.candidates:
            key = getattr(candidate, by_field, 'unknown')
            groups[key].append(candidate)

        # Calculate samples per group
        total = len(self.candidates)
        sampled = []

        for key, candidates in groups.items():
            # Proportional allocation with minimum of 1
            proportion = len(candidates) / total
            n_sample = max(1, int(n * proportion))
            n_sample = min(n_sample, len(candidates))

            # Random sample from this group
            sampled.extend(random.sample(candidates, n_sample))

        # If we have too few, add more from largest groups
        while len(sampled) < n and len(sampled) < len(self.candidates):
            remaining = [c for c in self.candidates if c not in sampled]
            if remaining:
                sampled.append(random.choice(remaining))

        logger.info(f"Stratified sample: {len(sampled)} candidates")
        for key, count in Counter(getattr(c, by_field) for c in sampled).items():
            logger.info(f"  {key}: {count}")

        return sampled

    # =========================================================================
    # STEP 4: Zero-shot NLI Classification
    # =========================================================================

    # Available NLI models for classification
    NLI_MODELS = {
        "base": {
            "name": "cross-encoder/nli-deberta-v3-base",
            "description": "Fast, good quality (default)",
            "vram": "~1.5 GB"
        },
        "large": {
            "name": "microsoft/deberta-large-mnli",
            "description": "Slower, better quality",
            "vram": "~3.5 GB"
        },
        "bart": {
            "name": "facebook/bart-large-mnli",
            "description": "Alternative large model",
            "vram": "~4 GB"
        },
        "xlarge": {
            "name": "microsoft/deberta-xlarge-mnli",
            "description": "Slowest, best quality",
            "vram": "~8 GB"
        }
    }

    def _load_nli_model(self, model_key: str = "base", use_gpu: bool = True):
        """
        Lazy load the NLI model.

        Args:
            model_key: One of 'base', 'large', 'bart', 'xlarge'
            use_gpu: Whether to use GPU (default True)
        """
        if self._nli_model is None:
            try:
                import torch
                from transformers import pipeline

                if model_key not in self.NLI_MODELS:
                    logger.warning(f"Unknown model '{model_key}', using 'base'")
                    model_key = "base"

                model_info = self.NLI_MODELS[model_key]
                model_name = model_info["name"]

                # Determine device
                if use_gpu and torch.cuda.is_available():
                    device = 0  # First GPU
                    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
                else:
                    device = -1  # CPU
                    logger.info("Using CPU")

                logger.info(f"Loading NLI model: {model_name} ({model_info['description']})")
                logger.info(f"Expected VRAM: {model_info['vram']}")

                self._nli_model = pipeline(
                    "zero-shot-classification",
                    model=model_name,
                    device=device
                )
                self._nli_model_key = model_key
                logger.info("NLI model loaded successfully")

            except ImportError:
                logger.error("transformers not installed. Run: pip install transformers torch")
                raise
        return self._nli_model

    def classify_with_nli(self, candidates: Optional[List[GenderChangeCandidate]] = None,
                          batch_size: int = 32,
                          model_key: str = "base",
                          use_gpu: bool = True,
                          max_length: int = 512,
                          truncation: bool = True) -> List[GenderChangeCandidate]:
        """
        Classify candidates using zero-shot NLI.

        Args:
            candidates: List of candidates to classify
            batch_size: Batch size for processing
            model_key: NLI model to use ('base', 'large', 'bart', 'xlarge')
            use_gpu: Whether to use GPU acceleration
            max_length: Maximum sequence length (tokens) for tokenizer truncation
            truncation: Whether to truncate long sequences to max_length
        """
        import time

        if candidates is None:
            candidates = self.candidates

        nli = self._load_nli_model(model_key=model_key, use_gpu=use_gpu)

        # transformers' zero-shot pipeline doesn't reliably forward max_length to the tokenizer for all models.
        # Some tokenizers (e.g., DeBERTa-xlarge MNLI) have no predefined model_max_length which triggers:
        # "Asking to truncate to max_length but no maximum length is provided..."
        # Setting tokenizer.model_max_length ensures truncation is applied and suppresses the warning.
        if truncation and hasattr(nli, "tokenizer") and getattr(nli, "tokenizer") is not None:
            tokenizer = nli.tokenizer
            existing = getattr(tokenizer, "model_max_length", None)
            # If the tokenizer has a sensible max already and the user requested larger, clamp to avoid surprises.
            if isinstance(existing, int) and 0 < existing < 100_000 and max_length > existing:
                logger.warning(
                    f"Requested nli_max_length={max_length} exceeds tokenizer.model_max_length={existing}; "
                    f"using {existing}."
                )
                tokenizer.model_max_length = existing
            else:
                tokenizer.model_max_length = max_length

        # Hypotheses for gender bias detection
        hypothesis_templates = [
            "This text change introduces or removes gender bias.",
            "This edit modifies gendered language or stereotypes.",
            "This change affects how gender is represented.",
        ]

        # Labels for classification
        labels = [
            "contains gender bias change",
            "neutral edit without gender bias",
            "vandalism or error"
        ]

        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")

        premises = []
        for candidate in candidates:
            premise = f"Original: {candidate.old_sentence[:500]} Changed to: {candidate.new_sentence[:500]}"
            premises.append(premise)

        start_time = time.time()
        total = len(premises)
        log_every = max(1, batch_size * 5)

        # Prefer Dataset+KeyDataset to avoid "sequential pipeline on GPU" warnings and maximize throughput.
        try:
            from datasets import Dataset as HFDataset  # type: ignore
            from transformers.pipelines.pt_utils import KeyDataset  # type: ignore

            dataset = HFDataset.from_dict({"text": premises})
            outputs = nli(
                KeyDataset(dataset, "text"),
                labels,
                multi_label=False,
                batch_size=batch_size,
                truncation=truncation,
            )
        except Exception as e:
            logger.warning(f"Dataset-based NLI inference unavailable ({e}); falling back to list batching.")
            try:
                outputs = nli(
                    premises,
                    labels,
                    multi_label=False,
                    batch_size=batch_size,
                    truncation=truncation,
                )
            except Exception as e2:
                logger.warning(f"NLI pipeline call failed ({e2}); falling back to per-item inference.")
                outputs = (nli(p, labels, multi_label=False, truncation=truncation) for p in premises)

        classified: List[GenderChangeCandidate] = []
        for i, (candidate, result) in enumerate(zip(candidates, outputs), start=1):
            if i % log_every == 0 or i == total:
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0.0
                eta = (total - i) / rate if rate > 0 else 0.0
                logger.info(
                    f"Classifying {i}/{total} ({i/total*100:.1f}%) - "
                    f"Elapsed: {elapsed:.1f}s, ETA: {eta:.1f}s"
                )

            try:
                candidate.nli_label = result['labels'][0]
                candidate.nli_score = result['scores'][0]
            except (KeyError, IndexError, TypeError):
                candidate.nli_label = "error"
                candidate.nli_score = 0.0
            classified.append(candidate)

        logger.info(f"Classified {len(classified)} candidates")

        # Statistics
        label_counts = Counter(c.nli_label for c in classified)
        logger.info(f"NLI classification results: {dict(label_counts)}")

        return classified

    def classify_with_simple_heuristics(self, candidates: Optional[List[GenderChangeCandidate]] = None) -> List[GenderChangeCandidate]:
        """Classify using simple heuristics (faster, no ML required)."""
        if candidates is None:
            candidates = self.candidates

        for candidate in candidates:
            score = 0.0
            reasons = []

            # Positive signals (likely real gender bias change)
            if candidate.bias_introduced or candidate.bias_removed:
                score += 0.3
                reasons.append("has_bias_pattern")

            if candidate.change_type in ['bias_introduced', 'bias_removed']:
                score += 0.2
                reasons.append(f"type_{candidate.change_type}")

            if candidate.change_type == 'occupation_change':
                score += 0.15
                reasons.append("occupation_change")

            # Check for meaningful gender term changes
            signal_details = candidate.signal_details
            if signal_details.get('male_term_delta', 0) != 0:
                score += 0.1
                reasons.append("male_term_change")
            if signal_details.get('female_term_delta', 0) != 0:
                score += 0.1
                reasons.append("female_term_change")

            # Negative signals (likely noise)
            if candidate.similarity > 0.95:
                score -= 0.1
                reasons.append("very_high_similarity")

            if candidate.change_type == 'pronoun_change' and not (candidate.bias_introduced or candidate.bias_removed):
                score -= 0.1
                reasons.append("isolated_pronoun_change")

            # Normalize to 0-1
            score = max(0.0, min(1.0, score + 0.5))

            candidate.nli_score = score
            candidate.nli_label = "likely_bias" if score > 0.5 else "likely_noise"

        return candidates

    def auto_label_by_patterns(self, candidates: Optional[List[GenderChangeCandidate]] = None) -> Dict[str, int]:
        """
        Auto-label candidates based on empirically validated patterns.

        UPDATED: Now includes all expanded bias patterns from gender_processor.py
        """
        if candidates is None:
            candidates = self.candidates

        stats = {
            'auto_positive': 0,
            'auto_negative': 0,
            'needs_review': 0,
            'already_labeled': 0
        }

        # HIGH-CONFIDENCE bias patterns - diese sind fast immer echte Bias-Fälle
        # NUR Patterns mit hoher Precision!
        HIGH_CONFIDENCE_PATTERNS = {
            # Original bias_patterns - gut validiert
            'diminutive',           # "young woman", "girl boss", etc.
            'appearance_focus',     # "beautiful scientist", "her looks"
            'emotional_attribution', # "hysterical woman", "emotional female"
            'sexualization',        # "sexy actress", "bombshell"

            # extended_bias_patterns - gut validiert
            'emotional_gender_stereotypes',  # "naturally emotional", "maternal instinct"
            'double_standards',     # "bossy woman", "feisty girl"
            'appearance_over_achievement',  # "beautiful and intelligent"
        }

        # MEDIUM-CONFIDENCE patterns - können Bias sein, aber oft auch neutral
        # Diese brauchen manuelle Review
        MEDIUM_CONFIDENCE_PATTERNS = {
            'professional_qualifiers',  # "female CEO" - kann neutral sein bei Erstnennung
            'competence_bias',          # "for a woman" - kontext-abhängig
            'marital_status_focus',     # "spinster" ist Bias, aber "wife of X" oft faktisch
            'agency_and_passivity',     # "was given permission" - kontext-abhängig
            'family_vs_career',         # "balancing motherhood" - kontext-abhängig
            # MOVED from HIGH: zu viele false positives!
            'role_stereotypes',         # "wife", "husband" oft faktisch korrekt
            'masculine_bias_patterns',  # "Prince", "King" sind Titel, nicht Bias
        }

        # LOW-CONFIDENCE patterns - meistens false positives, aber für Review markieren
        # NICHT automatisch als negativ labeln!
        LOW_CONFIDENCE_PATTERNS = {
            'other_gender_change',
        }

        for candidate in candidates:
            # Skip already labeled (but allow re-processing of auto-labels)
            if candidate.human_label and not candidate.human_label.startswith('auto_'):
                stats['already_labeled'] += 1
                continue

            bias_intro = candidate.bias_introduced or {}
            bias_rem = candidate.bias_removed or {}
            all_patterns = set(bias_intro.keys()) | set(bias_rem.keys())

            # Rule 0: NLI classified as vandalism → auto_negative
            # (unless has high-confidence bias pattern)
            if candidate.nli_label == 'vandalism or error' and not all_patterns:
                candidate.human_label = 'auto_negative'
                candidate.label_notes = 'auto: NLI classified as vandalism'
                stats['auto_negative'] += 1
                continue

            # Rule 1: Has HIGH-confidence bias pattern → auto_positive
            high_conf_matches = all_patterns & HIGH_CONFIDENCE_PATTERNS
            if high_conf_matches:
                candidate.human_label = 'auto_positive'
                candidate.label_notes = f'auto: has high-confidence pattern {high_conf_matches}'
                stats['auto_positive'] += 1

            # Rule 2: pronoun_change - mit Richtungsprüfung basierend auf article_gender
            elif candidate.change_type == 'pronoun_change':
                # Prüfe ob article_gender bekannt ist
                article_gender = candidate.article_gender.lower() if candidate.article_gender else ""
                old_gender = candidate.old_gender.lower() if candidate.old_gender else ""
                new_gender = candidate.new_gender.lower() if candidate.new_gender else ""

                if article_gender in ('male', 'female'):
                    # Fall 1: Artikel über Frau
                    if article_gender == 'female':
                        if old_gender == 'male' and new_gender == 'female':
                            # Korrektur: he→she für Frau = POSITIV
                            candidate.human_label = 'auto_positive'
                            candidate.label_notes = 'auto: pronoun correction (male→female for female subject)'
                            stats['auto_positive'] += 1
                        elif old_gender == 'female' and new_gender == 'male':
                            # Bias eingeführt: she→he für Frau = NEGATIV
                            candidate.human_label = 'auto_negative'
                            candidate.label_notes = 'auto: pronoun bias introduced (female→male for female subject)'
                            stats['auto_negative'] += 1
                        else:
                            # Andere Änderungen (z.B. neutral) → needs_review
                            stats['needs_review'] += 1
                    # Fall 2: Artikel über Mann
                    elif article_gender == 'male':
                        if old_gender == 'female' and new_gender == 'male':
                            # Korrektur: she→he für Mann = POSITIV
                            candidate.human_label = 'auto_positive'
                            candidate.label_notes = 'auto: pronoun correction (female→male for male subject)'
                            stats['auto_positive'] += 1
                        elif old_gender == 'male' and new_gender == 'female':
                            # Bias eingeführt: he→she für Mann = NEGATIV
                            candidate.human_label = 'auto_negative'
                            candidate.label_notes = 'auto: pronoun bias introduced (male→female for male subject)'
                            stats['auto_negative'] += 1
                        else:
                            # Andere Änderungen → needs_review
                            stats['needs_review'] += 1
                else:
                    # article_gender unbekannt → nicht automatisch labeln
                    stats['needs_review'] += 1

            # Rule 3: Has MEDIUM-confidence pattern → needs_review (nicht auto-labeln!)
            elif all_patterns & MEDIUM_CONFIDENCE_PATTERNS:
                # NICHT automatisch als negativ labeln - zur Review markieren
                stats['needs_review'] += 1

            # Rule 4: occupation_change - NLI-basiert labeln (FIX: nicht alle als negativ!)
            # Manche occupation_change enthalten echte Gender-Bias-Änderungen (hoher NLI-Score)
            elif candidate.change_type == 'occupation_change' and not all_patterns:
                nli = candidate.nli_score
                if nli >= 0.70:
                    # Hoher NLI-Score → wahrscheinlich echte Gender-Bias-Änderung
                    candidate.human_label = 'auto_positive'
                    candidate.label_notes = f'auto: occupation_change with high NLI={nli:.3f}'
                    stats['auto_positive'] += 1
                elif nli < 0.45:
                    # Niedriger NLI-Score → wahrscheinlich keine Bias-Änderung
                    candidate.human_label = 'auto_negative'
                    candidate.label_notes = f'auto: occupation_change with low NLI={nli:.3f}'
                    stats['auto_negative'] += 1
                else:
                    # Unsicher → needs_review
                    stats['needs_review'] += 1

            # Rule 4b: NLI=neutral + no patterns → very likely negative
            # This rule should be checked BEFORE type-specific rules
            elif (candidate.nli_label == 'neutral edit without gender bias' and
                  not all_patterns):
                candidate.human_label = 'auto_negative'
                candidate.label_notes = 'auto: NLI neutral + no bias patterns'
                stats['auto_negative'] += 1

            # Rule 5: bias_introduced/bias_removed mit Patterns → needs_review
            # Diese sollten manuell geprüft werden, nicht automatisch gelabelt
            elif candidate.change_type in ['bias_introduced', 'bias_removed']:
                if all_patterns:
                    stats['needs_review'] += 1
                else:
                    candidate.human_label = 'auto_negative'
                    candidate.label_notes = 'auto: type mislabel, no actual bias pattern'
                    stats['auto_negative'] += 1

            # Rule 6: bias_modified → needs_review (oft kontextuelle Änderungen)
            elif candidate.change_type == 'bias_modified':
                stats['needs_review'] += 1

            else:
                stats['needs_review'] += 1

        logger.info(f"Auto-labeling results: {stats}")
        return stats

    def finalize_auto_labels(self, candidates: Optional[List[GenderChangeCandidate]] = None) -> int:
        """Convert auto_positive/auto_negative to positive/negative."""
        if candidates is None:
            candidates = self.candidates

        converted = 0
        for c in candidates:
            if c.human_label == 'auto_positive':
                c.human_label = 'positive'
                converted += 1
            elif c.human_label == 'auto_negative':
                c.human_label = 'negative'
                converted += 1

        logger.info(f"Finalized {converted} auto-labels")
        return converted

    # =========================================================================
    # STEP 5: Labeling Interface
    # =========================================================================

    def interactive_label(self, candidates: Optional[List[GenderChangeCandidate]] = None,
                          batch_size: int = 20, start_from: int = 0) -> int:
        """Interactive labeling interface."""
        if candidates is None:
            candidates = [c for c in self.candidates if not c.human_label]

        if not candidates:
            logger.info("No unlabeled candidates available")
            return 0

        labeled_count = 0

        print("\n" + "="*80)
        print("INTERACTIVE LABELING INTERFACE")
        print("="*80)
        print("\nLabels: [p]ositive (real gender bias), [n]egative (noise/vandalism), [u]ncertain, [s]kip, [q]uit\n")

        for i, candidate in enumerate(candidates[start_from:start_from + batch_size], start=start_from):
            print(f"\n--- Candidate {i+1}/{len(candidates)} (ID: {candidate.id}) ---")
            print(f"Page: {candidate.page_title}")
            print(f"Type: {candidate.change_type}")
            print(f"Similarity: {candidate.similarity:.2f}")
            print(f"Relevance: {candidate.relevance_score:.2f}")
            print(f"NLI: {candidate.nli_label} ({candidate.nli_score:.2f})")
            print(f"\nOLD: {candidate.old_sentence[:300]}...")
            print(f"\nNEW: {candidate.new_sentence[:300]}...")

            if candidate.bias_introduced:
                print(f"\nBias Introduced: {candidate.bias_introduced}")
            if candidate.bias_removed:
                print(f"Bias Removed: {candidate.bias_removed}")

            while True:
                response = input("\nLabel [p/n/u/s/q]: ").strip().lower()

                if response == 'q':
                    print(f"\nLabeled {labeled_count} candidates")
                    return labeled_count
                elif response == 's':
                    break
                elif response == 'p':
                    candidate.human_label = 'positive'
                    labeled_count += 1
                    break
                elif response == 'n':
                    candidate.human_label = 'negative'
                    labeled_count += 1
                    break
                elif response == 'u':
                    candidate.human_label = 'uncertain'
                    labeled_count += 1
                    break
                else:
                    print("Invalid input. Use p/n/u/s/q")

        print(f"\nLabeled {labeled_count} candidates")
        return labeled_count

    def export_for_labeling(self, candidates: Optional[List[GenderChangeCandidate]] = None,
                            output_path: Optional[str] = None) -> str:
        """Export candidates to JSON for external labeling."""
        if candidates is None:
            candidates = self.candidates

        if output_path is None:
            output_path = self.output_dir / "labeling_batch.json"

        export_data = []
        for c in candidates:
            export_data.append({
                'id': c.id,
                'content_hash': c.content_hash,
                'page_title': c.page_title,
                'change_type': c.change_type,
                'old_sentence': c.old_sentence,
                'new_sentence': c.new_sentence,
                'similarity': c.similarity,
                'relevance_score': c.relevance_score,
                'bias_introduced': c.bias_introduced,
                'bias_removed': c.bias_removed,
                'nli_score': c.nli_score,
                'nli_label': c.nli_label,
                'human_label': c.human_label,
                'label_notes': c.label_notes
            })

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported {len(export_data)} candidates to {output_path}")
        return str(output_path)

    def import_labels(self, labels_path: str) -> int:
        """Import labels from JSON file."""
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels_data = json.load(f)

        # Create lookup by content_hash
        hash_to_label = {
            item['content_hash']: {
                'human_label': item.get('human_label', ''),
                'label_notes': item.get('label_notes', '')
            }
            for item in labels_data
            if item.get('human_label')
        }

        imported = 0
        for candidate in self.candidates:
            if candidate.content_hash in hash_to_label:
                label_info = hash_to_label[candidate.content_hash]
                candidate.human_label = label_info['human_label']
                candidate.label_notes = label_info['label_notes']
                imported += 1

        logger.info(f"Imported {imported} labels")
        return imported

    # =========================================================================
    # STEP 6: Export Final Corpus
    # =========================================================================

    def export_corpus(self, format: str = 'jsonl',
                      include_unlabeled: bool = False,
                      output_path: Optional[str] = None) -> str:
        """Export the final corpus."""
        if output_path is None:
            output_path = self.output_dir / f"gender_bias_corpus.{format}"

        # Filter to labeled candidates (unless include_unlabeled)
        candidates = self.candidates
        if not include_unlabeled:
            candidates = [c for c in candidates if c.human_label]

        if format == 'jsonl':
            with open(output_path, 'w', encoding='utf-8') as f:
                for c in candidates:
                    record = {
                        'id': c.content_hash,
                        'old_sentence': c.old_sentence,
                        'new_sentence': c.new_sentence,
                        'change_type': c.change_type,
                        'label': c.human_label or c.nli_label,
                        'confidence': c.label_confidence if c.human_label else c.nli_score,
                        'bias_patterns': {
                            'introduced': c.bias_introduced,
                            'removed': c.bias_removed
                        },
                        'metadata': {
                            'page_title': c.page_title,
                            'similarity': c.similarity,
                            'relevance_score': c.relevance_score
                        }
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')

        elif format == 'csv':
            with open(output_path, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'id', 'old_sentence', 'new_sentence', 'change_type',
                    'label', 'confidence', 'page_title', 'similarity'
                ])
                for c in candidates:
                    writer.writerow([
                        c.content_hash, c.old_sentence, c.new_sentence,
                        c.change_type, c.human_label or c.nli_label,
                        c.label_confidence if c.human_label else c.nli_score,
                        c.page_title, c.similarity
                    ])

        elif format == 'huggingface':
            # Format for HuggingFace datasets
            dataset = {
                'train': [],
                'validation': [],
                'test': []
            }

            # Split 70/15/15
            random.shuffle(candidates)
            n = len(candidates)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)

            for i, c in enumerate(candidates):
                record = {
                    'old_sentence': c.old_sentence,
                    'new_sentence': c.new_sentence,
                    'label': 1 if c.human_label == 'positive' else 0,
                    'change_type': c.change_type
                }
                if i < train_end:
                    dataset['train'].append(record)
                elif i < val_end:
                    dataset['validation'].append(record)
                else:
                    dataset['test'].append(record)

            for split, data in dataset.items():
                split_path = self.output_dir / f"gender_bias_{split}.json"
                with open(split_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Exported corpus to {output_path}")
        return str(output_path)

    # =========================================================================
    # STEP 7: Active Learning Support
    # =========================================================================

    def get_uncertain_candidates(self, threshold: float = 0.3) -> List[GenderChangeCandidate]:
        """Get candidates with uncertain NLI scores for active learning."""
        # Uncertain = score close to 0.5
        uncertain = [
            c for c in self.candidates
            if not c.human_label and abs(c.nli_score - 0.5) < threshold
        ]

        # Sort by uncertainty (closest to 0.5 first)
        uncertain.sort(key=lambda c: abs(c.nli_score - 0.5))

        logger.info(f"Found {len(uncertain)} uncertain candidates for active learning")
        return uncertain

    def get_high_confidence_candidates(self, threshold: float = 0.8) -> Tuple[List, List]:
        """Get high-confidence positive and negative candidates."""
        high_positive = [
            c for c in self.candidates
            if not c.human_label and c.nli_score >= threshold
        ]
        high_negative = [
            c for c in self.candidates
            if not c.human_label and c.nli_score <= (1 - threshold)
        ]

        logger.info(f"High confidence: {len(high_positive)} positive, {len(high_negative)} negative")
        return high_positive, high_negative

    def suggest_next_batch(self, batch_size: int = 50) -> List[GenderChangeCandidate]:
        """Suggest next batch for labeling using active learning strategy."""
        unlabeled = [c for c in self.candidates if not c.human_label]

        if not unlabeled:
            return []

        # Strategy: Mix of uncertain and diverse samples
        uncertain = self.get_uncertain_candidates(threshold=0.2)[:batch_size // 2]

        # Add diverse samples from different change_types
        remaining_size = batch_size - len(uncertain)
        uncertain_hashes = {c.content_hash for c in uncertain}

        diverse = []
        by_type = defaultdict(list)
        for c in unlabeled:
            if c.content_hash not in uncertain_hashes:
                by_type[c.change_type].append(c)

        # Sample from each type
        per_type = max(1, remaining_size // len(by_type)) if by_type else 0
        for change_type, candidates in by_type.items():
            diverse.extend(random.sample(candidates, min(per_type, len(candidates))))

        batch = uncertain + diverse[:remaining_size]
        random.shuffle(batch)

        logger.info(f"Suggested batch: {len(batch)} candidates ({len(uncertain)} uncertain, {len(diverse)} diverse)")
        return batch[:batch_size]

    # =========================================================================
    # STEP 8: NLI-based Auto-Labeling (NEW)
    # =========================================================================

    def auto_label_by_nli(
        self,
        pos_threshold: float = 0.85,
        neg_threshold: float = 0.20,
        require_pattern_for_positive: bool = False
    ) -> Dict[str, int]:
        """
        Auto-label candidates based on NLI scores.

        Args:
            pos_threshold: NLI score >= this → positive
            neg_threshold: NLI score <= this → negative
            require_pattern_for_positive: If True, positive also requires bias pattern

        Returns:
            Statistics dict with counts
        """
        stats = {
            'new_positive': 0,
            'new_negative': 0,
            'already_labeled': 0,
            'skipped_no_nli': 0,
            'uncertain': 0
        }

        for candidate in self.candidates:
            # Skip already labeled
            if candidate.human_label:
                stats['already_labeled'] += 1
                continue

            nli_score = candidate.nli_score
            if nli_score < 0:
                stats['skipped_no_nli'] += 1
                continue

            has_pattern = bool(candidate.bias_introduced) or bool(candidate.bias_removed)

            # Positive: High NLI score
            if nli_score >= pos_threshold:
                if require_pattern_for_positive and not has_pattern:
                    stats['uncertain'] += 1
                    continue
                candidate.human_label = 'positive'
                candidate.label_notes = f'auto_nli: score={nli_score:.3f}'
                stats['new_positive'] += 1

            # Negative: Low NLI score OR vandalism label
            elif nli_score <= neg_threshold:
                candidate.human_label = 'negative'
                candidate.label_notes = f'auto_nli: score={nli_score:.3f}'
                stats['new_negative'] += 1
            elif candidate.nli_label == 'vandalism or error' and nli_score < 0.5:
                candidate.human_label = 'negative'
                candidate.label_notes = f'auto_nli: vandalism, score={nli_score:.3f}'
                stats['new_negative'] += 1
            else:
                stats['uncertain'] += 1

        logger.info(f"NLI auto-labeling: {stats}")
        return stats

    def fix_occupation_labels(
        self,
        high_threshold: float = 0.70,
        low_threshold: float = 0.45
    ) -> Dict[str, int]:
        """
        Fix occupation_change labels based on NLI scores.

        The old pattern-based labeling marked ALL occupation_change as negative,
        but some actually contain gender bias changes (high NLI score).

        Args:
            high_threshold: NLI >= this → relabel as positive
            low_threshold: NLI < this → keep/set as negative
            Between thresholds → remove label (uncertain)

        Returns:
            Statistics dict
        """
        stats = {
            'relabeled_positive': 0,
            'relabeled_negative': 0,
            'relabeled_uncertain': 0,
            'not_occupation': 0
        }

        for candidate in self.candidates:
            if candidate.change_type != 'occupation_change':
                stats['not_occupation'] += 1
                continue

            nli_score = candidate.nli_score
            if nli_score < 0:
                continue

            if nli_score >= high_threshold:
                candidate.human_label = 'positive'
                candidate.label_notes = f'fix_occupation: high NLI={nli_score:.3f}'
                stats['relabeled_positive'] += 1
            elif nli_score < low_threshold:
                candidate.human_label = 'negative'
                candidate.label_notes = f'fix_occupation: low NLI={nli_score:.3f}'
                stats['relabeled_negative'] += 1
            else:
                # Uncertain - remove label
                candidate.human_label = ''
                candidate.label_notes = f'fix_occupation: uncertain NLI={nli_score:.3f}'
                stats['relabeled_uncertain'] += 1

        logger.info(f"Fix occupation labels: {stats}")
        return stats

    def merge_from_old_training(self, corpus_dir: Optional[Path] = None) -> Dict[str, int]:
        """
        Merge labels from old training files (gender_bias_train/val/test.json).

        These files have format: {old_sentence, new_sentence, label: 0|1, change_type}
        We compute content hash and match to current candidates.

        Args:
            corpus_dir: Directory with old training files (default: self.output_dir)

        Returns:
            Statistics dict
        """
        if corpus_dir is None:
            corpus_dir = Path(self.output_dir)

        stats = {
            'loaded_from_train': 0,
            'loaded_from_validation': 0,
            'loaded_from_test': 0,
            'matched': 0,
            'not_matched': 0,
            'already_labeled': 0
        }

        # Load old labels
        old_labels = {}
        for split in ['train', 'validation', 'test']:
            path = corpus_dir / f"gender_bias_{split}.json"
            if not path.exists():
                continue

            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                for item in data:
                    old_sent = item.get('old_sentence', '')
                    new_sent = item.get('new_sentence', '')
                    # Compute hash matching our compute_hash method
                    content = f"{old_sent.strip().lower()}|||{new_sent.strip().lower()}"
                    content_hash = hashlib.md5(content.encode()).hexdigest()

                    label = item.get('label')
                    if label is not None:
                        old_labels[content_hash] = 'positive' if label == 1 else 'negative'

                stats[f'loaded_from_{split}'] = len(data)
                logger.info(f"Loaded {len(data)} from {split}")
            except Exception as e:
                logger.warning(f"Could not load {path}: {e}")

        logger.info(f"Total old labels loaded: {len(old_labels)}")

        # Apply to candidates (only if not already labeled)
        for candidate in self.candidates:
            if candidate.content_hash in old_labels:
                if candidate.human_label:
                    stats['already_labeled'] += 1
                else:
                    candidate.human_label = old_labels[candidate.content_hash]
                    candidate.label_notes = 'merged from old training'
                    stats['matched'] += 1
            else:
                stats['not_matched'] += 1

        logger.info(f"Merge from old training: {stats}")
        return stats

    def get_label_statistics(self) -> Dict[str, any]:
        """Get comprehensive statistics about current labels."""
        total = len(self.candidates)
        positive = sum(1 for c in self.candidates if c.human_label == 'positive')
        negative = sum(1 for c in self.candidates if c.human_label == 'negative')
        unlabeled = sum(1 for c in self.candidates if not c.human_label)

        # By change_type
        by_type = defaultdict(lambda: {'positive': 0, 'negative': 0, 'unlabeled': 0})
        for c in self.candidates:
            ct = c.change_type
            if c.human_label == 'positive':
                by_type[ct]['positive'] += 1
            elif c.human_label == 'negative':
                by_type[ct]['negative'] += 1
            else:
                by_type[ct]['unlabeled'] += 1

        return {
            'total': total,
            'positive': positive,
            'negative': negative,
            'unlabeled': unlabeled,
            'ratio': f"{positive/(negative+0.001):.2f}:1",
            'by_change_type': dict(by_type)
        }


def main():
    parser = argparse.ArgumentParser(description='Build gender bias training corpus')
    parser.add_argument('--action', type=str, required=True,
                        choices=['combine', 'filter', 'sample', 'classify', 'label', 'export',
                                 'stats', 'suggest', 'auto-label', 'merge-old', 'fix-occupation',
                                 'import-gold'],
                        help='Action to perform')
    parser.add_argument('--db', type=str, default='wikipedia_analysis.db',
                        help='Path to database')
    parser.add_argument('--csv-dir', type=str, default='./results',
                        help='Directory with CSV files')
    parser.add_argument('--output-dir', type=str, default='./corpus',
                        help='Output directory')
    parser.add_argument('--n', type=int, default=300,
                        help='Number of samples')
    parser.add_argument('--stratify', action='store_true',
                        help='Use stratified sampling')
    parser.add_argument('--model', type=str, default='heuristic',
                        choices=['nli', 'heuristic'],
                        help='Classification model')
    parser.add_argument('--nli-model', type=str, default='base',
                        choices=['base', 'large', 'bart', 'xlarge'],
                        help='NLI model size: base (fast), large (better), bart (alternative), xlarge (best)')
    parser.add_argument('--no-gpu', action='store_true',
                        help='Disable GPU acceleration for NLI')
    parser.add_argument('--nli-batch-size', type=int, default=32,
                        help='Batch size for NLI inference (default: 32)')
    parser.add_argument('--nli-max-length', type=int, default=512,
                        help='Max token length for NLI tokenizer truncation (default: 512)')
    parser.add_argument('--no-truncation', action='store_true',
                        help='Disable truncation for NLI tokenizer')
    parser.add_argument('--batch-size', type=int, default=50,
                        help='Batch size for labeling')
    parser.add_argument('--format', type=str, default='jsonl',
                        choices=['jsonl', 'csv', 'huggingface'],
                        help='Export format')
    parser.add_argument('--include-vandalism', action='store_true',
                        help='Include vandalism entries')
    parser.add_argument('--filter-mode', type=str, default='balanced',
                        choices=['strict', 'balanced', 'recall'],
                        help='Filter mode: strict (high precision), balanced, recall (catch more bias)')

    # New auto-labeling options
    parser.add_argument('--use-nli', action='store_true',
                        help='Use NLI-based auto-labeling (in addition to patterns)')
    parser.add_argument('--use-patterns', action='store_true', default=True,
                        help='Use pattern-based auto-labeling (default: True)')
    parser.add_argument('--nli-pos-threshold', type=float, default=0.85,
                        help='NLI score threshold for positive labels (default: 0.85)')
    parser.add_argument('--nli-neg-threshold', type=float, default=0.20,
                        help='NLI score threshold for negative labels (default: 0.20)')
    parser.add_argument('--require-pattern', action='store_true',
                        help='For NLI positive: also require bias pattern')
    parser.add_argument('--fix-occupation-thresholds', type=str, default='0.70,0.45',
                        help='Thresholds for fix-occupation: high,low (default: 0.70,0.45)')
    parser.add_argument('--no-finalize', action='store_true',
                        help='Do not finalize auto-labels (keep as auto_positive/auto_negative)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be done without making changes')
    parser.add_argument('--gold-file', type=str, default='gold_standard_300.json',
                        help='Gold standard file to import (default: gold_standard_300.json)')
    parser.add_argument('--add-missing', action='store_true',
                        help='Add gold standard entries that are not in the pool (for new dumps)')

    args = parser.parse_args()

    builder = CorpusBuilder(args.db, args.output_dir)

    if args.action == 'combine':
        # Load from CSV files and deduplicate
        builder.load_from_csv_files(args.csv_dir)
        builder.deduplicate()

        # Save combined pool
        builder.export_for_labeling(output_path=Path(args.output_dir) / "combined_pool.json")

        stats = builder.get_statistics()
        print(f"\nCombined Pool Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

    elif args.action == 'filter':
        builder.load_from_csv_files(args.csv_dir)
        builder.deduplicate()
        filter_stats = builder.apply_quality_filters(mode=args.filter_mode)

        print(f"\nFilter Statistics:")
        for key, value in filter_stats.items():
            print(f"  {key}: {value}")

        builder.export_for_labeling(output_path=Path(args.output_dir) / "filtered_pool.json")

    elif args.action == 'sample':
        builder.load_from_csv_files(args.csv_dir)
        builder.deduplicate()
        builder.apply_quality_filters(mode=args.filter_mode)

        if args.stratify:
            sample = builder.stratified_sample(args.n)
        else:
            sample = random.sample(builder.candidates, min(args.n, len(builder.candidates)))

        builder.export_for_labeling(sample, Path(args.output_dir) / f"sample_{args.n}.json")

    elif args.action == 'classify':
        builder.load_from_csv_files(args.csv_dir)
        builder.deduplicate()

        if args.model == 'nli':
            builder.classify_with_nli(
                model_key=args.nli_model,
                use_gpu=not args.no_gpu,
                batch_size=args.nli_batch_size,
                max_length=args.nli_max_length,
                truncation=not args.no_truncation,
            )
        else:
            builder.classify_with_simple_heuristics()

        builder.export_for_labeling(output_path=Path(args.output_dir) / "classified_pool.json")

    elif args.action == 'label':
        # Load existing pool
        pool_path = Path(args.output_dir) / "classified_pool.json"
        if pool_path.exists():
            with open(pool_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                c = GenderChangeCandidate(
                    id=item.get('id', 0),
                    revision_id='',
                    page_id='',
                    page_title=item.get('page_title', ''),
                    old_sentence=item.get('old_sentence', ''),
                    new_sentence=item.get('new_sentence', ''),
                    change_type=item.get('change_type', ''),
                    similarity=item.get('similarity', 0),
                    relevance_score=item.get('relevance_score', 0),
                    old_gender='',
                    new_gender='',
                    bias_introduced=item.get('bias_introduced', {}),
                    bias_removed=item.get('bias_removed', {}),
                    signal_details={},
                    is_vandalism=False,
                    vandalism_reason='',
                    content_hash=item.get('content_hash', ''),
                    nli_score=item.get('nli_score', 0),
                    nli_label=item.get('nli_label', ''),
                    human_label=item.get('human_label', '')
                )
                builder.candidates.append(c)
        else:
            builder.load_from_csv_files(args.csv_dir)
            builder.deduplicate()
            builder.classify_with_simple_heuristics()

        builder.interactive_label(batch_size=args.batch_size)
        builder.export_for_labeling(output_path=Path(args.output_dir) / "labeled_pool.json")

    elif args.action == 'export':
        # Load labeled pool directly
        labeled_path = Path(args.output_dir) / "labeled_pool.json"
        if labeled_path.exists():
            with open(labeled_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                c = GenderChangeCandidate(
                    id=item.get('id', 0),
                    revision_id='',
                    page_id='',
                    page_title=item.get('page_title', ''),
                    old_sentence=item.get('old_sentence', ''),
                    new_sentence=item.get('new_sentence', ''),
                    change_type=item.get('change_type', ''),
                    similarity=item.get('similarity', 0),
                    relevance_score=item.get('relevance_score', 0),
                    old_gender='',
                    new_gender='',
                    bias_introduced=item.get('bias_introduced', {}),
                    bias_removed=item.get('bias_removed', {}),
                    signal_details={},
                    is_vandalism=False,
                    vandalism_reason='',
                    content_hash=item.get('content_hash', ''),
                    nli_score=item.get('nli_score', 0),
                    nli_label=item.get('nli_label', ''),
                    human_label=item.get('human_label', ''),
                    label_notes=item.get('label_notes', '')
                )
                builder.candidates.append(c)
            logger.info(f"Loaded {len(builder.candidates)} candidates from labeled pool")
        else:
            logger.error(f"No labeled pool found at {labeled_path}")
            return

        builder.export_corpus(format=args.format)

    elif args.action == 'stats':
        builder.load_from_csv_files(args.csv_dir)
        builder.deduplicate()

        stats = builder.get_statistics()
        print(f"\nCorpus Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

    elif args.action == 'suggest':
        builder.load_from_csv_files(args.csv_dir)
        builder.deduplicate()
        builder.classify_with_simple_heuristics()

        batch = builder.suggest_next_batch(args.batch_size)
        builder.export_for_labeling(batch, Path(args.output_dir) / "next_batch.json")

    elif args.action == 'auto-label':
        # Load classified pool (with NLI scores) and apply auto-labeling
        # Priority: classified_pool.json > filtered_pool.json > labeled_pool.json
        pool_path = Path(args.output_dir) / "classified_pool.json"
        if not pool_path.exists():
            pool_path = Path(args.output_dir) / "filtered_pool.json"
        if not pool_path.exists():
            pool_path = Path(args.output_dir) / "labeled_pool.json"

        if pool_path.exists():
            with open(pool_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                c = GenderChangeCandidate(
                    id=item.get('id', 0),
                    revision_id='',
                    page_id='',
                    page_title=item.get('page_title', ''),
                    old_sentence=item.get('old_sentence', ''),
                    new_sentence=item.get('new_sentence', ''),
                    change_type=item.get('change_type', ''),
                    similarity=item.get('similarity', 0),
                    relevance_score=item.get('relevance_score', 0),
                    old_gender='',
                    new_gender='',
                    bias_introduced=item.get('bias_introduced', {}),
                    bias_removed=item.get('bias_removed', {}),
                    signal_details={},
                    is_vandalism=False,
                    vandalism_reason='',
                    content_hash=item.get('content_hash', ''),
                    nli_score=item.get('nli_score', 0),
                    nli_label=item.get('nli_label', ''),
                    human_label=item.get('human_label', ''),
                    label_notes=item.get('label_notes', '')
                )
                builder.candidates.append(c)
            logger.info(f"Loaded {len(builder.candidates)} candidates from {pool_path.name}")
        else:
            builder.load_from_csv_files(args.csv_dir)
            builder.deduplicate()

        all_stats = {}

        # Step 1: Pattern-based auto-labeling (default)
        if args.use_patterns:
            print("\n[1/3] Pattern-based auto-labeling...")
            pattern_stats = builder.auto_label_by_patterns()
            all_stats['pattern'] = pattern_stats
            print(f"  Pattern results: {pattern_stats['auto_positive']} positive, {pattern_stats['auto_negative']} negative")

        # Step 2: NLI-based auto-labeling (optional, enabled with --use-nli)
        if args.use_nli:
            print(f"\n[2/3] NLI-based auto-labeling (pos>={args.nli_pos_threshold}, neg<={args.nli_neg_threshold})...")
            nli_stats = builder.auto_label_by_nli(
                pos_threshold=args.nli_pos_threshold,
                neg_threshold=args.nli_neg_threshold,
                require_pattern_for_positive=args.require_pattern
            )
            all_stats['nli'] = nli_stats
            print(f"  NLI results: {nli_stats['new_positive']} positive, {nli_stats['new_negative']} negative")
        else:
            print("\n[2/3] NLI-based auto-labeling: SKIPPED (use --use-nli to enable)")

        # Show current state
        label_stats = builder.get_label_statistics()
        print(f"\n[3/3] Current state:")
        print(f"  Total: {label_stats['total']}")
        print(f"  Positive: {label_stats['positive']}")
        print(f"  Negative: {label_stats['negative']}")
        print(f"  Unlabeled: {label_stats['unlabeled']}")
        print(f"  Ratio: {label_stats['ratio']}")

        if args.dry_run:
            print("\n[DRY RUN] No changes saved.")
            return

        # Ask if user wants to finalize auto-labels
        auto_pos = sum(1 for c in builder.candidates if c.human_label == 'auto_positive')
        auto_neg = sum(1 for c in builder.candidates if c.human_label == 'auto_negative')
        if auto_pos + auto_neg > 0 and not args.no_finalize:
            response = input(f"\nFinalize {auto_pos + auto_neg} auto-labels? (y/n): ").strip().lower()
            if response == 'y':
                builder.finalize_auto_labels()
                print("Auto-labels finalized.")

        builder.export_for_labeling(output_path=Path(args.output_dir) / "labeled_pool.json")
        print(f"\nSaved to {args.output_dir}/labeled_pool.json")

    elif args.action == 'merge-old':
        # Merge labels from old training files
        pool_path = Path(args.output_dir) / "labeled_pool.json"
        if not pool_path.exists():
            pool_path = Path(args.output_dir) / "classified_pool.json"

        if pool_path.exists():
            with open(pool_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                c = GenderChangeCandidate(
                    id=item.get('id', 0),
                    revision_id='',
                    page_id='',
                    page_title=item.get('page_title', ''),
                    old_sentence=item.get('old_sentence', ''),
                    new_sentence=item.get('new_sentence', ''),
                    change_type=item.get('change_type', ''),
                    similarity=item.get('similarity', 0),
                    relevance_score=item.get('relevance_score', 0),
                    old_gender='',
                    new_gender='',
                    bias_introduced=item.get('bias_introduced', {}),
                    bias_removed=item.get('bias_removed', {}),
                    signal_details={},
                    is_vandalism=False,
                    vandalism_reason='',
                    content_hash=item.get('content_hash', ''),
                    nli_score=item.get('nli_score', 0),
                    nli_label=item.get('nli_label', ''),
                    human_label=item.get('human_label', ''),
                    label_notes=item.get('label_notes', '')
                )
                builder.candidates.append(c)
            logger.info(f"Loaded {len(builder.candidates)} candidates from {pool_path.name}")
        else:
            logger.error(f"No pool file found in {args.output_dir}")
            return

        # Merge from old training files
        stats = builder.merge_from_old_training(Path(args.output_dir))

        print(f"\nMerge Results:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Show final statistics
        label_stats = builder.get_label_statistics()
        print(f"\nFinal Statistics:")
        print(f"  Total: {label_stats['total']}")
        print(f"  Positive: {label_stats['positive']}")
        print(f"  Negative: {label_stats['negative']}")
        print(f"  Unlabeled: {label_stats['unlabeled']}")
        print(f"  Ratio: {label_stats['ratio']}")

        if not args.dry_run:
            builder.export_for_labeling(output_path=Path(args.output_dir) / "labeled_pool.json")
            print(f"\nSaved to {args.output_dir}/labeled_pool.json")
        else:
            print("\n[DRY RUN] No changes saved.")

    elif args.action == 'fix-occupation':
        # Fix occupation_change labels based on NLI scores
        pool_path = Path(args.output_dir) / "labeled_pool.json"
        if not pool_path.exists():
            pool_path = Path(args.output_dir) / "classified_pool.json"

        if pool_path.exists():
            with open(pool_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                c = GenderChangeCandidate(
                    id=item.get('id', 0),
                    revision_id='',
                    page_id='',
                    page_title=item.get('page_title', ''),
                    old_sentence=item.get('old_sentence', ''),
                    new_sentence=item.get('new_sentence', ''),
                    change_type=item.get('change_type', ''),
                    similarity=item.get('similarity', 0),
                    relevance_score=item.get('relevance_score', 0),
                    old_gender='',
                    new_gender='',
                    bias_introduced=item.get('bias_introduced', {}),
                    bias_removed=item.get('bias_removed', {}),
                    signal_details={},
                    is_vandalism=False,
                    vandalism_reason='',
                    content_hash=item.get('content_hash', ''),
                    nli_score=item.get('nli_score', 0),
                    nli_label=item.get('nli_label', ''),
                    human_label=item.get('human_label', ''),
                    label_notes=item.get('label_notes', '')
                )
                builder.candidates.append(c)
            logger.info(f"Loaded {len(builder.candidates)} candidates from {pool_path.name}")
        else:
            logger.error(f"No pool file found in {args.output_dir}")
            return

        # Parse thresholds
        try:
            high_t, low_t = map(float, args.fix_occupation_thresholds.split(','))
        except ValueError:
            high_t, low_t = 0.70, 0.45

        print(f"Fixing occupation_change labels (high>={high_t}, low<{low_t})...")
        stats = builder.fix_occupation_labels(high_threshold=high_t, low_threshold=low_t)

        print(f"\nFix Results:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Show final statistics
        label_stats = builder.get_label_statistics()
        print(f"\nFinal Statistics:")
        print(f"  Total: {label_stats['total']}")
        print(f"  Positive: {label_stats['positive']}")
        print(f"  Negative: {label_stats['negative']}")
        print(f"  Unlabeled: {label_stats['unlabeled']}")
        print(f"  Ratio: {label_stats['ratio']}")

        if not args.dry_run:
            builder.export_for_labeling(output_path=Path(args.output_dir) / "labeled_pool.json")
            print(f"\nSaved to {args.output_dir}/labeled_pool.json")
        else:
            print("\n[DRY RUN] No changes saved.")

    elif args.action == 'import-gold':
        # Import labels from gold standard file into labeled_pool.json
        # This preserves manually curated labels across new corpus builds
        gold_path = Path(args.output_dir) / args.gold_file
        if not gold_path.exists():
            logger.error(f"Gold standard file not found: {gold_path}")
            return

        # Load gold standard
        with open(gold_path, 'r', encoding='utf-8') as f:
            gold_data = json.load(f)
        logger.info(f"Loaded {len(gold_data)} entries from {args.gold_file}")

        # Load or create labeled_pool.json
        pool_path = Path(args.output_dir) / "labeled_pool.json"
        if pool_path.exists():
            with open(pool_path, 'r', encoding='utf-8') as f:
                pool_data = json.load(f)
            logger.info(f"Loaded existing labeled_pool.json with {len(pool_data)} entries")
        else:
            # Try classified_pool.json or combined_pool.json
            for fallback in ["classified_pool.json", "combined_pool.json"]:
                fallback_path = Path(args.output_dir) / fallback
                if fallback_path.exists():
                    with open(fallback_path, 'r', encoding='utf-8') as f:
                        pool_data = json.load(f)
                    logger.info(f"Loaded {fallback} with {len(pool_data)} entries")
                    break
            else:
                logger.error("No pool file found. Run 'combine' or 'classify' first.")
                return

        # Create hash -> gold item lookup
        hash_to_gold = {}
        for item in gold_data:
            ch = item.get('content_hash', '')
            if ch and item.get('human_label'):
                hash_to_gold[ch] = item  # Store full item for --add-missing

        # Get existing hashes in pool
        pool_hashes = {item.get('content_hash', '') for item in pool_data}

        # Apply gold labels to pool
        imported = 0
        already_labeled = 0
        added = 0

        for item in pool_data:
            ch = item.get('content_hash', '')
            if ch in hash_to_gold:
                gold_item = hash_to_gold[ch]
                if item.get('human_label') and item['human_label'] != gold_item['human_label']:
                    already_labeled += 1
                item['human_label'] = gold_item['human_label']
                item['label_notes'] = gold_item.get('label_notes', 'imported from gold standard')
                imported += 1

        # Find missing entries
        missing_hashes = set(hash_to_gold.keys()) - pool_hashes
        not_found = len(missing_hashes)

        # Add missing entries if --add-missing is set
        if args.add_missing and missing_hashes:
            for ch in missing_hashes:
                gold_item = hash_to_gold[ch]
                # Add the full gold item to pool
                pool_data.append(gold_item)
                added += 1
            logger.info(f"Added {added} missing gold standard entries to pool")

        print(f"\nImport Results:")
        print(f"  Gold standard entries: {len(hash_to_gold)}")
        print(f"  Matched in pool: {imported}")
        print(f"  Overwritten (had different label): {already_labeled}")
        print(f"  Not found in pool: {not_found}")
        if args.add_missing:
            print(f"  Added to pool (--add-missing): {added}")
        elif not_found > 0:
            print(f"  TIP: Use --add-missing to add missing entries to pool")

        # Show final statistics
        pos = sum(1 for x in pool_data if x.get('human_label') == 'positive')
        neg = sum(1 for x in pool_data if x.get('human_label') == 'negative')
        unlabeled = sum(1 for x in pool_data if not x.get('human_label'))

        print(f"\nPool Statistics:")
        print(f"  Total: {len(pool_data)}")
        print(f"  Positive: {pos}")
        print(f"  Negative: {neg}")
        print(f"  Unlabeled: {unlabeled}")
        if pos + neg > 0:
            print(f"  Balance: {pos/(pos+neg)*100:.1f}% / {neg/(pos+neg)*100:.1f}%")

        if not args.dry_run:
            with open(pool_path, 'w', encoding='utf-8') as f:
                json.dump(pool_data, f, indent=2, ensure_ascii=False)
            print(f"\nSaved to {pool_path}")
        else:
            print("\n[DRY RUN] No changes saved.")


if __name__ == "__main__":
    main()
