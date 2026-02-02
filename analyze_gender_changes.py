#!/usr/bin/env python3
"""
Gender Change Analysis Script

Analyzes sentence changes from wikipedia_analysis.db and detects gender-relevant
changes. Results are written to the gender_changes table in the same database.

This is the second pass of the pipeline:
1. First pass: Extract sentence changes (main.py / dump_processor.py)
2. Second pass: Analyze gender changes (this script)

Usage:
    python analyze_gender_changes.py --db wikipedia_analysis.db [options]

Options:
    --db PATH                  Path to wikipedia_analysis.db (required)
    --min-relevance FLOAT      Minimum relevance score (0-1, default: 0.5)
    --filter-mode MODE         precision/balanced/recall (default: precision)
    --biography-only           Only analyze biographical articles
    --limit N                  Limit number of changes to process (for testing)
    --batch-size N             Batch size for DB operations (default: 1000)
    --clear                    Clear existing gender_changes before analysis
    --enable-bias-report       Generate PCA-based bias report after analysis
    --bias-pairs-limit N       Max pairs for bias report (default: 400)
    --verbose                  Enable verbose logging
"""

import argparse
import csv
import json
import logging
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from gender_processor import GenderChangeAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("gender_analysis.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("GenderAnalysis")


class GenderChangeAnalysisRunner:
    """
    Runs gender change analysis on sentence_changes from the database.
    Replicates the logic from the old GenderAwareTagHandler._enhance_sentence_changes_with_gender
    """

    def __init__(
        self,
        db_path: str,
        min_relevance: float = 0.5,
        filter_mode: str = "precision",
        biography_only: bool = False,
        batch_size: int = 1000
    ):
        self.db_path = db_path
        self.min_relevance = min_relevance
        self.filter_mode = filter_mode.lower()
        self.biography_only = biography_only
        self.batch_size = batch_size

        # Initialize thresholds based on filter mode (matches old handler)
        if self.filter_mode == "recall":
            self.non_biography_min_signal = max(min_relevance, 0.65)
            self.non_bio_descriptor_threshold = 0.75
            self.non_bio_pronoun_threshold = 0.8
            self.non_bio_strong_required = 3
            min_other_signals = 2
        elif self.filter_mode == "balanced":
            self.non_biography_min_signal = max(min_relevance, 0.75)
            self.non_bio_descriptor_threshold = 0.85
            self.non_bio_pronoun_threshold = 0.85
            self.non_bio_strong_required = 3
            min_other_signals = 3
        else:  # precision mode (default)
            self.non_biography_min_signal = max(min_relevance, 0.85)
            self.non_bio_descriptor_threshold = 0.9
            self.non_bio_pronoun_threshold = 0.85
            self.non_bio_strong_required = 4
            min_other_signals = 3

        self.gender_analyzer = GenderChangeAnalyzer(min_other_signals=min_other_signals)

        self.strong_signal_keys = {
            'male_term_delta',
            'female_term_delta',
            'pronoun_change',
            'pronoun_neutralized',
            'bias_pattern_change',
            'occupation_change',
            'descriptor_change',
            'textual_delta'
        }

        self.non_biography_allowed_change_types = {
            'bias_introduced',
            'bias_removed',
            'bias_modified',
            'occupation_change',
            'descriptor_change',
            'pronoun_change'
        }

        # Statistics
        self.stats = {
            'total_changes': 0,
            'modifications_only': 0,
            'with_metadata': 0,
            'biographies': 0,
            'non_biographies': 0,
            'analyzed': 0,
            'passed_filters': 0,
            'saved': 0
        }

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def load_article_metadata(self) -> Dict[str, dict]:
        """Load article metadata into memory for fast lookup."""
        logger.info("Loading article metadata...")
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT page_id, page_title, is_biography, article_gender, first_revision_id
            FROM article_metadata
        """)

        metadata = {}
        for row in cursor.fetchall():
            metadata[row['page_id']] = {
                'page_title': row['page_title'],
                'is_biography': bool(row['is_biography']),
                'article_gender': row['article_gender'],
                'first_revision_id': row['first_revision_id']
            }

        conn.close()
        logger.info(f"Loaded metadata for {len(metadata)} articles")
        return metadata

    def count_sentence_changes(self) -> int:
        """Count total sentence changes to process."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM sentence_changes WHERE change_type = 'modification'")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def iter_sentence_changes(self, limit: Optional[int] = None):
        """Iterate over sentence changes in batches."""
        conn = self._get_connection()
        cursor = conn.cursor()

        query = """
            SELECT id, revision_id, page_id, page_title, timestamp,
                   change_type, old_sentence, new_sentence, similarity, editor, editor_id, tags, dump_url
            FROM sentence_changes
            WHERE change_type = 'modification'
            ORDER BY id
        """
        if limit:
            query += f" LIMIT {limit}"

        cursor.execute(query)

        while True:
            rows = cursor.fetchmany(self.batch_size)
            if not rows:
                break
            for row in rows:
                yield dict(row)

        conn.close()

    def _ensure_vandalism_columns(self):
        """Add is_vandalism columns if they don't exist (migration for existing DBs)."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if columns exist
        cursor.execute("PRAGMA table_info(gender_changes)")
        columns = {row[1] for row in cursor.fetchall()}

        if 'is_vandalism' not in columns:
            logger.info("Adding is_vandalism column to gender_changes table...")
            cursor.execute("ALTER TABLE gender_changes ADD COLUMN is_vandalism BOOLEAN DEFAULT 0")

        if 'vandalism_reason' not in columns:
            logger.info("Adding vandalism_reason column to gender_changes table...")
            cursor.execute("ALTER TABLE gender_changes ADD COLUMN vandalism_reason TEXT")

        conn.commit()
        conn.close()

    def _ensure_editor_columns(self):
        """Add editor columns if they don't exist (migration for existing DBs)."""
        conn = self._get_connection()
        cursor = conn.cursor()

        for table_name in ("sentence_changes", "gender_changes"):
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = {row[1] for row in cursor.fetchall()}

            if 'editor' not in columns:
                logger.info(f"Adding editor column to {table_name} table...")
                cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN editor TEXT")
            if 'editor_id' not in columns:
                logger.info(f"Adding editor_id column to {table_name} table...")
                cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN editor_id TEXT")

        conn.commit()
        conn.close()

    def clear_gender_changes(self):
        """Clear existing gender_changes table."""
        logger.info("Clearing existing gender_changes...")
        self._ensure_vandalism_columns()  # Ensure schema is up-to-date
        self._ensure_editor_columns()
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM gender_changes")
        conn.commit()
        conn.close()
        logger.info("gender_changes table cleared")

    def _looks_like_revert(self, change: dict) -> bool:
        """Check if change looks like a revert."""
        comment = (change.get('comment') or change.get('edit_comment') or '').lower()
        revert_terms = ('revert', 'rv', 'rollback', 'undo', 'undid', 'rvv', 'tw', 'agf')
        if any(term in comment for term in revert_terms):
            return True

        raw_tags = change.get('tags') or []
        if isinstance(raw_tags, str):
            try:
                parsed = json.loads(raw_tags)
                tags = parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                tags = [raw_tags]
        else:
            tags = raw_tags

        for tag in tags:
            tag_lower = str(tag).lower()
            if any(term in tag_lower for term in revert_terms):
                return True
        return False

    def _is_positive_signal(self, val) -> bool:
        """Check if a signal value is positive."""
        if isinstance(val, (int, float)):
            return val > 0
        if isinstance(val, bool):
            return bool(val)
        if isinstance(val, (list, tuple, set)):
            return any(self._is_positive_signal(v) for v in val)
        if isinstance(val, dict):
            return any(self._is_positive_signal(v) for v in val.values())
        return False

    def analyze_change(
        self,
        change: dict,
        is_biography: bool,
        article_gender: Optional[str]
    ) -> Optional[dict]:
        """
        Analyze a single sentence change for gender relevance.
        Returns the analysis result or None if filtered out.
        """
        old_sent = change.get('old_sentence')
        new_sent = change.get('new_sentence')

        if not old_sent or not new_sent:
            return None

        # Normalize sentences
        normalized_old = ' '.join(old_sent.split())
        normalized_new = ' '.join(new_sent.split())
        if not normalized_old or not normalized_new:
            return None
        if normalized_old == normalized_new:
            return None

        # Check for revert
        if self._looks_like_revert(change):
            return None

        self.stats['analyzed'] += 1

        # Perform gender analysis
        analysis = self.gender_analyzer.analyze_sentence_change(
            old_sent, new_sent, article_gender
        )

        signal_details = analysis.get('signal_details', {})

        # Check for strong signals
        strong_signals = [
            key for key in self.strong_signal_keys
            if self._is_positive_signal(signal_details.get(key))
        ]
        if not strong_signals:
            return None

        positive_keys = set(strong_signals)
        signal_strength = analysis['relevance_score']
        change_type = analysis.get('change_type')
        pronoun_shift = signal_details.get('pronoun_shift')
        token_delta_present = signal_details.get('token_delta_present', False)

        # Pronoun change validation
        if change_type == 'pronoun_change':
            if pronoun_shift != 'gender_switch':
                return None
            # For biographies: allow pronoun_change even without known article_gender
            # if the pronoun substitution is validated (actual he→she or she→he swap)
            validated_substitution = signal_details.get('validated_pronoun_substitution', False)
            if not is_biography:
                return None
            # If article_gender unknown, require validated substitution as strong signal
            if not article_gender and not validated_substitution:
                return None

            # HIGH SIMILARITY FILTER: For very similar sentences (>0.95), the pronoun
            # count difference might be due to comparing different sentence sections,
            # not actual pronoun edits. Require stronger evidence.
            similarity = change.get('similarity', 0.0)
            if similarity > 0.95:
                pronouns_old = signal_details.get('pronouns_old', {})
                pronouns_new = signal_details.get('pronouns_new', {})
                male_delta = abs(pronouns_new.get('male', 0) - pronouns_old.get('male', 0))
                female_delta = abs(pronouns_new.get('female', 0) - pronouns_old.get('female', 0))
                total_delta = male_delta + female_delta

                # For nearly identical sentences, require significant pronoun change
                # (at least 2 pronoun difference) or that the change is in the diff
                if total_delta < 2:
                    return None

        # Require actual textual change
        descriptor_validated = signal_details.get('validated_descriptor_change')
        occupation_validated = signal_details.get('validated_occupation_change')
        if (not token_delta_present and not descriptor_validated and not occupation_validated
                and pronoun_shift not in {'gender_switch', 'neutralized'}):
            return None

        # Apply thresholds based on biography status
        if is_biography:
            if signal_strength < self.min_relevance:
                return None
        else:
            # Stricter filtering for non-biographies
            if signal_strength < self.non_biography_min_signal:
                return None

            if change_type not in self.non_biography_allowed_change_types:
                return None

            if change_type == 'pronoun_change':
                if signal_strength < self.non_bio_pronoun_threshold or len(strong_signals) < self.non_bio_strong_required:
                    return None
            elif change_type in {"descriptor_change", "occupation_change", "other_gender_change"}:
                required_keys = {
                    'male_term_delta',
                    'female_term_delta',
                    'bias_pattern_change',
                    'occupation_change'
                }
                if signal_strength < self.non_bio_descriptor_threshold:
                    return None
                if not required_keys.intersection(positive_keys):
                    return None
                if len(strong_signals) < self.non_bio_strong_required:
                    return None
            elif len(strong_signals) < 2:
                return None

        self.stats['passed_filters'] += 1

        # Build result
        old_score = analysis['old_gender_score']
        new_score = analysis['new_gender_score']

        return {
            'revision_id': change['revision_id'],
            'page_id': change['page_id'],
            'page_title': change['page_title'],
            'article_gender': article_gender,
            'is_biography': is_biography,
            'timestamp': change['timestamp'],
            'change_type': change_type,
            'old_sentence': old_sent,
            'new_sentence': new_sent,
            'similarity': change.get('similarity', 0.0),
            'relevance_score': signal_strength,
            'old_gender': old_score.get('gender'),
            'new_gender': new_score.get('gender'),
            'old_confidence': old_score.get('confidence'),
            'new_confidence': new_score.get('confidence'),
            'old_male_ratio': old_score.get('male_ratio'),
            'old_female_ratio': old_score.get('female_ratio'),
            'new_male_ratio': new_score.get('male_ratio'),
            'new_female_ratio': new_score.get('female_ratio'),
            'bias_introduced': json.dumps(analysis['bias_introduced'], ensure_ascii=False),
            'bias_removed': json.dumps(analysis['bias_removed'], ensure_ascii=False),
            'signal_details': json.dumps(signal_details, ensure_ascii=False),
            'editor': change.get('editor', ''),
            'editor_id': change.get('editor_id', ''),
            'edit_comment': change.get('comment', ''),
            'tags': change.get('tags', ''),
            'dump_url': change.get('dump_url', '')
        }

    def save_gender_changes(self, changes: List[dict]):
        """Save a batch of gender changes to the database."""
        if not changes:
            return

        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("BEGIN TRANSACTION")

            for change in changes:
                cursor.execute("""
                    INSERT INTO gender_changes (
                        revision_id, page_id, page_title, article_gender, is_biography,
                        timestamp, change_type, old_sentence, new_sentence, similarity,
                        relevance_score, old_gender, new_gender, old_confidence, new_confidence,
                        old_male_ratio, old_female_ratio, new_male_ratio, new_female_ratio,
                        bias_introduced, bias_removed, signal_details, editor, editor_id,
                        edit_comment, tags, dump_url,
                        is_vandalism, vandalism_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    change['revision_id'],
                    change['page_id'],
                    change['page_title'],
                    change['article_gender'],
                    1 if change['is_biography'] else 0,
                    change['timestamp'],
                    change['change_type'],
                    change['old_sentence'],
                    change['new_sentence'],
                    change['similarity'],
                    change['relevance_score'],
                    change['old_gender'],
                    change['new_gender'],
                    change['old_confidence'],
                    change['new_confidence'],
                    change['old_male_ratio'],
                    change['old_female_ratio'],
                    change['new_male_ratio'],
                    change['new_female_ratio'],
                    change['bias_introduced'],
                    change['bias_removed'],
                    change['signal_details'],
                    change.get('editor'),
                    change.get('editor_id'),
                    change['edit_comment'],
                    change['tags'],
                    change['dump_url'],
                    change.get('is_vandalism', 0),
                    change.get('vandalism_reason')
                ))

            cursor.execute("COMMIT")
            self.stats['saved'] += len(changes)
        except Exception as e:
            cursor.execute("ROLLBACK")
            logger.error(f"Error saving gender changes: {e}")
            raise
        finally:
            conn.close()

    def run(self, limit: Optional[int] = None, clear: bool = False):
        """Run the full analysis."""
        logger.info("Starting gender change analysis")
        logger.info(f"Settings: min_relevance={self.min_relevance}, filter_mode={self.filter_mode}, "
                    f"biography_only={self.biography_only}")

        # Load article metadata
        metadata = self.load_article_metadata()
        self._ensure_editor_columns()

        if clear:
            self.clear_gender_changes()

        # Count changes
        total_count = self.count_sentence_changes()
        if limit:
            total_count = min(total_count, limit)
        logger.info(f"Processing {total_count} sentence modifications")

        # Track seen hashes to avoid duplicates
        seen_text_hashes = set()
        pending_changes = []

        # Process changes
        with tqdm(total=total_count, desc="Analyzing changes") as pbar:
            for change in self.iter_sentence_changes(limit):
                self.stats['total_changes'] += 1
                self.stats['modifications_only'] += 1

                page_id = change['page_id']
                meta = metadata.get(page_id, {})

                if meta:
                    self.stats['with_metadata'] += 1
                    is_biography = meta.get('is_biography', False)
                    article_gender = meta.get('article_gender')
                else:
                    # No metadata - assume non-biography
                    is_biography = False
                    article_gender = None

                if is_biography:
                    self.stats['biographies'] += 1
                else:
                    self.stats['non_biographies'] += 1

                # Skip non-biographies if biography_only
                if self.biography_only and not is_biography:
                    pbar.update(1)
                    continue

                # Check for duplicate text pairs
                old_sent = change.get('old_sentence', '')
                new_sent = change.get('new_sentence', '')
                pair_hash = (old_sent.strip(), new_sent.strip())
                if pair_hash in seen_text_hashes:
                    pbar.update(1)
                    continue
                seen_text_hashes.add(pair_hash)

                # Analyze the change
                result = self.analyze_change(change, is_biography, article_gender)

                if result:
                    pending_changes.append(result)

                    # Save in batches
                    if len(pending_changes) >= self.batch_size:
                        self.save_gender_changes(pending_changes)
                        pending_changes = []

                pbar.update(1)

        # Save remaining changes
        if pending_changes:
            self.save_gender_changes(pending_changes)

        logger.info("Analysis complete!")
        logger.info(f"Statistics: {json.dumps(self.stats, indent=2)}")

        # Post-processing: detect batch vandalism
        vandalism_stats = self.detect_batch_vandalism()
        logger.info(f"Vandalism detection: {vandalism_stats}")

        return self.stats

    def detect_batch_vandalism(self, threshold: int = 2) -> dict:
        """
        Detect batch vandalism by finding revisions with many pronoun_changes.

        A revision with >threshold pronoun_changes is likely vandalism (someone
        changing all he->she or vice versa in one edit).

        Very low threshold (2) catches vandalism aggressively:
        - Legitimate edits rarely change pronouns in >2 sentences at once
        - Mass he→she or she→he changes are almost always vandalism
        - Even 3 pronoun changes in one revision is suspicious

        Returns statistics about vandalism detection.
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        stats = {'revisions_flagged': 0, 'entries_flagged': 0, 'revert_pairs_flagged': 0}

        # Find revisions with too many pronoun_changes
        cursor.execute("""
            SELECT revision_id, COUNT(*) as change_count
            FROM gender_changes
            WHERE change_type = 'pronoun_change'
            GROUP BY revision_id
            HAVING COUNT(*) > ?
        """, (threshold,))

        batch_vandalism_revisions = cursor.fetchall()

        for revision_id, count in batch_vandalism_revisions:
            # Mark all entries from this revision as vandalism
            cursor.execute("""
                UPDATE gender_changes
                SET is_vandalism = 1,
                    vandalism_reason = ?
                WHERE revision_id = ?
            """, (f'batch_pronoun_change ({count} changes in one revision)', revision_id))

            stats['revisions_flagged'] += 1
            stats['entries_flagged'] += count

        # Detect unidirectional pronoun changes (all changes in same direction)
        # If all pronoun_changes in a revision go male→female or female→male, it's vandalism
        cursor.execute("""
            SELECT revision_id, page_id,
                   SUM(CASE WHEN old_gender = 'male' AND new_gender = 'female' THEN 1 ELSE 0 END) as male_to_female,
                   SUM(CASE WHEN old_gender = 'female' AND new_gender = 'male' THEN 1 ELSE 0 END) as female_to_male,
                   COUNT(*) as total_changes
            FROM gender_changes
            WHERE change_type = 'pronoun_change'
              AND is_vandalism = 0
            GROUP BY revision_id, page_id
            HAVING total_changes >= 2
        """)

        unidirectional_revisions = cursor.fetchall()
        for revision_id, page_id, m2f, f2m, total in unidirectional_revisions:
            # If ALL changes are in one direction (or nearly all with >=2)
            if (m2f >= 2 and f2m == 0) or (f2m >= 2 and m2f == 0):
                direction = "male→female" if m2f > f2m else "female→male"
                cursor.execute("""
                    UPDATE gender_changes
                    SET is_vandalism = 1,
                        vandalism_reason = ?
                    WHERE revision_id = ?
                      AND change_type = 'pronoun_change'
                      AND is_vandalism = 0
                """, (f'unidirectional_pronoun_change ({total} changes all {direction})', revision_id))
                stats['entries_flagged'] += cursor.rowcount

        # Detect revert pairs - same sentence appearing in both directions
        # E.g., "Eleanor... she" → "Earnest... he" AND "Earnest... he" → "Eleanor... she"
        cursor.execute("""
            SELECT gc1.id as id1, gc2.id as id2, gc1.page_id, gc1.old_sentence, gc1.new_sentence
            FROM gender_changes gc1
            JOIN gender_changes gc2 ON gc1.page_id = gc2.page_id
            WHERE gc1.id < gc2.id
              AND TRIM(gc1.old_sentence) = TRIM(gc2.new_sentence)
              AND TRIM(gc1.new_sentence) = TRIM(gc2.old_sentence)
              AND gc1.is_vandalism = 0
              AND gc2.is_vandalism = 0
        """)

        revert_pairs = cursor.fetchall()
        for id1, id2, page_id, old_sent, new_sent in revert_pairs:
            cursor.execute("""
                UPDATE gender_changes
                SET is_vandalism = 1,
                    vandalism_reason = 'revert_pair_detected'
                WHERE id IN (?, ?)
            """, (id1, id2))
            stats['revert_pairs_flagged'] += 2

        # Also detect vandalism patterns in edit comments
        vandalism_patterns = [
            '%test%', '%haha%', '%lol%', '%vandal%', '%revert%',
            '%undo%', '%rv %', '%reverted%', '%rollback%'
        ]

        for pattern in vandalism_patterns:
            cursor.execute("""
                UPDATE gender_changes
                SET is_vandalism = 1,
                    vandalism_reason = COALESCE(vandalism_reason || '; ', '') || 'suspicious_comment'
                WHERE is_vandalism = 0
                  AND LOWER(edit_comment) LIKE ?
            """, (pattern,))
            stats['entries_flagged'] += cursor.rowcount

        # Detect duplicate same-direction changes across articles (spam pattern)
        # If the same exact sentence pair appears in >2 different articles, it's suspicious
        cursor.execute("""
            SELECT old_sentence, new_sentence, COUNT(DISTINCT page_id) as article_count
            FROM gender_changes
            WHERE is_vandalism = 0
            GROUP BY TRIM(old_sentence), TRIM(new_sentence)
            HAVING COUNT(DISTINCT page_id) > 2
        """)

        duplicate_patterns = cursor.fetchall()
        for old_sent, new_sent, count in duplicate_patterns:
            cursor.execute("""
                UPDATE gender_changes
                SET is_vandalism = 1,
                    vandalism_reason = ?
                WHERE is_vandalism = 0
                  AND TRIM(old_sentence) = TRIM(?)
                  AND TRIM(new_sentence) = TRIM(?)
            """, (f'duplicate_pattern_across_{count}_articles', old_sent, new_sent))
            stats['entries_flagged'] += cursor.rowcount

        conn.commit()
        conn.close()

        return stats

    def export_csv(self, output_dir: str = "./results", include_vandalism: bool = True):
        """
        Export gender changes to CSV files.

        Creates two files:
        - gender_changes_XX.csv: All changes (with is_vandalism column)
        - gender_changes_XX_clean.csv: Only non-vandalism changes
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        conn = self._get_connection()
        cursor = conn.cursor()

        # Find next version number
        import glob
        existing = glob.glob(os.path.join(output_dir, "gender_changes[0-9]*.csv"))
        if existing:
            versions = []
            for f in existing:
                basename = os.path.basename(f)
                # Extract number from gender_changesXX.csv
                import re
                match = re.search(r'gender_changes(\d+)', basename)
                if match:
                    versions.append(int(match.group(1)))
            next_version = max(versions) + 1 if versions else 1
        else:
            next_version = 1

        # Get all columns
        cursor.execute("PRAGMA table_info(gender_changes)")
        columns = [row[1] for row in cursor.fetchall()]

        # Export all changes
        all_path = os.path.join(output_dir, f"gender_changes{next_version}.csv")
        cursor.execute(f"SELECT * FROM gender_changes ORDER BY timestamp")
        rows = cursor.fetchall()

        with open(all_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)

        logger.info(f"Exported {len(rows)} changes to {all_path}")

        # Export clean changes (no vandalism)
        clean_path = os.path.join(output_dir, f"gender_changes{next_version}_clean.csv")
        cursor.execute(f"SELECT * FROM gender_changes WHERE is_vandalism = 0 ORDER BY timestamp")
        clean_rows = cursor.fetchall()

        with open(clean_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(clean_rows)

        logger.info(f"Exported {len(clean_rows)} clean changes to {clean_path}")

        conn.close()

        return {
            'all_path': all_path,
            'all_count': len(rows),
            'clean_path': clean_path,
            'clean_count': len(clean_rows),
            'vandalism_count': len(rows) - len(clean_rows)
        }


def generate_bias_report(db_path: str, output_dir: str = "./results",
                         pairs_limit: int = 400, top_k: int = 2,
                         model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                         device: str = "auto", batch_size: int = 32):
    """Generate PCA-based bias report from gender_changes."""
    try:
        from embedding_analysis import (
            compute_bias_direction,
            export_bias_projections,
            get_sentence_encoder,
        )
    except ImportError:
        logger.error("embedding_analysis module not available for bias report")
        return None

    logger.info("Generating bias report...")

    # Load gender changes
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT old_sentence, new_sentence, relevance_score
        FROM gender_changes
        WHERE old_sentence IS NOT NULL AND new_sentence IS NOT NULL
        ORDER BY relevance_score DESC
        LIMIT ?
    """, (pairs_limit,))

    pairs = [(row['old_sentence'], row['new_sentence']) for row in cursor.fetchall()]
    conn.close()

    if len(pairs) < 10:
        logger.warning(f"Only {len(pairs)} pairs available, skipping bias report")
        return None

    logger.info(f"Using {len(pairs)} sentence pairs for bias analysis")

    # Get encoder
    encoder = get_sentence_encoder(model_name, device)

    # Compute bias direction
    bias_direction, explained_var = compute_bias_direction(
        pairs, encoder, top_k=top_k, batch_size=batch_size
    )

    if bias_direction is None:
        logger.error("Failed to compute bias direction")
        return None

    # Export projections
    import os
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"bias_projections_{timestamp}.csv")

    export_bias_projections(
        pairs, encoder, bias_direction,
        output_path, batch_size=batch_size
    )

    logger.info(f"Bias report saved to {output_path}")
    return {
        'output_path': output_path,
        'pairs_count': len(pairs),
        'explained_variance': explained_var
    }


def main():
    parser = argparse.ArgumentParser(
        description='Analyze gender changes from sentence_changes database',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('--db', type=str, required=True,
                        help='Path to wikipedia_analysis.db')
    parser.add_argument('--min-relevance', type=float, default=0.5,
                        help='Minimum relevance score (0-1, default: 0.5)')
    parser.add_argument('--filter-mode', type=str, default='precision',
                        choices=['precision', 'balanced', 'recall'],
                        help='Filter strictness mode (default: precision)')
    parser.add_argument('--biography-only', action='store_true',
                        help='Only analyze biographical articles')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of changes to process (for testing)')
    parser.add_argument('--batch-size', type=int, default=1000,
                        help='Batch size for DB operations (default: 1000)')
    parser.add_argument('--clear', action='store_true',
                        help='Clear existing gender_changes before analysis')
    parser.add_argument('--enable-bias-report', action='store_true',
                        help='Generate PCA-based bias report after analysis')
    parser.add_argument('--bias-pairs-limit', type=int, default=400,
                        help='Max pairs for bias report (default: 400)')
    parser.add_argument('--bias-model-name', type=str,
                        default='sentence-transformers/all-MiniLM-L6-v2',
                        help='SentenceTransformer model for bias analysis')
    parser.add_argument('--results-dir', type=str, default='./results',
                        help='Directory for results (default: ./results)')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)

    # Validate database exists
    import os
    if not os.path.exists(args.db):
        logger.error(f"Database not found: {args.db}")
        sys.exit(1)

    # Run analysis
    runner = GenderChangeAnalysisRunner(
        db_path=args.db,
        min_relevance=args.min_relevance,
        filter_mode=args.filter_mode,
        biography_only=args.biography_only,
        batch_size=args.batch_size
    )

    stats = runner.run(limit=args.limit, clear=args.clear)

    # Export to CSV
    if stats['saved'] > 0:
        csv_result = runner.export_csv(output_dir=args.results_dir)
        logger.info(f"CSV export: {csv_result}")

    # Generate bias report if requested
    if args.enable_bias_report and stats['saved'] > 0:
        bias_report = generate_bias_report(
            db_path=args.db,
            output_dir=args.results_dir,
            pairs_limit=args.bias_pairs_limit,
            model_name=args.bias_model_name
        )
        if bias_report:
            logger.info(f"Bias report: {bias_report}")

    # Summary
    print("\n" + "=" * 60)
    print("GENDER CHANGE ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Total changes processed: {stats['total_changes']}")
    print(f"Changes analyzed: {stats['analyzed']}")
    print(f"Changes passed filters: {stats['passed_filters']}")
    print(f"Changes saved to DB: {stats['saved']}")
    if stats['saved'] > 0:
        print(f"Vandalism flagged: {csv_result['vandalism_count']}")
        print(f"Clean changes: {csv_result['clean_count']}")
        print(f"CSV files: {csv_result['all_path']}, {csv_result['clean_path']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
