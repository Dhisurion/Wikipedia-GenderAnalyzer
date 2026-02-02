#!/usr/bin/env python3
"""
Wikidata Gender Migration Script

This script fetches gender information from Wikidata for biographical Wikipedia
articles that are missing the article_gender field in the database.

Wikidata uses property P21 (sex or gender) with values:
- Q6581097 = male
- Q6581072 = female
- Q48270 = non-binary (mapped to 'other')

Usage:
    python wikidata_gender_migration.py --db wikipedia_analysis.db [options]

Options:
    --db PATH           Path to wikipedia_analysis.db (required)
    --dry-run           Show what would be updated without making changes
    --batch-size N      Number of titles per API request (default: 50, max: 50)
    --delay SECONDS     Delay between API requests (default: 0.5)
    --limit N           Limit number of articles to process (for testing)
    --verbose           Enable verbose logging
    --update-changes    Also update gender_changes table (default: True)

Author: Claude Code Assistant
Date: 2026-01-09
"""

import argparse
import logging
import sqlite3
import sys
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote
import json

# Check for required library
try:
    import requests
except ImportError:
    print("ERROR: requests library required. Install with: pip install requests")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("wikidata_migration.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("WikidataMigration")

# Wikidata gender values
WIKIDATA_GENDER_MAP = {
    'Q6581097': 'male',      # male
    'Q6581072': 'female',    # female
    'Q48270': 'other',       # non-binary
    'Q1097630': 'other',     # intersex
    'Q2449503': 'other',     # transgender male
    'Q1052281': 'other',     # transgender female
    'Q505371': 'other',      # agender
}

# Wikipedia language edition (English)
WIKI_SITE = 'enwiki'

# API endpoints
WIKIDATA_API = 'https://www.wikidata.org/w/api.php'


class WikidataGenderMigration:
    """
    Fetches gender information from Wikidata and updates the local database.
    """

    def __init__(
        self,
        db_path: str,
        batch_size: int = 50,
        delay: float = 0.5,
        dry_run: bool = False,
        update_changes: bool = True
    ):
        """
        Initialize the migration tool.

        Args:
            db_path: Path to wikipedia_analysis.db
            batch_size: Number of titles per API request (max 50)
            delay: Delay between API requests in seconds
            dry_run: If True, don't make database changes
            update_changes: If True, also update gender_changes table
        """
        self.db_path = db_path
        self.batch_size = min(batch_size, 50)  # Wikidata API limit
        self.delay = delay
        self.dry_run = dry_run
        self.update_changes = update_changes

        # Statistics
        self.stats = {
            'total_to_process': 0,
            'api_requests': 0,
            'found_in_wikidata': 0,
            'gender_male': 0,
            'gender_female': 0,
            'gender_other': 0,
            'not_found': 0,
            'no_gender_property': 0,
            'errors': 0,
            'updated_metadata': 0,
            'updated_changes': 0,
        }

        # Session for connection pooling
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'WikipediaGenderAnalyzer/1.0 (Academic Research; Contact: master-thesis@example.com)'
        })

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_biographies_without_gender(self, limit: Optional[int] = None) -> List[Dict]:
        """
        Get all biographical articles that are missing article_gender.

        Filters out:
        - Talk pages (Talk:...)
        - User pages (User:...)
        - Wikipedia namespace pages (Wikipedia:...)
        - Other non-article namespaces

        Returns:
            List of dicts with page_id and page_title
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Exclude non-article namespaces
        query = """
            SELECT page_id, page_title
            FROM article_metadata
            WHERE is_biography = 1
              AND (article_gender IS NULL OR article_gender = '')
              AND page_title NOT LIKE 'Talk:%'
              AND page_title NOT LIKE 'User:%'
              AND page_title NOT LIKE 'User talk:%'
              AND page_title NOT LIKE 'Wikipedia:%'
              AND page_title NOT LIKE 'Template:%'
              AND page_title NOT LIKE 'Category:%'
              AND page_title NOT LIKE 'File:%'
              AND page_title NOT LIKE 'Draft:%'
        """

        if limit:
            query += f" LIMIT {limit}"

        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()

        articles = [{'page_id': row['page_id'], 'page_title': row['page_title']} for row in rows]
        self.stats['total_to_process'] = len(articles)

        logger.info(f"Found {len(articles)} biographies without article_gender (excluding non-article namespaces)")
        return articles

    def fetch_genders_from_wikidata(self, titles: List[str]) -> Dict[str, Optional[str]]:
        """
        Fetch gender information from Wikidata for a batch of Wikipedia titles.

        Uses the Wikidata API to:
        1. Find Wikidata entities linked to English Wikipedia articles
        2. Get the P21 (sex or gender) property value

        Args:
            titles: List of Wikipedia article titles (max 50)

        Returns:
            Dict mapping title -> gender ('male', 'female', 'other', or None)
        """
        if not titles:
            return {}

        results = {}
        for title in titles:
            results[title] = None  # Default to None

        try:
            # Step 1: Get Wikidata entity IDs for the Wikipedia titles
            # Using wbgetentities with sites parameter
            # Include sitelinks to get the canonical title back
            params = {
                'action': 'wbgetentities',
                'format': 'json',
                'sites': WIKI_SITE,
                'titles': '|'.join(titles),
                'props': 'claims|sitelinks',
                'languages': 'en',
            }

            self.stats['api_requests'] += 1
            response = self.session.get(WIKIDATA_API, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if 'entities' not in data:
                logger.warning(f"No entities in response for batch starting with: {titles[0]}")
                return results

            # Build a mapping from normalized titles to original titles
            # Wikidata may normalize titles (e.g., case changes)
            title_mapping = {t: t for t in titles}  # Default: identity
            if 'normalized' in data:
                for norm in data['normalized']:
                    from_title = norm.get('from', '')
                    to_title = norm.get('to', '')
                    # Map the normalized title back to our original
                    title_mapping[to_title] = from_title

            # Process each entity
            for entity_id, entity_data in data['entities'].items():
                # Skip if entity not found (ID starts with -)
                if entity_id.startswith('-'):
                    continue

                # Get the title from sitelinks
                sitelinks = entity_data.get('sitelinks', {})
                enwiki_link = sitelinks.get('enwiki', {})
                wikidata_title = enwiki_link.get('title')

                if not wikidata_title:
                    continue

                # Map back to original title (handle normalization)
                original_title = title_mapping.get(wikidata_title, wikidata_title)

                # Verify this title was in our request
                if original_title not in results:
                    # Try exact match with wikidata title
                    if wikidata_title in results:
                        original_title = wikidata_title
                    else:
                        continue

                self.stats['found_in_wikidata'] += 1

                # Extract P21 (sex or gender) claim
                claims = entity_data.get('claims', {})
                p21_claims = claims.get('P21', [])

                if not p21_claims:
                    self.stats['no_gender_property'] += 1
                    continue

                # Get the first (preferred) value
                for claim in p21_claims:
                    mainsnak = claim.get('mainsnak', {})
                    datavalue = mainsnak.get('datavalue', {})
                    value = datavalue.get('value', {})
                    gender_qid = value.get('id')

                    if gender_qid in WIKIDATA_GENDER_MAP:
                        gender = WIKIDATA_GENDER_MAP[gender_qid]
                        results[original_title] = gender

                        # Update stats
                        if gender == 'male':
                            self.stats['gender_male'] += 1
                        elif gender == 'female':
                            self.stats['gender_female'] += 1
                        else:
                            self.stats['gender_other'] += 1

                        break  # Use first valid gender claim

        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            self.stats['errors'] += 1
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse API response: {e}")
            self.stats['errors'] += 1
        except Exception as e:
            logger.error(f"Unexpected error fetching from Wikidata: {e}")
            self.stats['errors'] += 1

        return results

    def update_database(self, updates: Dict[str, str]) -> Tuple[int, int]:
        """
        Update the database with the fetched gender information.

        Args:
            updates: Dict mapping page_title -> gender

        Returns:
            Tuple of (metadata_updated, changes_updated)
        """
        if not updates:
            return 0, 0

        if self.dry_run:
            logger.info(f"DRY RUN: Would update {len(updates)} articles")
            for title, gender in list(updates.items())[:5]:
                logger.info(f"  Would set {title} -> {gender}")
            if len(updates) > 5:
                logger.info(f"  ... and {len(updates) - 5} more")
            return len(updates), 0

        conn = self._get_connection()
        cursor = conn.cursor()

        metadata_updated = 0
        changes_updated = 0

        try:
            # Update article_metadata
            for title, gender in updates.items():
                cursor.execute("""
                    UPDATE article_metadata
                    SET article_gender = ?
                    WHERE page_title = ?
                      AND (article_gender IS NULL OR article_gender = '')
                """, (gender, title))
                metadata_updated += cursor.rowcount

            # Also update gender_changes table for consistency
            if self.update_changes:
                for title, gender in updates.items():
                    cursor.execute("""
                        UPDATE gender_changes
                        SET article_gender = ?
                        WHERE page_title = ?
                          AND (article_gender IS NULL OR article_gender = '')
                    """, (gender, title))
                    changes_updated += cursor.rowcount

            conn.commit()
            self.stats['updated_metadata'] += metadata_updated
            self.stats['updated_changes'] += changes_updated

        except sqlite3.Error as e:
            logger.error(f"Database error: {e}")
            conn.rollback()
            self.stats['errors'] += 1
        finally:
            conn.close()

        return metadata_updated, changes_updated

    def run(self, limit: Optional[int] = None) -> Dict:
        """
        Run the full migration process.

        Args:
            limit: Optional limit on number of articles to process

        Returns:
            Statistics dict
        """
        logger.info("=" * 60)
        logger.info("Starting Wikidata Gender Migration")
        logger.info("=" * 60)

        if self.dry_run:
            logger.info("DRY RUN MODE - No database changes will be made")

        # Get articles to process
        articles = self.get_biographies_without_gender(limit=limit)

        if not articles:
            logger.info("No articles to process. All biographies have article_gender.")
            return self.stats

        # Process in batches
        total_batches = (len(articles) + self.batch_size - 1) // self.batch_size
        logger.info(f"Processing {len(articles)} articles in {total_batches} batches")

        for i in range(0, len(articles), self.batch_size):
            batch = articles[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1

            titles = [a['page_title'] for a in batch]
            logger.info(f"Batch {batch_num}/{total_batches}: Processing {len(titles)} titles...")

            # Fetch from Wikidata
            gender_results = self.fetch_genders_from_wikidata(titles)

            # Filter to only successful lookups
            updates = {title: gender for title, gender in gender_results.items() if gender is not None}

            # Count not found
            not_found = len(titles) - len(updates)
            self.stats['not_found'] += not_found

            if updates:
                meta_count, changes_count = self.update_database(updates)
                logger.info(f"  Updated {meta_count} metadata rows, {changes_count} changes rows")

            # Rate limiting
            if i + self.batch_size < len(articles):
                time.sleep(self.delay)

        # Final statistics
        logger.info("=" * 60)
        logger.info("Migration Complete - Statistics:")
        logger.info("=" * 60)
        for key, value in self.stats.items():
            logger.info(f"  {key}: {value}")

        return self.stats

    def verify_results(self) -> Dict:
        """
        Verify the migration results by checking database state.

        Returns:
            Dict with verification statistics
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        stats = {}

        # Count biographies by gender
        cursor.execute("""
            SELECT article_gender, COUNT(*) as count
            FROM article_metadata
            WHERE is_biography = 1
            GROUP BY article_gender
        """)

        stats['by_gender'] = {}
        for row in cursor.fetchall():
            gender = row['article_gender'] or 'NULL'
            stats['by_gender'][gender] = row['count']

        # Count gender_changes by article_gender
        cursor.execute("""
            SELECT article_gender, COUNT(*) as count
            FROM gender_changes
            GROUP BY article_gender
        """)

        stats['changes_by_gender'] = {}
        for row in cursor.fetchall():
            gender = row['article_gender'] or 'NULL'
            stats['changes_by_gender'][gender] = row['count']

        conn.close()

        logger.info("Verification Results:")
        logger.info(f"  article_metadata by gender: {stats['by_gender']}")
        logger.info(f"  gender_changes by gender: {stats['changes_by_gender']}")

        return stats


def main():
    parser = argparse.ArgumentParser(
        description='Fetch gender information from Wikidata for Wikipedia biographies',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--db', type=str, required=True,
                        help='Path to wikipedia_analysis.db')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be updated without making changes')
    parser.add_argument('--batch-size', type=int, default=50,
                        help='Number of titles per API request (default: 50, max: 50)')
    parser.add_argument('--delay', type=float, default=0.5,
                        help='Delay between API requests in seconds (default: 0.5)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of articles to process (for testing)')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')
    parser.add_argument('--no-update-changes', action='store_true',
                        help='Do not update gender_changes table')
    parser.add_argument('--verify-only', action='store_true',
                        help='Only verify current database state, do not migrate')

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Check database exists
    import os
    if not os.path.exists(args.db):
        logger.error(f"Database not found: {args.db}")
        sys.exit(1)

    migration = WikidataGenderMigration(
        db_path=args.db,
        batch_size=args.batch_size,
        delay=args.delay,
        dry_run=args.dry_run,
        update_changes=not args.no_update_changes
    )

    if args.verify_only:
        migration.verify_results()
    else:
        migration.run(limit=args.limit)
        migration.verify_results()


if __name__ == "__main__":
    main()
