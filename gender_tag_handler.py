"""
Erweiterter Wikipedia Tag Handler mit Artikel-Metadaten-Extraktion
Erweitert den bestehenden WikipediaTagHandler um Biografie-Detektion und Gender-Info

Die eigentliche Gender-Analyse der Satzänderungen erfolgt nachgelagert
via analyze_gender_changes.py
"""

import xml.sax
import logging
from tag_handler import WikipediaTagHandler
from gender_processor import BiographyDetector

logger = logging.getLogger("GenderTagHandler")


class GenderAwareTagHandler(WikipediaTagHandler):
    """
    Erweiterte Version des WikipediaTagHandler mit Biografie/Gender-Metadaten-Extraktion

    Funktionalität:
    - Erkennung biografischer Artikel
    - Extraktion von Gender-Information aus Infobox
    - Sammlung von Artikel-Metadaten für spätere Analyse

    Die Gender-Analyse der Satzänderungen erfolgt NICHT hier,
    sondern nachgelagert via analyze_gender_changes.py
    """

    def __init__(self, tag_categories, max_pages=None, max_revisions_per_page=None,
                 extract_sentences=True, global_counter=None,
                 biography_only=False):
        """
        Args:
            tag_categories: Dictionary mit Tag-Kategorien
            max_pages: Maximale Anzahl zu verarbeitender Seiten
            max_revisions_per_page: Maximale Revisionen pro Seite
            extract_sentences: Satzänderungen extrahieren
            global_counter: Globaler Zähler für parallele Verarbeitung
            biography_only: Nur Biografien verarbeiten (default: False = alle Artikel)
        """
        super().__init__(tag_categories, max_pages, max_revisions_per_page,
                         extract_sentences, global_counter)

        # Biografie-Detektor
        self.biography_detector = BiographyDetector()
        self.biography_only = biography_only

        # Statistiken
        self.biography_count = 0
        self.gender_detected_count = 0

        # Aktueller Artikel-Kontext
        self.current_article_gender = None
        self.current_article_is_biography = False
        self.current_first_revision_id = None

        # Gesammelte Artikel-Metadaten
        self.article_metadata = []

    def endElement(self, name):
        """
        Überschreibt endElement um Biografie-Detektion hinzuzufügen
        """
        # Bei Revision: Biografie-Detektion auf erster Revision
        if name == "revision" and self.in_revision:
            if self.current_revision.get("text"):
                text = self.current_revision["text"]
                title = self.current_page.get("title", "")

                # Auf erster Revision: Biografie und Gender erkennen
                if self.current_page_revision_count == 1:
                    self.current_first_revision_id = self.current_revision.get("id")
                    self.current_article_is_biography = self.biography_detector.is_biography(
                        title, text
                    )

                    if self.current_article_is_biography:
                        self.biography_count += 1

                        # Gender aus Infobox extrahieren
                        self.current_article_gender = self.biography_detector.extract_gender_from_infobox(text)
                        if self.current_article_gender:
                            self.gender_detected_count += 1
                            logger.debug(f"Detected gender '{self.current_article_gender}' for article '{title}'")

                # Skip non-biographies wenn biography_only aktiv
                if self.biography_only and not self.current_article_is_biography:
                    self.in_revision = False
                    self.buffer = ""
                    return

        # Am Ende einer Page: Metadaten speichern
        if name == "page" and self.in_page:
            page_id = self.current_page.get("id")
            page_title = self.current_page.get("title")

            if page_id and page_title:
                self.article_metadata.append({
                    'page_id': page_id,
                    'page_title': page_title,
                    'is_biography': self.current_article_is_biography,
                    'article_gender': self.current_article_gender,
                    'first_revision_id': self.current_first_revision_id
                })

            # Reset für nächsten Artikel
            self.current_article_gender = None
            self.current_article_is_biography = False
            self.current_first_revision_id = None

        # Parent-Methode aufrufen
        super().endElement(name)

    def get_statistics(self):
        """
        Erweiterte Statistiken mit Biografie-Informationen
        """
        return {
            'total_pages': self.page_count,
            'total_revisions': self.revision_count,
            'biography_count': self.biography_count,
            'gender_detected_count': self.gender_detected_count,
            'article_metadata_count': len(self.article_metadata)
        }


def process_dump_for_metadata(dump_path, max_pages=None, max_revisions=None,
                               biography_only=False):
    """
    Verarbeitet einen Wikipedia Dump und extrahiert Artikel-Metadaten

    Args:
        dump_path: Pfad zur .bz2 Dump-Datei
        max_pages: Maximale Anzahl Seiten (None = alle)
        max_revisions: Max Revisionen pro Seite (None = alle)
        biography_only: Nur Biografien verarbeiten

    Returns:
        tuple: (handler, statistics)
    """
    import bz2

    # Minimale Tag-Kategorien
    tag_categories = {
        'Content Policy': ['npov', 'pov', 'bias', 'neutral'],
    }

    handler = GenderAwareTagHandler(
        tag_categories=tag_categories,
        max_pages=max_pages,
        max_revisions_per_page=max_revisions,
        extract_sentences=True,
        biography_only=biography_only
    )

    parser = xml.sax.make_parser()
    parser.setContentHandler(handler)

    logger.info(f"Starting metadata extraction from {dump_path}")
    logger.info(f"Settings: biography_only={biography_only}")

    try:
        with bz2.BZ2File(dump_path, 'rb') as f:
            parser.parse(f)
    except xml.sax.SAXException as e:
        if "Maximum number" in str(e):
            logger.info(f"Reached limit: {e}")
        else:
            raise

    stats = handler.get_statistics()
    logger.info(f"Processing complete. Statistics: {stats}")

    return handler, stats
