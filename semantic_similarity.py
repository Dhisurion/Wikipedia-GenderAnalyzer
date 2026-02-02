"""
Semantische Ähnlichkeitsmetriken für Text-Vergleiche.

Implementiert moderne Metriken wie BERTScore und MoverScore für
präzise semantische Ähnlichkeitsmessung zwischen Texten.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger("SemanticSimilarity")


class SemanticSimilarityCalculator:
    """
    Berechnet semantische Ähnlichkeit zwischen Texten mit verschiedenen Metriken.
    """

    def __init__(self,
                 use_bertscore: bool = True,
                 use_moverscore: bool = False,
                 bertscore_model: str = "microsoft/deberta-base-mnli",
                 device: Optional[str] = None):
        """
        Initialisiert den Similarity Calculator.

        Args:
            use_bertscore: Aktiviert BERTScore (empfohlen)
            use_moverscore: Aktiviert MoverScore (langsamer, aber genauer)
            bertscore_model: Modell für BERTScore (default: DeBERTa)
            device: Device für Berechnung ('cuda', 'cpu', None=auto)
        """
        self.use_bertscore = use_bertscore
        self.use_moverscore = use_moverscore
        self.bertscore_model = bertscore_model
        self.device = device

        # Lazy loading - Module nur bei Bedarf laden
        self._bertscore_scorer = None
        self._moverscore_scorer = None

        if use_bertscore:
            self._init_bertscore()
        if use_moverscore:
            self._init_moverscore()

    def _init_bertscore(self):
        """Initialisiert BERTScore (lazy loading)."""
        try:
            from bert_score import BERTScorer
            self._bertscore_scorer = BERTScorer(
                model_type=self.bertscore_model,
                device=self.device,
                lang='en',
                rescale_with_baseline=True,
                idf=False  # Kann auf True gesetzt werden für IDF-Gewichtung
            )
            logger.info("BERTScore initialisiert mit Modell: %s", self.bertscore_model)
        except ImportError:
            logger.warning(
                "bert-score nicht installiert. BERTScore deaktiviert. "
                "Installieren mit: pip install bert-score"
            )
            self.use_bertscore = False
            self._bertscore_scorer = None

    def _init_moverscore(self):
        """Initialisiert MoverScore (lazy loading)."""
        try:
            from moverscore_v2 import get_idf_dict, word_mover_score
            self._moverscore_idf = get_idf_dict
            self._moverscore_score = word_mover_score
            logger.info("MoverScore initialisiert")
        except ImportError:
            logger.warning(
                "moverscore nicht installiert. MoverScore deaktiviert. "
                "Installieren mit: pip install moverscore"
            )
            self.use_moverscore = False
            self._moverscore_scorer = None

    def compute_bertscore(self,
                          candidates: Union[str, List[str]],
                          references: Union[str, List[str]]) -> Dict[str, float]:
        """
        Berechnet BERTScore zwischen Kandidaten und Referenzen.

        BERTScore misst Token-Level semantische Ähnlichkeit durch:
        - Precision: Wie viele Tokens im Kandidat haben matches in der Referenz
        - Recall: Wie viele Tokens in der Referenz haben matches im Kandidat
        - F1: Harmonisches Mittel von Precision und Recall

        Args:
            candidates: Zu bewertende Texte (kann String oder Liste sein)
            references: Referenztexte (kann String oder Liste sein)

        Returns:
            Dictionary mit 'precision', 'recall', 'f1' Scores (0.0-1.0)
        """
        if not self.use_bertscore or self._bertscore_scorer is None:
            logger.warning("BERTScore nicht verfügbar - verwende Fallback (fuzzy matching)")
            return self._fuzzy_fallback(candidates, references)

        # Normalisiere zu Listen
        if isinstance(candidates, str):
            candidates = [candidates]
        if isinstance(references, str):
            references = [references]

        if len(candidates) != len(references):
            raise ValueError(
                f"Anzahl Kandidaten ({len(candidates)}) muss Anzahl Referenzen ({len(references)}) entsprechen"
            )

        # BERTScore berechnen
        P, R, F1 = self._bertscore_scorer.score(
            cands=candidates,
            refs=references
        )

        # Mittelwerte berechnen
        return {
            'precision': float(P.mean().item()),
            'recall': float(R.mean().item()),
            'f1': float(F1.mean().item())
        }

    def compute_moverscore(self,
                           candidates: Union[str, List[str]],
                           references: Union[str, List[str]]) -> float:
        """
        Berechnet MoverScore zwischen Kandidaten und Referenzen.

        MoverScore verwendet Earth Mover's Distance auf Wort-Embeddings
        für semantische Ähnlichkeitsmessung.

        Args:
            candidates: Zu bewertende Texte
            references: Referenztexte

        Returns:
            MoverScore (0.0-1.0, höher = ähnlicher)
        """
        if not self.use_moverscore or self._moverscore_score is None:
            logger.warning("MoverScore nicht verfügbar - verwende BERTScore stattdessen")
            return self.compute_bertscore(candidates, references)['f1']

        # Normalisiere zu Listen
        if isinstance(candidates, str):
            candidates = [candidates]
        if isinstance(references, str):
            references = [references]

        # IDF dict berechnen (optional, verbessert aber Qualität)
        idf_dict_hyp = self._moverscore_idf(candidates)
        idf_dict_ref = self._moverscore_idf(references)

        # MoverScore berechnen
        scores = self._moverscore_score(
            references, candidates,
            idf_dict_ref, idf_dict_hyp,
            stop_words=[], n_gram=1, remove_subwords=True
        )

        return float(sum(scores) / len(scores)) if scores else 0.0

    def _fuzzy_fallback(self,
                        candidates: Union[str, List[str]],
                        references: Union[str, List[str]]) -> Dict[str, float]:
        """
        Fallback zu Fuzzy String Matching wenn BERTScore nicht verfügbar.
        """
        try:
            from thefuzz import fuzz

            if isinstance(candidates, str):
                candidates = [candidates]
            if isinstance(references, str):
                references = [references]

            scores = []
            for cand, ref in zip(candidates, references):
                score = fuzz.token_sort_ratio(cand, ref) / 100.0
                scores.append(score)

            avg_score = sum(scores) / len(scores) if scores else 0.0
            return {
                'precision': avg_score,
                'recall': avg_score,
                'f1': avg_score
            }
        except ImportError:
            logger.error("Weder BERTScore noch thefuzz verfügbar!")
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    def compare_texts(self,
                      old_text: str,
                      new_text: str,
                      use_moverscore: Optional[bool] = None) -> Dict[str, float]:
        """
        Vergleicht zwei Texte und liefert semantische Ähnlichkeitsmetrik.

        Args:
            old_text: Originaltext
            new_text: Geänderter Text
            use_moverscore: Überschreibt Standard-MoverScore-Einstellung

        Returns:
            Dictionary mit Ähnlichkeitsmetriken:
            - bertscore_f1: BERTScore F1 (primäre Metrik)
            - bertscore_precision: BERTScore Precision
            - bertscore_recall: BERTScore Recall
            - moverscore: MoverScore (falls aktiviert)
            - semantic_similarity: Primäre Ähnlichkeitsmetrik (0.0-1.0)
        """
        result = {}

        # BERTScore berechnen
        if self.use_bertscore:
            bertscore_results = self.compute_bertscore(new_text, old_text)
            result.update({
                'bertscore_f1': bertscore_results['f1'],
                'bertscore_precision': bertscore_results['precision'],
                'bertscore_recall': bertscore_results['recall']
            })
            result['semantic_similarity'] = bertscore_results['f1']

        # MoverScore berechnen (optional)
        if use_moverscore or (use_moverscore is None and self.use_moverscore):
            moverscore = self.compute_moverscore(new_text, old_text)
            result['moverscore'] = moverscore
            # Falls BERTScore nicht verfügbar, MoverScore als primäre Metrik
            if not self.use_bertscore:
                result['semantic_similarity'] = moverscore

        # Fallback falls nichts verfügbar
        if 'semantic_similarity' not in result:
            fallback = self._fuzzy_fallback(new_text, old_text)
            result['semantic_similarity'] = fallback['f1']
            result['fuzzy_fallback'] = True

        return result

    def is_significant_change(self,
                              old_text: str,
                              new_text: str,
                              threshold: float = 0.85) -> Tuple[bool, Dict[str, float]]:
        """
        Prüft, ob eine Textänderung semantisch signifikant ist.

        Args:
            old_text: Originaltext
            new_text: Geänderter Text
            threshold: Ähnlichkeits-Schwellwert (default: 0.85)
                      Änderungen mit similarity < threshold sind signifikant

        Returns:
            Tuple: (is_significant, metrics_dict)
            - is_significant: True wenn Änderung bedeutend ist (similarity < threshold)
            - metrics_dict: Detaillierte Ähnlichkeitsmetriken
        """
        metrics = self.compare_texts(old_text, new_text)
        semantic_similarity = metrics.get('semantic_similarity', 1.0)

        is_significant = semantic_similarity < threshold

        logger.debug(
            "Semantic similarity: %.3f (threshold: %.3f) -> %s",
            semantic_similarity,
            threshold,
            "SIGNIFICANT" if is_significant else "trivial"
        )

        return is_significant, metrics


# Hilfsfunktion für einfache Verwendung
def compute_semantic_similarity(old_text: str,
                                 new_text: str,
                                 model: str = "microsoft/deberta-base-mnli",
                                 device: Optional[str] = None) -> float:
    """
    Convenience-Funktion: Berechnet semantische Ähnlichkeit zwischen zwei Texten.

    Args:
        old_text: Originaltext
        new_text: Geänderter Text
        model: BERTScore Modell (default: DeBERTa)
        device: Device für Berechnung

    Returns:
        Semantische Ähnlichkeit (0.0-1.0, höher = ähnlicher)
    """
    calculator = SemanticSimilarityCalculator(
        use_bertscore=True,
        use_moverscore=False,
        bertscore_model=model,
        device=device
    )
    metrics = calculator.compare_texts(old_text, new_text)
    return metrics.get('semantic_similarity', 0.0)
