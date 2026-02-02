"""
Module: embedding_analysis.py

Robuste Subraum-Analyse für interpretierbare Bias-Komponenten in Sentence-Embeddings.

Verbesserungen:
- Einheitliche und robuste Typprüfung für Text- vs. Vektor-Eingaben (gemischte Listen werden unterstützt).
- Caching des SentenceTransformer-Encoders (Lazy-Loading, nur 1x initialisiert).
- Klare Validierung von top_k mit verständlicher Fehlermeldung bei zu vielen Komponenten.
- Numerisch stabile Orthonormalisierung via QR statt manuellem Gram-Schmidt.
- Ausführliches Logging & optionale Rückgabe von Diagnose-Infos.

Hinweis:
Dieses Modul ist für die Ziele deiner Arbeit entwickelt (Bias-Subraum, Projektion, Neutralisierung).
"""

from __future__ import annotations
from typing import List, Tuple, Union, Sequence, Iterable, Optional, Callable, Any, Dict

import logging
import csv
import numpy as np
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# ------------------------------------------------------------------------------
# Globales Caching des Text-Encoders
# ------------------------------------------------------------------------------
_DEFAULT_ST_MODEL_NAME = "all-MiniLM-L6-v2"
_DEFAULT_ST_BATCH_SIZE = 32
_ENCODER_CACHE: Dict[str, Callable[[List[str]], np.ndarray]] = {}
_ENCODER_DIMENSION: Dict[str, int] = {}
_GENDER_ENCODER_AVAILABLE: Optional[bool] = None
_GENDER_ENCODER_KEY = "gender_embedding_model"


def _is_numeric_vector(x: Any) -> bool:
    """Prüft, ob x wie ein numerischer 1D/2D-Vektor (Liste/ndarray) aussieht."""
    if isinstance(x, np.ndarray):
        return np.issubdtype(x.dtype, np.number) and x.ndim in (1, 2)
    if isinstance(x, (list, tuple)) and len(x) > 0:
        return all(isinstance(e, (int, float, np.integer, np.floating)) for e in x)
    return False


def _flatten_vec(x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """Konvertiert in float-ndarray und flacht ggf. auf (D,) ab."""
    v = np.array(x, dtype=float)
    return v.flatten()


def _get_cached_sentence_encoder(
    model_name: str = _DEFAULT_ST_MODEL_NAME,
    *,
    device: str = "auto",
    batch_size: Optional[int] = None
) -> Callable[[List[str]], np.ndarray]:
    """
    Liefert einen gecachten Encoder: Callable(List[str]) -> ndarray (N, D).
    Bevorzugt ein projektspezifisches GenderEmbeddingModel, fällt sonst auf SentenceTransformer zurück.
    """
    global _GENDER_ENCODER_AVAILABLE

    # 1) Projektspezifisches Modell (falls vorhanden)
    if _GENDER_ENCODER_AVAILABLE is not False:
        cached = _ENCODER_CACHE.get(_GENDER_ENCODER_KEY)
        if cached is not None:
            return cached
        try:
            from gender_embedding_model import GenderEmbeddingModel  # type: ignore
            gem = GenderEmbeddingModel()  # Erwartet: .encode(list[str]) -> array

            def _gem_encode(texts: List[str]) -> np.ndarray:
                if hasattr(gem, "encode"):
                    arr = gem.encode(texts)
                else:
                    arr = [gem(t) for t in texts]
                return np.array(arr, dtype=float)

            test = _gem_encode(["_probe_"])
            _ENCODER_DIMENSION[_GENDER_ENCODER_KEY] = int(test.shape[-1])
            _ENCODER_CACHE[_GENDER_ENCODER_KEY] = _gem_encode
            _GENDER_ENCODER_AVAILABLE = True
            logger.info(
                "Using GenderEmbeddingModel as sentence encoder (dim=%d).",
                _ENCODER_DIMENSION[_GENDER_ENCODER_KEY],
            )
            return _gem_encode
        except Exception as e:
            logger.info(
                "GenderEmbeddingModel not available or failed to init; falling back to SentenceTransformer (%s). Error: %s",
                model_name,
                e,
            )
            _GENDER_ENCODER_AVAILABLE = False

    # 2) Fallback: SentenceTransformer (pro Modell eigener Cache)
    st_key = f"sentence_transformer::{model_name}::{device or 'auto'}::{batch_size or 'auto'}"
    cached = _ENCODER_CACHE.get(st_key)
    if cached is not None:
        return cached
    try:
        from sentence_transformers import SentenceTransformer  # lazy import

        encoder_kwargs = {}
        requested_device = None if device in (None, "auto") else device
        if requested_device:
            encoder_kwargs["device"] = requested_device
        st_model = SentenceTransformer(model_name, **encoder_kwargs)
        current_device = requested_device or getattr(st_model, "_target_device", None)
        encode_batch_size = batch_size or _DEFAULT_ST_BATCH_SIZE

        def _st_encode(texts: List[str]) -> np.ndarray:
            nonlocal st_model, current_device
            try:
                return st_model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    batch_size=encode_batch_size,
                    show_progress_bar=False
                )
            except RuntimeError as exc:
                message = str(exc).lower()
                if "cuda out of memory" in message and current_device != "cpu":
                    logger.warning(
                        "CUDA OOM during sentence encoding for model '%s'. Falling back to CPU.",
                        model_name
                    )
                    st_model = SentenceTransformer(model_name, device="cpu")
                    current_device = "cpu"
                    return st_model.encode(
                        texts,
                        convert_to_numpy=True,
                        normalize_embeddings=False,
                        batch_size=max(encode_batch_size // 2, 1),
                        show_progress_bar=False
                    )
                raise

        test = _st_encode(["_probe_"])
        _ENCODER_DIMENSION[st_key] = int(test.shape[-1])
        _ENCODER_CACHE[st_key] = _st_encode
        logger.info(
            "Loaded SentenceTransformer '%s' as sentence encoder (dim=%d).",
            model_name,
            _ENCODER_DIMENSION[st_key],
        )
        return _st_encode
    except Exception as e:
        logger.error(
            "Failed to load sentence encoder. Please install 'sentence-transformers' or provide a custom encoder. Error: %s",
            e,
        )
        raise ImportError("No sentence encoder available.") from e


def get_sentence_encoder(
    model_name: str = _DEFAULT_ST_MODEL_NAME,
    *,
    device: str = "auto",
    batch_size: Optional[int] = None
) -> Callable[[List[str]], np.ndarray]:
    """
    Public helper to access the cached sentence encoder.

    Returns a callable that maps a list of strings to a numpy array with shape (N, D).
    """
    return _get_cached_sentence_encoder(model_name=model_name, device=device, batch_size=batch_size)


# ------------------------------------------------------------------------------
# Kernfunktionen: PCA-Bias-Richtung, Neutralisierung, Projektion, CSV-Export
# ------------------------------------------------------------------------------

def compute_bias_direction(
    embedding_pairs: Sequence[Tuple[Union[str, Sequence[float], np.ndarray],
                                   Union[str, Sequence[float], np.ndarray]]],
    top_k: int = 1,
    *,
    encoder: Optional[Callable[[List[str]], np.ndarray]] = None,
    model_name: str = _DEFAULT_ST_MODEL_NAME,
    return_info: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Bestimmt Bias-Dimension(en) via PCA auf Satzpaar-Differenzen.

    Eingaben dürfen Textpaare, Vektoren oder gemischt sein:
      - Text/Text -> beide werden encodiert
      - Vektor/Vektor -> direkt verwendet
      - Text/Vektor -> Text wird encodiert, Vektor direkt (Achtung: Dim-Konsistenz!)
    Alle Paare müssen am Ende auf dieselbe Embedding-Dimension abbilden.

    Args:
        embedding_pairs: Liste von (a, b)-Paaren; b - a wird als Differenz benutzt.
        top_k: Anzahl gewünschter Bias-Dimensionen (Hauptkomponenten).
        encoder: Optionaler Encoder (List[str] -> ndarray (N, D)). Wenn None, wird gecachter
                 GenderEmbeddingModel bzw. SentenceTransformer genutzt.
        model_name: Name des ST-Modells, falls Fallback nötig.
        return_info: Wenn True, zusätzlich ein Info-Dict (Varianzanteile etc.) zurückgeben.

    Returns:
        - Wenn top_k == 1: np.ndarray der Form (D,), sonst (top_k, D).
        - Optional zusätzlich (bei return_info=True) ein Dict mit Diagnose-Infos.

    Raises:
        ValueError: Ungültige Eingaben, Dim-Mismatch, zu wenige gültige Differenzen oder top_k außerhalb des zulässigen Bereichs.
        ImportError: Falls Texte encodiert werden sollen, aber kein Encoder verfügbar ist.
    """
    if not embedding_pairs:
        raise ValueError("embedding_pairs ist leer – keine Bias-Dimension bestimmbar.")

    # 1) Texte sammeln (für Batch-Encoding), Vektoren direkt übernehmen
    #    Wir unterstützen gemischte Paare robust.
    pending_texts: List[str] = []
    for a, b in embedding_pairs:
        if isinstance(a, str):
            pending_texts.append(a)
        if isinstance(b, str):
            pending_texts.append(b)

    # Encoder bestimmen (nur wenn Texte vorkommen)
    enc = encoder
    if pending_texts and enc is None:
        enc = _get_cached_sentence_encoder(model_name=model_name)

    # 2) Hilfsfunktion: Element -> Vektor
    text_cache: Dict[str, np.ndarray] = {}
    if pending_texts:
        # Einmaliges Batch-Encoding (mit Stabilisierung gegen Duplikate)
        unique_texts = list(dict.fromkeys(pending_texts))
        mat = enc(unique_texts)  # type: ignore[arg-type]
        if not isinstance(mat, np.ndarray) or mat.ndim != 2:
            raise ValueError("Encoder muss ndarray der Form (N, D) liefern.")
        for t, v in zip(unique_texts, mat):
            text_cache[t] = _flatten_vec(v)

    def _as_vec(x: Union[str, Sequence[float], np.ndarray]) -> np.ndarray:
        if isinstance(x, str):
            return text_cache[x]
        if _is_numeric_vector(x):
            return _flatten_vec(x)
        raise ValueError(f"Unbekannter Eingabetyp: {type(x)}; erwartet str oder numerischer Vektor.")

    # 3) Differenzmatrix aufbauen (b - a) und Null-Differenzen filtern
    diffs: List[np.ndarray] = []
    dims: List[int] = []
    for a, b in embedding_pairs:
        va, vb = _as_vec(a), _as_vec(b)
        if va.shape != vb.shape:
            raise ValueError(f"Dimensionskonflikt im Paar: {va.shape} vs. {vb.shape}. "
                             "Stelle sicher, dass Encoder- und Vektordimensionen übereinstimmen.")
        d = vb - va
        dims.append(d.size)
        if np.linalg.norm(d) > 1e-12:
            diffs.append(d)

    if not diffs:
        raise ValueError("Alle Differenzen sind (nahezu) Null – PCA nicht möglich.")

    # 4) Embedding-Dimension und maximal zulässige Komponenten bestimmen
    embedding_dim = int(dims[0])
    if any(dd != embedding_dim for dd in dims):
        raise ValueError("Uneinheitliche Embedding-Dimensionen in den Paaren erkannt.")

    n_diffs = len(diffs)
    max_components = min(n_diffs, embedding_dim)
    if top_k < 1:
        raise ValueError("top_k muss >= 1 sein.")
    if top_k > max_components:
        raise ValueError(
            f"top_k={top_k} ist zu groß für {n_diffs} Differenzen mit Dimension {embedding_dim}. "
            f"Maximal zulässig: {max_components}."
        )

    diff_matrix = np.vstack(diffs)  # (n_diffs, D)

    # 5) PCA fitten
    pca = PCA(n_components=top_k)  # zentriert intern
    pca.fit(diff_matrix)
    components = pca.components_  # (top_k, D), orthonormal

    # Rückgabe wie zuvor (Kompatibilität): bei top_k==1 ein 1D-Vektor
    result = components[0] if top_k == 1 else components

    if return_info:
        info = {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "top_k_used": top_k,
            "embedding_dim": embedding_dim,
            "n_pairs": len(embedding_pairs),
            "n_diffs_used": n_diffs,
            "dropped_zero_diffs": len(embedding_pairs) - n_diffs,
        }
        return result, info
    return result


def _orthonormalize_rows(B: Union[np.ndarray, Sequence[Sequence[float]]]) -> np.ndarray:
    """
    Liefert eine orthonormale Basis U (r x D), die den Zeilenraum von B aufspannt.
    Numerisch stabil via QR auf B^T.
    """
    E = np.array(B, dtype=float)
    if E.ndim == 1:
        E = E.reshape(1, -1)
    if E.size == 0:
        return E
    # QR-Zerlegung auf der transponierten Matrix: Q: (D x r) mit orthonormalen Spalten
    Q, _ = np.linalg.qr(E.T)  # r <= min(D, #Zeilen)
    U = Q.T  # (r x D)
    return U


def remove_bias_component(
    vector: Union[np.ndarray, Sequence[float]],
    bias_directions: Union[np.ndarray, Sequence[Sequence[float]]]
) -> np.ndarray:
    """
    Entfernt die Projektion von 'vector' auf den Bias-Subraum (aufgespannt durch 'bias_directions').

    Args:
        vector: Eingabe-Embedding (D,)
        bias_directions: 1 Richtung (D,) oder mehrere (k, D)

    Returns:
        bias-bereinigtes Embedding (D,)
    """
    v = _flatten_vec(vector)
    B = np.array(bias_directions, dtype=float)
    if B.ndim == 1:
        B = B.reshape(1, -1)
    if B.size == 0:
        logger.warning("bias_directions leer; keine Entfernung durchgeführt.")
        return v

    U = _orthonormalize_rows(B)  # (r, D), orthonormal
    # Projektion des Vektors auf Subraum: P = U^T (U v); Entfernen: v - P
    v_proj_coords = U @ v            # (r,)
    v_neutral = v - (U.T @ v_proj_coords)
    return v_neutral


def bias_projection_score(
    vector: Union[np.ndarray, Sequence[float]],
    bias_directions: Union[np.ndarray, Sequence[Sequence[float]]]
) -> Union[float, np.ndarray]:
    """
    Skalarprojektion(en) von 'vector' auf die Bias-Dimension(en).

    Returns:
        - float bei einer Bias-Dimension
        - np.ndarray der Form (k,) bei mehreren Dimensionen
    """
    v = _flatten_vec(vector)
    B = np.array(bias_directions, dtype=float)
    if B.ndim == 1:
        B = B.reshape(1, -1)
    if B.size == 0:
        logger.warning("bias_directions leer; Score = 0.")
        return 0.0

    U = _orthonormalize_rows(B)  # (r, D)
    scores = U @ v               # (r,)
    return float(scores[0]) if scores.size == 1 else scores


def export_bias_projections(
    vectors: Union[np.ndarray, Sequence[Sequence[float]]],
    bias_directions: Union[np.ndarray, Sequence[Sequence[float]]],
    filepath: str,
    header_prefix: str = "bias_projection_"
) -> None:
    """
    Schreibt Bias-Projektionsscores für mehrere Vektoren als CSV (pro Richtung eine Spalte).
    """
    V = np.array(vectors, dtype=float)
    if V.ndim == 1:
        V = V.reshape(1, -1)

    B = np.array(bias_directions, dtype=float)
    if B.ndim == 1:
        B = B.reshape(1, -1)

    if B.size == 0:
        raise ValueError("bias_directions leer – Export nicht sinnvoll.")

    U = _orthonormalize_rows(B)  # (r, D)

    # Scores für alle Vektoren
    scores = (U @ V.T).T  # (N, r)
    r = scores.shape[1]

    with open(filepath, mode="w", newline="") as f:
        writer = csv.writer(f)
        header = ["index"] + [f"{header_prefix}{i+1}" for i in range(r)]
        writer.writerow(header)
        for idx, row in enumerate(scores):
            writer.writerow([idx] + [float(x) for x in row])
    logger.info("Exported bias projections for %d vectors to '%s'.", V.shape[0], filepath)
