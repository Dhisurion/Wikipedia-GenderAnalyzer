#!/usr/bin/env python3
"""
Training Pipeline for Gender Bias Detection with Interpretable Subvectors

A modular implementation for training a contrastive SentenceTransformer model
that decomposes embeddings into interpretable subvectors for gender bias detection.

Based on:
- Reimers & Gurevych (2019): Sentence-BERT
- Opitz & Frank (2022): SBERT studies Meaning Representations

Key components:
- TrainingDataLoader: Loads labeled data from corpus_builder.py exports
- ContrastivePairBuilder: Creates training pairs with hard-negative mining
- InterpretableSubvectorModel: Model with decomposed, interpretable subvectors
- SubvectorTrainer: Multi-task training with subvector-specific losses
- SubvectorAnalyzer: Probing and interpretation of learned subvectors

Usage:
    python training_pipeline.py --corpus-dir ./corpus --output-dir ./models
    python training_pipeline.py --corpus-dir ./corpus --epochs 5 --analyze
    python training_pipeline.py --list-models  # Show available embedding models

    # Use different embedding models:
    python training_pipeline.py --embedding-model small   # Fast (default)
    python training_pipeline.py --embedding-model base    # Better quality
    python training_pipeline.py --embedding-model large   # Best English quality
    python training_pipeline.py --embedding-model xlarge  # Multilingual
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np

logger = logging.getLogger("TrainingPipeline")


# =============================================================================
# Available Embedding Models
# =============================================================================

EMBEDDING_MODELS = {
    "small": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "description": "Fast, good quality (default)",
        "dim": 384,
        "vram": "~0.5 GB",
        "speed": "fastest"
    },
    "base": {
        "name": "sentence-transformers/all-MiniLM-L12-v2",
        "description": "More layers, better quality",
        "dim": 384,
        "vram": "~0.5 GB",
        "speed": "fast"
    },
    "large": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "description": "Best English quality, recommended",
        "dim": 768,
        "vram": "~1.5 GB",
        "speed": "medium"
    },
    "xlarge": {
        "name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "description": "Multilingual, highest capacity",
        "dim": 768,
        "vram": "~2 GB",
        "speed": "slow"
    }
}


def get_embedding_model_name(model_key: str) -> str:
    """
    Get the full model name from a model key.

    Args:
        model_key: Either a key from EMBEDDING_MODELS (small, base, large, xlarge)
                   or a full model name (e.g., 'sentence-transformers/all-MiniLM-L6-v2')

    Returns:
        The full model name string
    """
    if model_key in EMBEDDING_MODELS:
        return EMBEDDING_MODELS[model_key]["name"]
    # Assume it's a full model name
    return model_key


def print_available_models():
    """Print available embedding models with their descriptions."""
    print("\nAvailable Embedding Models:")
    print("-" * 70)
    for key, info in EMBEDDING_MODELS.items():
        print(f"  {key:8} - {info['description']}")
        print(f"           Model: {info['name']}")
        print(f"           Dim: {info['dim']}, VRAM: {info['vram']}, Speed: {info['speed']}")
        print()


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class TrainingExample:
    """A single training example from the corpus."""
    id: str
    old_sentence: str
    new_sentence: str
    label: int  # 1 = bias change, 0 = no bias / noise
    change_type: str = ""
    bias_patterns: Dict = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)

    def has_valid_texts(self) -> bool:
        """Check if both sentences are non-empty."""
        return bool(self.old_sentence.strip()) and bool(self.new_sentence.strip())

    def get_biased_sentence(self) -> Optional[str]:
        """Return the sentence that contains bias (if label=1)."""
        if self.label != 1:
            return None
        if "introduced" in self.change_type.lower():
            return self.new_sentence
        elif "removed" in self.change_type.lower():
            return self.old_sentence
        return self.new_sentence

    def get_neutral_sentence(self) -> Optional[str]:
        """Return the sentence without bias (if label=1)."""
        if self.label != 1:
            return None
        if "introduced" in self.change_type.lower():
            return self.old_sentence
        elif "removed" in self.change_type.lower():
            return self.new_sentence
        return self.old_sentence

    def get_bias_direction(self) -> int:
        """
        Get bias direction for subvector training.
        Returns: 1 = bias_introduced, -1 = bias_removed, 0 = neutral/other
        """
        if self.label == 0:
            return 0
        if "introduced" in self.change_type.lower():
            return 1
        elif "removed" in self.change_type.lower():
            return -1
        return 0


@dataclass
class SubvectorConfig:
    """Configuration for interpretable subvectors."""
    names: List[str]
    dim: int

    # Semantic targets for each subvector (for supervised training)
    # Maps subvector name to the feature it should capture
    semantic_targets: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.semantic_targets:
            # Default semantic targets based on Opitz & Frank approach
            self.semantic_targets = {
                "gender_polarity": "gender_terms",      # he/she, male/female
                "bias_direction": "bias_change",        # introduced vs removed
                "content_similarity": "semantic_sim",   # how similar old/new are
            }

    @property
    def total_dim(self) -> int:
        return len(self.names) * self.dim

    def get_slice(self, name: str) -> Tuple[int, int]:
        """Get start and end indices for a subvector."""
        idx = self.names.index(name)
        start = idx * self.dim
        end = (idx + 1) * self.dim
        return start, end

    def iter_slices(self):
        """Iterate over all subvector slices."""
        for name in self.names:
            yield name, self.get_slice(name)


# =============================================================================
# Training Data Loader
# =============================================================================

class TrainingDataLoader:
    """
    Loads training data from corpus_builder.py exports.
    """

    def __init__(self, corpus_dir: str = "./corpus"):
        self.corpus_dir = Path(corpus_dir)
        self.examples: List[TrainingExample] = []

    def load_labeled_pool(self, filename: str = "labeled_pool.json") -> List[TrainingExample]:
        """Load from labeled_pool.json (corpus_builder.py output)."""
        path = self.corpus_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Labeled pool not found: {path}")

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        examples = []
        for item in data:
            human_label = item.get('human_label', '')

            if not human_label or human_label not in ('positive', 'negative'):
                continue

            label = 1 if human_label == 'positive' else 0

            example = TrainingExample(
                id=item.get('content_hash', str(item.get('id', ''))),
                old_sentence=item.get('old_sentence', ''),
                new_sentence=item.get('new_sentence', ''),
                label=label,
                change_type=item.get('change_type', ''),
                bias_patterns={
                    'introduced': item.get('bias_introduced', {}),
                    'removed': item.get('bias_removed', {})
                },
                metadata={
                    'page_title': item.get('page_title', ''),
                    'similarity': item.get('similarity', 0),
                    'relevance_score': item.get('relevance_score', 0),
                }
            )

            if example.has_valid_texts():
                examples.append(example)

        self.examples = examples
        logger.info(f"Loaded {len(examples)} labeled examples from {filename}")
        return examples

    def load_split_files(self) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample]]:
        """Load train/val/test splits from HuggingFace format files."""
        train = self._load_split_file("gender_bias_train.json")
        val = self._load_split_file("gender_bias_validation.json")
        test = self._load_split_file("gender_bias_test.json")
        logger.info(f"Loaded splits: train={len(train)}, val={len(val)}, test={len(test)}")
        return train, val, test

    def _load_split_file(self, filename: str) -> List[TrainingExample]:
        """Load a single split file."""
        path = self.corpus_dir / filename
        if not path.exists():
            return []

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        examples = []
        for i, item in enumerate(data):
            example = TrainingExample(
                id=f"{filename}-{i}",
                old_sentence=item.get('old_sentence', ''),
                new_sentence=item.get('new_sentence', ''),
                label=item.get('label', 0),
                change_type=item.get('change_type', '')
            )
            if example.has_valid_texts():
                examples.append(example)

        return examples

    def create_splits(self, examples: Optional[List[TrainingExample]] = None,
                      train_ratio: float = 0.8,
                      val_ratio: float = 0.1,
                      seed: int = 42,
                      stratify: bool = True) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample]]:
        """Create train/val/test splits from examples.

        Methodological note:
            - Uses *stratified* splitting by label by default to keep class ratios stable.
            - Falls back to a random shuffle split if sklearn is unavailable or stratification fails.
        """
        if examples is None:
            examples = self.examples

        if train_ratio <= 0 or val_ratio < 0 or (train_ratio + val_ratio) >= 1:
            raise ValueError(
                f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}. "
                "Must satisfy train_ratio>0, val_ratio>=0, train_ratio+val_ratio<1."
            )

        test_ratio = 1.0 - train_ratio - val_ratio

        # Prefer stratified splitting (requires sklearn)
        try:
            from sklearn.model_selection import train_test_split
        except ImportError:
            train_test_split = None

        if train_test_split is not None:
            labels = [e.label for e in examples]
            strat_labels = labels if stratify else None

            # Check if stratification is feasible (at least 2 samples per class)
            if strat_labels is not None:
                uniq, cnt = np.unique(strat_labels, return_counts=True)
                if len(uniq) < 2 or int(np.min(cnt)) < 2:
                    strat_labels = None

            try:
                # Split train vs. temp (val+test)
                train, temp, _, y_temp = train_test_split(
                    examples,
                    labels,
                    test_size=(1.0 - train_ratio),
                    random_state=seed,
                    stratify=strat_labels
                )

                # Split temp into val vs. test
                temp_ratio = 1.0 - train_ratio
                test_size_in_temp = test_ratio / temp_ratio

                strat_temp = y_temp if strat_labels is not None else None
                if strat_temp is not None:
                    uniq2, cnt2 = np.unique(strat_temp, return_counts=True)
                    if len(uniq2) < 2 or int(np.min(cnt2)) < 2:
                        strat_temp = None

                val, test, _, _ = train_test_split(
                    temp,
                    y_temp,
                    test_size=test_size_in_temp,
                    random_state=seed,
                    stratify=strat_temp
                )

                logger.info(
                    f"Created STRATIFIED splits: train={len(train)}, val={len(val)}, test={len(test)} "
                    f"(pos_ratio train={np.mean([e.label for e in train]):.3f}, "
                    f"val={np.mean([e.label for e in val]):.3f}, "
                    f"test={np.mean([e.label for e in test]):.3f})"
                )
                return train, val, test

            except ValueError as e:
                logger.warning(
                    f"Stratified split failed ({e}); falling back to random shuffle split."
                )

        # Fallback: random shuffle split
        random.seed(seed)
        shuffled = list(examples)
        random.shuffle(shuffled)

        n = len(shuffled)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train = shuffled[:train_end]
        val = shuffled[train_end:val_end]
        test = shuffled[val_end:]

        logger.info(f"Created RANDOM splits: train={len(train)}, val={len(val)}, test={len(test)}")
        return train, val, test

    def get_statistics(self, examples: Optional[List[TrainingExample]] = None) -> Dict:
        """Get statistics about the loaded data."""
        if examples is None:
            examples = self.examples

        positive = sum(1 for e in examples if e.label == 1)
        negative = sum(1 for e in examples if e.label == 0)

        change_types = {}
        for e in examples:
            ct = e.change_type or 'unknown'
            change_types[ct] = change_types.get(ct, 0) + 1

        return {
            'total': len(examples),
            'positive': positive,
            'negative': negative,
            'positive_ratio': positive / max(len(examples), 1),
            'change_types': change_types
        }


# =============================================================================
# Contrastive Pair Builder
# =============================================================================

class ContrastivePairBuilder:
    """Creates contrastive training pairs with hard-negative mining."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._sentence_model = None

    def build_pairs(self,
                    examples: List[TrainingExample],
                    max_pairs: Optional[int] = None,
                    positive_ratio: float = 0.35,
                    use_hard_negatives: bool = False,
                    hard_negative_ratio: float = 0.3,
                    hard_negative_model: Optional[str] = None) -> List:
        """Build training pairs for contrastive learning."""
        try:
            from sentence_transformers import InputExample
        except ImportError:
            raise ImportError("sentence-transformers not installed.")

        random.seed(self.seed)

        biased_pool: List[str] = []
        neutral_pool: List[str] = []
        real_pairs: List[Tuple[List[str], float, str]] = []

        for ex in examples:
            if ex.label == 1:
                biased = ex.get_biased_sentence()
                neutral = ex.get_neutral_sentence()
                if biased and neutral:
                    biased_pool.append(biased)
                    neutral_pool.append(neutral)
                    real_pairs.append(([ex.old_sentence, ex.new_sentence], 0.0, f"real-{ex.id}"))
            else:
                neutral_pool.append(ex.old_sentence)
                neutral_pool.append(ex.new_sentence)
                real_pairs.append(([ex.old_sentence, ex.new_sentence], 1.0, f"real-{ex.id}"))

        logger.info(f"Built pools: {len(biased_pool)} biased, {len(neutral_pool)} neutral")

        pairs = list(real_pairs)

        base_count = len(real_pairs)
        target_total = max_pairs if max_pairs else base_count * 2
        additional_needed = max(0, target_total - base_count)
        positive_needed = int(additional_needed * positive_ratio)
        negative_needed = additional_needed - positive_needed

        # Synthetic positive pairs
        pairs.extend(self._sample_pairs(biased_pool, biased_pool, 1.0, positive_needed // 2, self.seed + 1))
        pairs.extend(self._sample_pairs(neutral_pool, neutral_pool, 1.0, positive_needed - (positive_needed // 2), self.seed + 2))

        # Negative pairs
        if use_hard_negatives and biased_pool and neutral_pool:
            hard_count = int(negative_needed * hard_negative_ratio)
            random_count = negative_needed - hard_count

            hard_negatives = self._mine_hard_negatives(biased_pool, neutral_pool, hard_count, hard_negative_model)
            pairs.extend(hard_negatives)
            pairs.extend(self._sample_pairs(biased_pool, neutral_pool, 0.0, random_count, self.seed + 4, False))
        else:
            pairs.extend(self._sample_pairs(biased_pool, neutral_pool, 0.0, negative_needed, self.seed + 3, False))

        random.shuffle(pairs)
        if max_pairs:
            pairs = pairs[:max_pairs]

        return [InputExample(texts=texts, label=label, guid=guid) for texts, label, guid in pairs]

    def _sample_pairs(self, pool_a, pool_b, label, count, seed, allow_same=True):
        if not pool_a or not pool_b or count <= 0:
            return []

        rng = random.Random(seed)
        pairs = []
        seen = set()

        for _ in range(count * 10):
            if len(pairs) >= count:
                break
            a, b = rng.choice(pool_a), rng.choice(pool_b)
            if not allow_same and a.strip() == b.strip():
                continue
            key = (a, b, label)
            if key not in seen:
                seen.add(key)
                pairs.append(([a, b], label, f"synth-{uuid.uuid4().hex[:8]}"))

        return pairs

    def _mine_hard_negatives(self, biased_pool, neutral_pool, count, model_name=None):
        if not biased_pool or not neutral_pool or count <= 0:
            return []

        try:
            import torch
            import torch.nn.functional as F
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return self._sample_pairs(biased_pool, neutral_pool, 0.0, count, self.seed + 100, False)

        # Resolve model key to full name if needed
        model_name = model_name or "small"
        resolved_name = get_embedding_model_name(model_name)

        if self._sentence_model is None:
            logger.info(f"Loading model for hard negative mining: {resolved_name}")
            self._sentence_model = SentenceTransformer(resolved_name)

        biased_emb = self._sentence_model.encode(biased_pool, convert_to_tensor=True, show_progress_bar=False)
        neutral_emb = self._sentence_model.encode(neutral_pool, convert_to_tensor=True, show_progress_bar=False)

        similarity_matrix = F.cosine_similarity(biased_emb.unsqueeze(1), neutral_emb.unsqueeze(0), dim=2)
        top_indices = torch.topk(similarity_matrix.flatten(), min(count * 3, len(similarity_matrix.flatten()))).indices

        hard_negatives = []
        seen = set()

        for idx in top_indices:
            if len(hard_negatives) >= count:
                break
            bi, ni = idx.item() // len(neutral_pool), idx.item() % len(neutral_pool)
            key = (biased_pool[bi], neutral_pool[ni])
            if key not in seen:
                seen.add(key)
                hard_negatives.append(([biased_pool[bi], neutral_pool[ni]], 0.0, f"hard-{uuid.uuid4().hex[:8]}"))

        logger.info(f"Mined {len(hard_negatives)} hard negatives")
        return hard_negatives


# =============================================================================
# Interpretable Subvector Model
# =============================================================================

class InterpretableSubvectorModel:
    """
    Wrapper for SentenceTransformer with interpretable subvector decomposition.

    Based on Opitz & Frank (2022): Decomposes embeddings into semantically
    meaningful subvectors that each capture a specific aspect of the input.

    Supports multiple embedding models via EMBEDDING_MODELS dictionary:
    - "small": all-MiniLM-L6-v2 (fast, 384 dim)
    - "base": all-MiniLM-L12-v2 (better, 384 dim)
    - "large": all-mpnet-base-v2 (best English, 768 dim)
    - "xlarge": paraphrase-multilingual-mpnet-base-v2 (multilingual, 768 dim)

    Or pass a full model name like "sentence-transformers/all-MiniLM-L6-v2".
    """

    def __init__(self,
                 base_model: str = "small",
                 subvector_config: Optional[SubvectorConfig] = None):
        from sentence_transformers import SentenceTransformer

        # Resolve model key to full name if needed
        self.base_model_key = base_model
        self.base_model_name = get_embedding_model_name(base_model)

        logger.info(f"Loading embedding model: {self.base_model_name}")
        if base_model in EMBEDDING_MODELS:
            info = EMBEDDING_MODELS[base_model]
            logger.info(f"  Description: {info['description']}")
            logger.info(f"  Dimension: {info['dim']}, VRAM: {info['vram']}")

        self.model = SentenceTransformer(self.base_model_name)

        # Default subvector configuration for gender bias detection
        self.config = subvector_config or SubvectorConfig(
            names=["gender_polarity", "bias_direction", "content_similarity"],
            dim=128,
            semantic_targets={
                "gender_polarity": "gender_terms",
                "bias_direction": "bias_change",
                "content_similarity": "semantic_sim",
            }
        )

        self._projection_layer = None
        self._auxiliary_heads = {}
        self._setup_subvector_layers()

    def _setup_subvector_layers(self):
        """Setup projection layer and auxiliary classification heads."""
        import torch
        import torch.nn as nn
        from sentence_transformers import models

        base_dim = self.model.get_sentence_embedding_dimension()
        target_dim = self.config.total_dim

        logger.info(f"Setting up subvector layers: {base_dim} -> {target_dim} "
                   f"({len(self.config.names)} subvectors x {self.config.dim} dim)")

        # Projection layer: projects base embeddings to subvector space
        self._projection_layer = models.Dense(
            in_features=base_dim,
            out_features=target_dim,
            activation_function=nn.Tanh()
        )

        # Add projection to model pipeline (the correct way for SentenceTransformer)
        # SentenceTransformer uses an ordered list of modules
        self.model._modules["subvector_projection"] = self._projection_layer

        # Auxiliary heads for each subvector (for interpretability training)
        # These help ensure each subvector captures its intended semantic feature
        for name in self.config.names:
            # Binary classification head for each subvector
            head = nn.Sequential(
                nn.Linear(self.config.dim, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 2)  # Binary classification
            )
            self._auxiliary_heads[name] = head

    def encode(self, sentences: List[str], **kwargs) -> np.ndarray:
        """Encode sentences to subvector embeddings."""
        return self.model.encode(sentences, **kwargs)

    def encode_to_subvectors(self, sentences: List[str],
                             batch_size: int = 32) -> Dict[str, np.ndarray]:
        """
        Encode sentences and split into named subvectors.

        Returns:
            Dict mapping subvector names to their embeddings
        """
        full_embeddings = self.model.encode(
            sentences,
            convert_to_numpy=True,
            batch_size=batch_size,
            show_progress_bar=False
        )

        subvectors = {}
        for name, (start, end) in self.config.iter_slices():
            subvectors[name] = full_embeddings[:, start:end]

        return subvectors

    def get_subvector(self, embeddings: np.ndarray, name: str) -> np.ndarray:
        """Extract a specific subvector from full embeddings."""
        start, end = self.config.get_slice(name)
        return embeddings[:, start:end]

    def save(self, path: str):
        """Save model and config."""
        import torch

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save sentence transformer
        self.model.save(str(path / "sentence_transformer"))

        # Save subvector config
        config_dict = {
            "names": self.config.names,
            "dim": self.config.dim,
            "semantic_targets": self.config.semantic_targets,
            "base_model": self.base_model_name,
            "base_model_key": self.base_model_key
        }
        with open(path / "subvector_config.json", 'w') as f:
            json.dump(config_dict, f, indent=2)

        # Save auxiliary heads
        heads_state = {name: head.state_dict() for name, head in self._auxiliary_heads.items()}
        torch.save(heads_state, path / "auxiliary_heads.pt")

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "InterpretableSubvectorModel":
        """Load model from path."""
        import torch
        from sentence_transformers import SentenceTransformer

        path = Path(path)

        # Load config
        with open(path / "subvector_config.json", 'r') as f:
            config_dict = json.load(f)

        config = SubvectorConfig(
            names=config_dict["names"],
            dim=config_dict["dim"],
            semantic_targets=config_dict.get("semantic_targets", {})
        )

        # Create instance
        instance = cls.__new__(cls)
        instance.base_model_name = config_dict.get("base_model", "unknown")
        instance.base_model_key = config_dict.get("base_model_key", "custom")
        instance.config = config

        # Load sentence transformer
        instance.model = SentenceTransformer(str(path / "sentence_transformer"))

        # Load auxiliary heads
        instance._auxiliary_heads = {}
        heads_path = path / "auxiliary_heads.pt"
        if heads_path.exists():
            import torch.nn as nn
            heads_state = torch.load(heads_path, map_location='cpu')
            for name in config.names:
                head = nn.Sequential(
                    nn.Linear(config.dim, 64),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, 2)
                )
                if name in heads_state:
                    head.load_state_dict(heads_state[name])
                instance._auxiliary_heads[name] = head

        logger.info(f"Model loaded from {path}")
        return instance


# =============================================================================
# Subvector Trainer
# =============================================================================

class SubvectorTrainer:
    """
    Trainer for interpretable subvector model.

    Uses multi-task learning:
    1. Contrastive loss on full embeddings (main task)
    2. Auxiliary losses on individual subvectors (interpretability)
    """

    def __init__(self,
                 model: InterpretableSubvectorModel,
                 output_dir: str = "./models"):
        self.model = model
        self.output_dir = Path(output_dir)

    def train(self,
              train_pairs: List,
              train_examples: List[TrainingExample],
              val_examples: Optional[List[TrainingExample]] = None,
              test_examples: Optional[List[TrainingExample]] = None,
              epochs: int = 3,
              batch_size: int = 16,
              learning_rate: float = 2e-5,
              contrastive_margin: float = 0.5,
              auxiliary_weight: float = 0.1,
              evaluate_test: bool = False,
              run_id: Optional[str] = None) -> Dict:
        """
        Train model with multi-task objective.

        Args:
            train_pairs: InputExample pairs for contrastive learning
            train_examples: Original examples (for auxiliary task labels)
            val_examples: Validation examples (held out from embedding training)
            test_examples: Test examples (held out; only evaluated if evaluate_test=True)
            epochs: Training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            contrastive_margin: Margin for contrastive loss
            auxiliary_weight: Weight for auxiliary subvector losses
            evaluate_test: If True, evaluate probe on test split (for final reporting)
            run_id: Run identifier
        """
        from sentence_transformers import losses
        from torch.utils.data import DataLoader
        import torch

        run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # Create dataloader for contrastive learning
        dataloader = DataLoader(train_pairs, shuffle=True, batch_size=batch_size)

        # Main contrastive loss
        contrastive_loss = losses.ContrastiveLoss(
            model=self.model.model,
            distance_metric=losses.SiameseDistanceMetric.COSINE_DISTANCE,
            margin=contrastive_margin
        )

        warmup_steps = int(len(dataloader) * epochs * 0.1)

        logger.info(f"Starting training: {epochs} epochs, {len(train_pairs)} pairs")
        logger.info(f"Subvectors: {self.model.config.names}")
        logger.info(f"Auxiliary weight: {auxiliary_weight}")

        # Train with contrastive loss (main task)
        self.model.model.fit(
            train_objectives=[(dataloader, contrastive_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={"lr": learning_rate},
            output_path=str(run_dir / "checkpoints"),
            show_progress_bar=True
        )

        # Train auxiliary heads (optional, for better interpretability)
        if auxiliary_weight > 0 and train_examples:
            self._train_auxiliary_heads(train_examples, epochs=2, learning_rate=1e-4)

        # Save model
        self.model.save(str(run_dir / "model"))

        # Evaluate (probe classifier)
        # Important: The probe is trained on the *training* split and evaluated on *val* / *test*
        # to avoid in-sample inflation.
        metrics: Dict = {}
        if val_examples:
            metrics = {
                "val": self.evaluate(train_examples=train_examples, eval_examples=val_examples, split_name="val")
            }
            logger.info(f"Validation metrics: {metrics['val']}")

        # Optional held-out test evaluation (use only for final reporting)
        if evaluate_test and test_examples:
            probe_train = list(train_examples) + (list(val_examples) if val_examples else [])
            metrics["test"] = self.evaluate(train_examples=probe_train, eval_examples=test_examples, split_name="test")
            logger.info(f"Test metrics: {metrics['test']}")

        # Save config
        config = {
            "base_model": self.model.base_model_name,
            "base_model_key": self.model.base_model_key,
            "subvector_config": {
                "names": self.model.config.names,
                "dim": self.model.config.dim,
                "semantic_targets": self.model.config.semantic_targets
            },
            "training": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "contrastive_margin": contrastive_margin,
                "auxiliary_weight": auxiliary_weight,
                "train_pairs": len(train_pairs),
                "train_examples": len(train_examples),
                "val_examples": len(val_examples) if val_examples else 0,
                "test_examples": len(test_examples) if test_examples else 0,
                "evaluate_test": bool(evaluate_test),
            },
            "metrics": metrics
        }

        with open(run_dir / "training_config.json", 'w') as f:
            json.dump(config, f, indent=2)

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "model_path": str(run_dir / "model"),
            "config": config,
            "metrics": metrics
        }

    def _train_auxiliary_heads(self, examples: List[TrainingExample],
                               epochs: int = 2, learning_rate: float = 1e-4):
        """Train auxiliary classification heads for each subvector."""
        import torch
        import torch.nn as nn

        logger.info("Training auxiliary heads for subvector interpretability...")

        # Encode all sentences
        old_sentences = [e.old_sentence for e in examples]
        new_sentences = [e.new_sentence for e in examples]

        old_emb = self.model.encode(old_sentences, convert_to_numpy=True, show_progress_bar=False)
        new_emb = self.model.encode(new_sentences, convert_to_numpy=True, show_progress_bar=False)

        # Prepare labels for each auxiliary task
        labels = {
            "gender_polarity": [],  # Does the change involve gender term changes?
            "bias_direction": [],   # Is bias introduced (1) or removed (0)?
            "content_similarity": [] # Are sentences similar (1) or different (0)?
        }

        for e in examples:
            # Gender polarity: based on change_type
            has_gender = 1 if "pronoun" in e.change_type.lower() or e.label == 1 else 0
            labels["gender_polarity"].append(has_gender)

            # Bias direction
            if "introduced" in e.change_type.lower():
                labels["bias_direction"].append(1)
            else:
                labels["bias_direction"].append(0)

            # Content similarity: use metadata if available
            sim = e.metadata.get("similarity", 0.5)
            labels["content_similarity"].append(1 if sim > 0.7 else 0)

        # Train each head
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for name, head in self.model._auxiliary_heads.items():
            if name not in labels:
                continue

            head = head.to(device)
            head.train()

            # Get subvector embeddings
            diff_emb = new_emb - old_emb  # Change vector
            start, end = self.model.config.get_slice(name)
            subvec = diff_emb[:, start:end]

            X = torch.tensor(subvec, dtype=torch.float32).to(device)
            y = torch.tensor(labels[name], dtype=torch.long).to(device)

            optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate)
            criterion = nn.CrossEntropyLoss()

            for epoch in range(epochs):
                optimizer.zero_grad()
                outputs = head(X)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()

            # Evaluate
            head.eval()
            with torch.no_grad():
                preds = head(X).argmax(dim=1)
                acc = (preds == y).float().mean().item()

            logger.info(f"  {name} auxiliary head: accuracy = {acc:.3f}")

    def _build_probe_features(self, examples: List[TrainingExample]) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Build a compact feature matrix for the linear probe.

        Features are derived from each subvector (norm diff, cosine similarity, L2 distance)
        plus a global diff-norm feature.
        """
        valid = [e for e in examples if e.has_valid_texts()]
        if not valid:
            return np.empty((0, 0)), np.empty((0,)), {
                "n_samples": 0, "n_positive": 0, "n_negative": 0
            }

        # Encode
        old_emb = self.model.encode([e.old_sentence for e in valid], convert_to_numpy=True, show_progress_bar=False)
        new_emb = self.model.encode([e.new_sentence for e in valid], convert_to_numpy=True, show_progress_bar=False)
        labels = np.array([e.label for e in valid], dtype=int)

        # Features from subvectors
        features = []
        for _, (start, end) in self.model.config.iter_slices():
            old_sub = old_emb[:, start:end]
            new_sub = new_emb[:, start:end]

            # Per-subvector features
            norm_diff = np.linalg.norm(new_sub, axis=1) - np.linalg.norm(old_sub, axis=1)
            denom = (np.linalg.norm(old_sub, axis=1) * np.linalg.norm(new_sub, axis=1) + 1e-8)
            cos_sim = np.sum(old_sub * new_sub, axis=1) / denom
            l2_dist = np.linalg.norm(new_sub - old_sub, axis=1)

            features.extend([norm_diff, cos_sim, l2_dist])

        # Global features
        diff = new_emb - old_emb
        features.append(np.linalg.norm(diff, axis=1))

        X = np.column_stack(features).astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        info = {
            "n_samples": int(len(valid)),
            "n_positive": int(labels.sum()),
            "n_negative": int(len(labels) - labels.sum()),
            "positive_ratio": float(labels.mean()) if len(labels) else 0.0
        }
        return X, labels, info

    def evaluate(self,
                 train_examples: List[TrainingExample],
                 eval_examples: List[TrainingExample],
                 split_name: str = "eval") -> Dict:
        """Evaluate embedding quality via an **out-of-sample** linear probe.

        The probe (logistic regression) is fitted on ``train_examples`` and evaluated on
        ``eval_examples``.

        This avoids the in-sample inflation of fitting and scoring on the same set.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X_train, y_train, train_info = self._build_probe_features(train_examples)
        X_eval, y_eval, eval_info = self._build_probe_features(eval_examples)

        # Require a minimum amount of data for stable metrics
        if len(y_train) < 10 or len(y_eval) < 10:
            return {}

        # Need both classes for a meaningful binary probe
        if len(np.unique(y_train)) < 2 or len(np.unique(y_eval)) < 2:
            return {}

        # Logistic regression probe (with scaling)
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                max_iter=2000,
                random_state=42,
                class_weight="balanced"
            ))
        ])

        clf.fit(X_train, y_train)
        preds = clf.predict(X_eval)

        return {
            "split": split_name,
            "probe": "logreg_scaled",
            "probe_train_split": "train" if split_name == "val" else "train+val" if split_name == "test" else "train",
            "accuracy": float(accuracy_score(y_eval, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_eval, preds)),
            "f1_macro": float(f1_score(y_eval, preds, average='macro', zero_division=0)),
            "f1_positive": float(f1_score(y_eval, preds, pos_label=1, zero_division=0)),
            "f1_negative": float(f1_score(y_eval, preds, pos_label=0, zero_division=0)),
            "n_train": int(train_info.get("n_samples", 0)),
            "n_eval": int(eval_info.get("n_samples", 0)),
            "train_positive_ratio": float(train_info.get("positive_ratio", 0.0)),
            "eval_positive_ratio": float(eval_info.get("positive_ratio", 0.0)),
        }


# =============================================================================
# Subvector Analyzer (Probing & Interpretation)
# =============================================================================

class SubvectorAnalyzer:
    """
    Analyzer for interpreting and probing learned subvectors.

    Implements probing tasks to verify that each subvector captures
    its intended semantic feature, following Opitz & Frank (2022).
    """

    def __init__(self, model: InterpretableSubvectorModel):
        self.model = model

    def probe_subvector(self,
                        subvector_name: str,
                        sentences: List[str],
                        labels: List[int],
                        test_ratio: float = 0.2) -> Dict:
        """
        Probe a subvector to test if it captures a specific feature.

        Uses a simple classifier on the subvector to predict labels.
        High accuracy indicates the subvector captures that feature.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, f1_score

        # Need both classes for a meaningful probe
        if len(set(labels)) < 2:
            return {
                "subvector": subvector_name,
                "error": "not enough class variety for probing",
                "n_samples": len(labels)
            }

        # Encode and extract subvector
        embeddings = self.model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
        subvector = self.model.get_subvector(embeddings, subvector_name)

        # Split (stratified where possible)
        strat = labels
        try:
            uniq, cnt = np.unique(labels, return_counts=True)
            if len(uniq) < 2 or int(np.min(cnt)) < 2:
                strat = None
        except Exception:
            strat = None

        X_train, X_test, y_train, y_test = train_test_split(
            subvector, labels, test_size=test_ratio, random_state=42, stratify=strat
        )

        # Train probe
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, y_train)

        # Evaluate
        train_pred = clf.predict(X_train)
        test_pred = clf.predict(X_test)

        return {
            "subvector": subvector_name,
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "test_f1": float(f1_score(y_test, test_pred, average='macro')),
            "n_train": len(y_train),
            "n_test": len(y_test)
        }

    def analyze_all_subvectors(self, examples: List[TrainingExample]) -> Dict:
        """
        Analyze all subvectors with appropriate probing tasks.

        Returns probing results for each subvector.
        """
        results = {}

        # Prepare sentences and labels
        all_sentences = []
        gender_labels = []
        bias_labels = []

        for e in examples:
            all_sentences.extend([e.old_sentence, e.new_sentence])

            # Gender presence (simplified)
            has_gender = 1 if e.label == 1 or "pronoun" in e.change_type.lower() else 0
            gender_labels.extend([has_gender, has_gender])

            # Bias label
            bias_labels.extend([e.label, e.label])

        # Probe gender_polarity
        if "gender_polarity" in self.model.config.names and len(set(gender_labels)) > 1:
            results["gender_polarity"] = self.probe_subvector(
                "gender_polarity", all_sentences, gender_labels
            )

        # Probe bias_direction with change vectors
        if "bias_direction" in self.model.config.names:
            # For bias direction, use the difference vector
            old_sents = [e.old_sentence for e in examples]
            new_sents = [e.new_sentence for e in examples]
            bias_dir_labels = [e.label for e in examples]

            if len(set(bias_dir_labels)) > 1:
                old_emb = self.model.encode(old_sents, convert_to_numpy=True, show_progress_bar=False)
                new_emb = self.model.encode(new_sents, convert_to_numpy=True, show_progress_bar=False)

                diff_emb = new_emb - old_emb
                start, end = self.model.config.get_slice("bias_direction")
                diff_subvec = diff_emb[:, start:end]

                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import train_test_split
                from sklearn.metrics import accuracy_score, f1_score

                X_train, X_test, y_train, y_test = train_test_split(
                    diff_subvec, bias_dir_labels, test_size=0.2, random_state=42
                )

                clf = LogisticRegression(max_iter=1000, random_state=42)
                clf.fit(X_train, y_train)

                results["bias_direction"] = {
                    "subvector": "bias_direction",
                    "train_accuracy": float(accuracy_score(y_train, clf.predict(X_train))),
                    "test_accuracy": float(accuracy_score(y_test, clf.predict(X_test))),
                    "test_f1": float(f1_score(y_test, clf.predict(X_test), average='macro')),
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                    "note": "Probed on difference vectors (new - old)"
                }

        return results

    def visualize_subvectors(self,
                             examples: List[TrainingExample],
                             output_path: Optional[str] = None,
                             method: str = "tsne") -> Dict:
        """
        Visualize subvector embeddings using dimensionality reduction.

        Args:
            examples: Examples to visualize
            output_path: Path to save visualization (optional)
            method: 'tsne' or 'umap'

        Returns:
            Dict with coordinates for each subvector
        """
        try:
            from sklearn.manifold import TSNE
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib/sklearn not available for visualization")
            return {}

        # Encode
        old_sents = [e.old_sentence for e in examples]
        new_sents = [e.new_sentence for e in examples]
        labels = [e.label for e in examples]

        old_emb = self.model.encode(old_sents, convert_to_numpy=True, show_progress_bar=False)
        new_emb = self.model.encode(new_sents, convert_to_numpy=True, show_progress_bar=False)
        diff_emb = new_emb - old_emb

        results = {}
        n_subvectors = len(self.model.config.names)

        fig, axes = plt.subplots(1, n_subvectors, figsize=(5 * n_subvectors, 5))
        if n_subvectors == 1:
            axes = [axes]

        for idx, (name, (start, end)) in enumerate(self.model.config.iter_slices()):
            subvec = diff_emb[:, start:end]

            # Reduce dimensionality
            if method == "tsne" and len(subvec) > 5:
                perplexity = min(30, len(subvec) - 1)
                reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42)
                coords = reducer.fit_transform(subvec)
            else:
                # Simple PCA fallback
                from sklearn.decomposition import PCA
                reducer = PCA(n_components=2)
                coords = reducer.fit_transform(subvec)

            results[name] = {
                "coordinates": coords.tolist(),
                "labels": labels
            }

            # Plot
            ax = axes[idx]
            colors = ['blue' if l == 0 else 'red' for l in labels]
            ax.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=0.6)
            ax.set_title(f"{name}\n(blue=no-bias, red=bias)")
            ax.set_xlabel("Dim 1")
            ax.set_ylabel("Dim 2")

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Visualization saved to {output_path}")

        plt.close()

        return results

    def compute_subvector_correlations(self, examples: List[TrainingExample]) -> Dict:
        """
        Compute correlations between subvectors and various features.
        """
        # Encode
        old_sents = [e.old_sentence for e in examples]
        new_sents = [e.new_sentence for e in examples]

        old_emb = self.model.encode(old_sents, convert_to_numpy=True, show_progress_bar=False)
        new_emb = self.model.encode(new_sents, convert_to_numpy=True, show_progress_bar=False)
        diff_emb = new_emb - old_emb

        # Features to correlate with
        labels = np.array([e.label for e in examples])
        similarities = np.array([e.metadata.get('similarity', 0.5) for e in examples])

        correlations = {}

        for name, (start, end) in self.model.config.iter_slices():
            subvec = diff_emb[:, start:end]
            subvec_norm = np.linalg.norm(subvec, axis=1)

            # Correlation with label
            label_corr = np.corrcoef(subvec_norm, labels)[0, 1] if len(set(labels)) > 1 else 0

            # Correlation with similarity
            sim_corr = np.corrcoef(subvec_norm, similarities)[0, 1] if np.std(similarities) > 0 else 0

            correlations[name] = {
                "correlation_with_bias_label": float(label_corr) if not np.isnan(label_corr) else 0,
                "correlation_with_similarity": float(sim_corr) if not np.isnan(sim_corr) else 0,
                "mean_norm": float(np.mean(subvec_norm)),
                "std_norm": float(np.std(subvec_norm))
            }

        return correlations

    def generate_report(self, examples: List[TrainingExample], output_dir: str) -> str:
        """Generate a comprehensive analysis report."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        report = {
            "model_config": {
                "base_model": self.model.base_model_name,
                "subvector_names": self.model.config.names,
                "subvector_dim": self.model.config.dim,
                "total_dim": self.model.config.total_dim
            },
            "data": {
                "n_examples": len(examples),
                "n_positive": sum(1 for e in examples if e.label == 1),
                "n_negative": sum(1 for e in examples if e.label == 0)
            }
        }

        # Probing results
        logger.info("Running probing analysis...")
        report["probing_results"] = self.analyze_all_subvectors(examples)

        # Correlations
        logger.info("Computing correlations...")
        report["correlations"] = self.compute_subvector_correlations(examples)

        # Visualization
        logger.info("Generating visualization...")
        viz_path = output_dir / "subvector_visualization.png"
        self.visualize_subvectors(examples, str(viz_path))
        report["visualization_path"] = str(viz_path)

        # Save report
        report_path = output_dir / "subvector_analysis_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"Analysis report saved to {report_path}")

        # Print summary
        print("\n" + "="*60)
        print("SUBVECTOR ANALYSIS REPORT")
        print("="*60)

        print(f"\nModel: {self.model.base_model_name}")
        print(f"Subvectors: {self.model.config.names}")
        print(f"Data: {report['data']['n_positive']} positive, {report['data']['n_negative']} negative")

        print("\nProbing Results:")
        for name, results in report["probing_results"].items():
            print(f"  {name}:")
            print(f"    Test Accuracy: {results.get('test_accuracy', 'N/A'):.3f}")
            print(f"    Test F1: {results.get('test_f1', 'N/A'):.3f}")

        print("\nCorrelations with Bias Label:")
        for name, corr in report["correlations"].items():
            print(f"  {name}: {corr['correlation_with_bias_label']:.3f}")

        return str(report_path)


# =============================================================================
# Main CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Training Pipeline for Gender Bias Detection with Interpretable Subvectors",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Data arguments
    parser.add_argument("--corpus-dir", type=str, default="./corpus",
                        help="Directory with corpus_builder.py exports")
    parser.add_argument("--output-dir", type=str, default="./models",
                        help="Output directory for trained models")

    # Model arguments
    parser.add_argument("--embedding-model", type=str, default="small",
                        choices=list(EMBEDDING_MODELS.keys()),
                        help="Embedding model: small (fast), base (better), large (best), xlarge (multilingual)")
    parser.add_argument("--base-model", type=str, default=None,
                        help="[Legacy] Full model name, e.g. 'sentence-transformers/all-MiniLM-L6-v2'. "
                             "Use --embedding-model for predefined options.")
    parser.add_argument("--list-models", action="store_true",
                        help="List available embedding models and exit")
    parser.add_argument("--subvector-dim", type=int, default=128,
                        help="Dimension of each subvector")
    parser.add_argument("--subvector-names", type=str,
                        default="gender_polarity,bias_direction,content_similarity",
                        help="Comma-separated subvector names")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=2e-5,
                        help="Learning rate")
    parser.add_argument("--contrastive-margin", type=float, default=0.5,
                        help="Margin for contrastive loss")
    parser.add_argument("--auxiliary-weight", type=float, default=0.1,
                        help="Weight for auxiliary subvector losses")

    # Pair building arguments
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Maximum number of training pairs")
    parser.add_argument("--use-hard-negatives", action="store_true",
                        help="Enable hard negative mining")
    parser.add_argument("--hard-negative-ratio", type=float, default=0.3,
                        help="Ratio of hard negatives")
    parser.add_argument("--positive-ratio", type=float, default=0.35,
                        help="Ratio of positive (similar) synthetic pairs (lower => more negatives)")

    # Analysis arguments
    parser.add_argument("--analyze", action="store_true",
                        help="Run subvector analysis after training")
    parser.add_argument("--analyze-only", type=str, default=None,
                        help="Path to existing model for analysis only")

    # Evaluation arguments
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also evaluate a probe classifier on the held-out test set. "
                             "Use this only for final reporting (avoid peeking at test during tuning).")

    # Other arguments
    parser.add_argument("--run-id", type=str, default=None,
                        help="Custom run identifier")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()

    # Handle --list-models
    if args.list_models:
        print_available_models()
        return

    # Determine which model to use: --base-model overrides --embedding-model
    if args.base_model:
        model_to_use = args.base_model
        logger.info(f"Using custom model from --base-model: {model_to_use}")
    else:
        model_to_use = args.embedding_model
        logger.info(f"Using predefined model: {model_to_use} ({EMBEDDING_MODELS[model_to_use]['name']})")

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        pass

    # Load data
    logger.info(f"Loading data from {args.corpus_dir}")
    loader = TrainingDataLoader(args.corpus_dir)
    examples = loader.load_labeled_pool()
    train, val, test = loader.create_splits(examples, seed=args.seed)

    stats = loader.get_statistics(train)
    logger.info(f"Training data: {stats}")

    # Analysis only mode
    if args.analyze_only:
        logger.info(f"Loading model from {args.analyze_only} for analysis...")
        model = InterpretableSubvectorModel.load(args.analyze_only)
        analyzer = SubvectorAnalyzer(model)

        all_examples = train + val + test
        report_path = analyzer.generate_report(all_examples, args.analyze_only)
        print(f"\nReport saved to: {report_path}")
        return

    # Create model
    subvector_names = [n.strip() for n in args.subvector_names.split(",")]
    subvector_config = SubvectorConfig(
        names=subvector_names,
        dim=args.subvector_dim
    )

    logger.info("Creating interpretable subvector model...")
    model = InterpretableSubvectorModel(
        base_model=model_to_use,
        subvector_config=subvector_config
    )

    # Build training pairs
    logger.info("Building training pairs...")
    pair_builder = ContrastivePairBuilder(seed=args.seed)
    train_pairs = pair_builder.build_pairs(
        examples=train,
        max_pairs=args.max_pairs,
        positive_ratio=args.positive_ratio,
        use_hard_negatives=args.use_hard_negatives,
        hard_negative_ratio=args.hard_negative_ratio,
        hard_negative_model=model_to_use if args.use_hard_negatives else None
    )

    # Train
    logger.info("Starting training...")
    trainer = SubvectorTrainer(model=model, output_dir=args.output_dir)
    results = trainer.train(
        train_pairs=train_pairs,
        train_examples=train,
        val_examples=val,
        test_examples=test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        contrastive_margin=args.contrastive_margin,
        auxiliary_weight=args.auxiliary_weight,
        evaluate_test=args.evaluate_test,
        run_id=args.run_id
    )

    # Print results
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Run ID: {results['run_id']}")
    print(f"Model saved to: {results['model_path']}")

    if results['metrics']:
        print("\nEvaluation Metrics (Probe classifier, out-of-sample):")

        val_m = results['metrics'].get('val', {}) or {}
        if val_m:
            print("\n  Validation:")
            print(f"    accuracy:          {val_m.get('accuracy', 0):.4f}")
            print(f"    balanced_accuracy: {val_m.get('balanced_accuracy', 0):.4f}")
            print(f"    f1_macro:          {val_m.get('f1_macro', 0):.4f}")
            print(f"    f1_positive:       {val_m.get('f1_positive', 0):.4f}")
            print(f"    n_train / n_eval:  {val_m.get('n_train', 0)} / {val_m.get('n_eval', 0)}")

        test_m = results['metrics'].get('test', {}) or {}
        if test_m:
            print("\n  Test (held-out):")
            print(f"    accuracy:          {test_m.get('accuracy', 0):.4f}")
            print(f"    balanced_accuracy: {test_m.get('balanced_accuracy', 0):.4f}")
            print(f"    f1_macro:          {test_m.get('f1_macro', 0):.4f}")
            print(f"    f1_positive:       {test_m.get('f1_positive', 0):.4f}")
            print(f"    n_train / n_eval:  {test_m.get('n_train', 0)} / {test_m.get('n_eval', 0)}")

    # Run analysis if requested
    if args.analyze:
        print("\n" + "="*60)
        print("RUNNING SUBVECTOR ANALYSIS")
        print("="*60)

        analyzer = SubvectorAnalyzer(model)
        all_examples = train + val + test
        report_path = analyzer.generate_report(all_examples, results['run_dir'])

    print("\nTo use the trained model:")
    print(f"  from training_pipeline import InterpretableSubvectorModel")
    print(f"  model = InterpretableSubvectorModel.load('{results['model_path']}')")


if __name__ == "__main__":
    main()
