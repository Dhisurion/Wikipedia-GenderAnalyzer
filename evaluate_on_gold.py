#!/usr/bin/env python3
"""
Mini-Gold Evaluation for WikipediaGenderAnalyzer

This script evaluates a trained InterpretableSubvectorModel on a manually labeled
"mini gold" file (typically a small, balanced subset such as 50 examples).

Important methodological note:
This project evaluates the embedding via a linear probe (logistic regression) on
features derived from the (sub-)embeddings. The probe can be trained either:
  - on the weak-labeled corpus split (recommended default), then evaluated on gold, or
  - via cross-validation on the gold set only (useful when no corpus labels are available).

Examples:
  # Train probe on corpus train split, evaluate on gold
  python evaluate_on_gold.py --model-path models/run_3b20bfb9/model --gold-file corpus_gold/labeled_pool.json --output results/mini_gold_eval.json

  # 5-fold CV on gold only (no corpus required)
  python evaluate_on_gold.py --model-path models/run_3b20bfb9/model --gold-file corpus_gold/labeled_pool.json --mode gold-cv --output results/mini_gold_cv.json
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("MiniGoldEval")


def _safe_mkdir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _load_gold_file(path: str) -> Tuple[List["TrainingExample"], List[Dict[str, Any]], List[str]]:
    from training_pipeline import TrainingExample

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Gold file not found: {p}")

    raw = json.load(open(p, "r", encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Gold file must be a JSON list, got: {type(raw).__name__}")

    examples: List[TrainingExample] = []
    gold_hashes: List[str] = []
    raw_kept: List[Dict[str, Any]] = []

    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        hl = item.get("human_label")
        if hl not in ("positive", "negative"):
            continue

        old = (item.get("old_sentence") or "").strip()
        new = (item.get("new_sentence") or "").strip()
        if not old or not new:
            continue

        content_hash = (item.get("content_hash") or "").strip()
        if content_hash:
            gold_hashes.append(content_hash)

        examples.append(
            TrainingExample(
                id=content_hash or f"gold-{i}",
                old_sentence=old,
                new_sentence=new,
                label=1 if hl == "positive" else 0,
                change_type=item.get("change_type", "") or "",
                metadata={
                    "page_title": item.get("page_title", "") or "",
                    "similarity": item.get("similarity", 0.5),
                    "gold_source": str(p),
                },
            )
        )
        raw_kept.append(item)

    return examples, raw_kept, gold_hashes


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape != (2, 2):
        # Fallback for edge cases (should not happen with balanced gold).
        tn = int(cm[0, 0]) if cm.size else 0
        fp = fn = tp = 0
    else:
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_pos": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_pos": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_neg": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_neg": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_neg": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _train_probe(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")),
        ]
    )
    clf.fit(X, y)
    return clf


def _eval_mode_corpus_probe(
    model_path: str,
    gold_examples,
    gold_hashes: List[str],
    corpus_dir: str,
    seed: int,
    probe_train: str,
) -> Dict[str, Any]:
    from training_pipeline import InterpretableSubvectorModel, SubvectorTrainer, TrainingDataLoader

    model = InterpretableSubvectorModel.load(model_path)
    trainer = SubvectorTrainer(model=model, output_dir="./models")

    loader = TrainingDataLoader(corpus_dir)
    corpus_examples = loader.load_labeled_pool()

    if gold_hashes:
        corpus_examples = [e for e in corpus_examples if e.id not in set(gold_hashes)]

    train, val, test = loader.create_splits(corpus_examples, seed=seed)

    if probe_train == "train":
        probe_train_examples = train
    elif probe_train == "train+val":
        probe_train_examples = list(train) + list(val)
    elif probe_train == "all":
        probe_train_examples = list(train) + list(val) + list(test)
    else:
        raise ValueError(f"Invalid --probe-train: {probe_train}")

    X_tr, y_tr, train_info = trainer._build_probe_features(probe_train_examples)
    X_g, y_g, gold_info = trainer._build_probe_features(gold_examples)

    clf = _train_probe(X_tr, y_tr)
    pred = clf.predict(X_g)

    return {
        "mode": "corpus-probe",
        "probe_train": probe_train,
        "corpus_dir": corpus_dir,
        "seed": seed,
        "train_info": train_info,
        "gold_info": gold_info,
        "metrics": _compute_metrics(y_g, pred),
    }


def _eval_mode_gold_cv(model_path: str, gold_examples, folds: int, seed: int) -> Dict[str, Any]:
    from sklearn.model_selection import StratifiedKFold
    from training_pipeline import InterpretableSubvectorModel, SubvectorTrainer

    if folds < 2:
        raise ValueError("--cv-folds must be >= 2")

    model = InterpretableSubvectorModel.load(model_path)
    trainer = SubvectorTrainer(model=model, output_dir="./models")

    X, y, gold_info = trainer._build_probe_features(gold_examples)
    if len(y) < folds:
        raise ValueError(f"Gold set too small for {folds}-fold CV (n={len(y)})")
    if len(np.unique(y)) < 2:
        raise ValueError("Gold set needs both classes for evaluation")

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.empty_like(y)

    fold_metrics = []
    for fold_idx, (tr, te) in enumerate(skf.split(X, y), start=1):
        clf = _train_probe(X[tr], y[tr])
        pred = clf.predict(X[te])
        oof[te] = pred
        fold_metrics.append({"fold": fold_idx, **_compute_metrics(y[te], pred)})

    return {
        "mode": "gold-cv",
        "cv_folds": folds,
        "seed": seed,
        "gold_info": gold_info,
        "metrics": _compute_metrics(y, oof),
        "folds": fold_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on a mini-gold labeled file.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model dir (…/model).")
    parser.add_argument("--gold-file", type=str, required=True, help="Path to mini gold labeled JSON (labeled_pool.json).")
    parser.add_argument("--output", type=str, default=None, help="Write results JSON to this path.")

    parser.add_argument(
        "--mode",
        type=str,
        default="corpus-probe",
        choices=["corpus-probe", "gold-cv"],
        help="Evaluation mode: train probe on corpus (default) or cross-validate on gold only.",
    )
    parser.add_argument("--corpus-dir", type=str, default="./corpus", help="Corpus dir containing labeled_pool.json.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (splits / CV).")
    parser.add_argument(
        "--probe-train",
        type=str,
        default="train",
        choices=["train", "train+val", "all"],
        help="Which corpus split(s) to train the probe on (corpus-probe mode).",
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of CV folds (gold-cv mode).")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    gold_examples, gold_raw, gold_hashes = _load_gold_file(args.gold_file)
    if not gold_examples:
        logger.error("No usable gold examples found (need human_label positive/negative and non-empty texts).")
        return 2

    label_dist = Counter([e.label for e in gold_examples])
    logger.info(f"Gold examples: n={len(gold_examples)} dist={dict(label_dist)}")

    model_path = str(Path(args.model_path))
    if args.mode == "corpus-probe":
        result = _eval_mode_corpus_probe(
            model_path=model_path,
            gold_examples=gold_examples,
            gold_hashes=gold_hashes,
            corpus_dir=args.corpus_dir,
            seed=args.seed,
            probe_train=args.probe_train,
        )
    else:
        result = _eval_mode_gold_cv(
            model_path=model_path,
            gold_examples=gold_examples,
            folds=args.cv_folds,
            seed=args.seed,
        )

    out: Dict[str, Any] = {
        "model_path": model_path,
        "gold_file": str(Path(args.gold_file)),
        "gold_label_dist": {str(k): int(v) for k, v in label_dist.items()},
        **result,
    }

    m = out["metrics"]
    print("\n=== MINI-GOLD EVALUATION ===")
    print(f"Mode: {out['mode']}")
    print(f"Model: {out['model_path']}")
    print(f"Gold:  {out['gold_file']} (n={len(gold_examples)})")
    print("")
    print(f"accuracy:          {m['accuracy']:.4f}")
    print(f"balanced_accuracy: {m['balanced_accuracy']:.4f}")
    print(f"f1_macro:          {m['f1_macro']:.4f}")
    print(f"f1_pos:            {m['f1_pos']:.4f}")
    print(f"precision_pos:     {m['precision_pos']:.4f}")
    print(f"recall_pos:        {m['recall_pos']:.4f}")
    print(f"confusion_matrix:  {m['confusion_matrix']}")

    if args.output:
        out_path = Path(args.output)
        _safe_mkdir(out_path)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nSaved: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

