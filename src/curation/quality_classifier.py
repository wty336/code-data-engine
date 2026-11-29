from __future__ import annotations

import ast
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import KFold

from src.common.schemas import CodeSample
from src.curation.cleaning_funnel import effective_code_lines

TEACHER_SYSTEM_PROMPT = (
    "You are a strict LLM post-training code data curator. "
    "Score the given Python instruction-response pair from 0 to 5 on: "
    "(1) problem clarity, (2) algorithmic/engineering educational value, "
    "(3) code correctness & cleanliness, (4) absence of fluff/errors. "
    'Respond ONLY with JSON: {"score": <int 0-5>, "reason": "<brief 1 sentence>"}.'
)


@dataclass
class ClassifierConfig:
    min_predicted_score: float = 2.5
    drop_bottom_quantile: float = 0.30
    cv_folds: int = 5
    high_quality_cutoff: float = 3.0
    tfidf_max_features: int = 3000
    tfidf_svd_components: int = 24


@dataclass
class ClassifierFilterResult:
    kept: list[CodeSample]
    dropped: list[CodeSample]
    cv_metrics: dict[str, Any]
    threshold_used: float


def stratified_sample_by_source(samples: list[CodeSample], n: int, seed: int = 42) -> list[CodeSample]:
    if n >= len(samples):
        return list(samples)
    rng = random.Random(seed)
    by_src: dict[str, list[CodeSample]] = defaultdict(list)
    for s in samples:
        by_src[s.source].append(s)

    total = len(samples)
    picked: list[CodeSample] = []
    remaining: list[CodeSample] = []
    for src in sorted(by_src.keys()):
        group = list(by_src[src])
        rng.shuffle(group)
        quota = max(1, round(n * (len(group) / total)))
        quota = min(quota, len(group))
        picked.extend(group[:quota])
        remaining.extend(group[quota:])

    if len(picked) > n:
        rng.shuffle(picked)
        picked = picked[:n]
    elif len(picked) < n:
        rng.shuffle(remaining)
        picked.extend(remaining[: n - len(picked)])
    return picked


def parse_teacher_score(raw_text: str | None) -> float | None:
    if not raw_text:
        return None
    m = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not m:
        return None
    try:
        val = float(json.loads(m.group(0))["score"])
        return max(0.0, min(5.0, val))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def extract_ast_features(code: str) -> np.ndarray:
    lines = code.splitlines()
    n_lines = max(len(lines), 1)
    comment_ratio = sum(1 for ln in lines if ln.strip().startswith("#")) / n_lines
    try:
        tree = ast.parse(code)
        n_nodes = sum(1 for _ in ast.walk(tree))
        n_branches = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.If, ast.For, ast.While, ast.Try, ast.With)))
        n_funcs = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    except SyntaxError:
        n_nodes, n_branches, n_funcs = 0, 0, 0
    return np.asarray([np.log1p(n_nodes), np.log1p(n_branches), float(n_funcs), comment_ratio, np.log1p(n_lines)], dtype=np.float32)


def extract_code_quality_features(sample: CodeSample) -> np.ndarray:
    """Extract 19 source-agnostic code & response structural quality features."""
    code = sample.extracted_code
    lines = code.splitlines()
    n_lines = max(len(lines), 1)
    eff_lines = effective_code_lines(code)
    comment_ratio = sum(1 for ln in lines if ln.strip().startswith("#")) / n_lines
    avg_line_len = float(np.mean([len(ln) for ln in lines])) if lines else 0.0
    expl_len = max(0, len(sample.response) - len(code))
    code_ratio = len(code) / max(len(sample.response), 1)

    try:
        tree = ast.parse(code)
        nodes = list(ast.walk(tree))
        n_nodes = len(nodes)
        n_branches = sum(1 for n in nodes if isinstance(n, (ast.If, ast.For, ast.While, ast.Try, ast.With)))
        n_funcs = sum(1 for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
        n_classes = sum(1 for n in nodes if isinstance(n, ast.ClassDef))
        n_imports = sum(1 for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)))
        n_try_raise = sum(1 for n in nodes if isinstance(n, (ast.Try, ast.Raise)))
        n_comp = sum(1 for n in nodes if isinstance(n, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)))
        has_doc = float(
            any(ast.get_docstring(n) for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)))
        )
        n_ann = sum(1 for n in nodes if isinstance(n, ast.arg) and n.annotation is not None) + sum(
            1 for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns is not None
        )
    except SyntaxError:
        n_nodes = n_branches = n_funcs = n_classes = n_imports = n_try_raise = n_comp = n_ann = 0
        has_doc = 0.0

    return np.asarray(
        [
            np.log1p(n_nodes),
            np.log1p(n_branches),
            float(n_funcs),
            float(n_classes),
            float(n_imports),
            float(n_try_raise),
            float(n_comp),
            has_doc,
            np.log1p(n_ann),
            comment_ratio,
            np.log1p(n_lines),
            np.log1p(eff_lines),
            np.log1p(avg_line_len),
            np.log1p(expl_len),
            code_ratio,
            np.log1p(sample.prompt_tokens),
            np.log1p(sample.response_tokens),
            np.log1p(len(sample.instruction)),
            np.log1p(len(code)),
        ],
        dtype=np.float32,
    )


def build_feature_matrix(samples: list[CodeSample], embeddings: dict[str, np.ndarray]) -> np.ndarray:
    emb_mat = np.vstack([embeddings[s.id] for s in samples]).astype(np.float32)
    rich_feats = np.vstack([extract_code_quality_features(s) for s in samples]).astype(np.float32)
    return np.hstack([emb_mat, rich_feats])


def _build_fold_tfidf_svd(
    train_texts: list[str],
    val_texts: list[str],
    max_features: int,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit TF-IDF + TruncatedSVD strictly on train_texts to guarantee zero fold leakage."""
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
    try:
        tr_sp = vec.fit_transform(train_texts)
        va_sp = vec.transform(val_texts)
    except ValueError:
        return np.zeros((len(train_texts), 0), dtype=np.float32), np.zeros((len(val_texts), 0), dtype=np.float32)

    max_k = min(n_components, tr_sp.shape[0] - 1, tr_sp.shape[1] - 1)
    if max_k < 2:
        return np.zeros((len(train_texts), 0), dtype=np.float32), np.zeros((len(val_texts), 0), dtype=np.float32)

    svd = TruncatedSVD(n_components=max_k, random_state=42)
    tr_dense = svd.fit_transform(tr_sp).astype(np.float32)
    va_dense = svd.transform(va_sp).astype(np.float32)
    return tr_dense, va_dense


def _fit_predict_backend(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    train_texts: list[str] | None = None,
    val_texts: list[str] | None = None,
    tfidf_max_features: int = 3000,
    tfidf_svd_components: int = 24,
) -> np.ndarray:
    if train_texts is not None and val_texts is not None and len(y_train) >= 100:
        tr_svd, va_svd = _build_fold_tfidf_svd(train_texts, val_texts, tfidf_max_features, tfidf_svd_components)
        if tr_svd.shape[1] > 0:
            X_train = np.hstack([X_train, tr_svd])
            X_val = np.hstack([X_val, va_svd])

    if len(y_train) >= 100:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            colsample_bytree=0.25,
            subsample=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        return np.clip(model.predict(X_val), 0.0, 5.0)
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return np.clip(model.predict(X_val), 0.0, 5.0)


def train_and_filter_quality(
    samples: list[CodeSample],
    embeddings: dict[str, np.ndarray],
    teacher_scores: dict[str, float],
    config: ClassifierConfig,
) -> ClassifierFilterResult:
    X_all = build_feature_matrix(samples, embeddings)
    texts_all = [f"{s.instruction}\n{s.extracted_code}" for s in samples]
    labeled_idx = [i for i, s in enumerate(samples) if s.id in teacher_scores]
    unlabeled_idx = [i for i, s in enumerate(samples) if s.id not in teacher_scores]

    X_lab = X_all[labeled_idx]
    texts_lab = [texts_all[i] for i in labeled_idx]
    y_lab = np.asarray([teacher_scores[samples[i].id] for i in labeled_idx], dtype=np.float32)

    kf = KFold(n_splits=min(config.cv_folds, len(labeled_idx)), shuffle=True, random_state=42)
    oof_preds = np.zeros_like(y_lab)
    for tr_idx, va_idx in kf.split(X_lab):
        oof_preds[va_idx] = _fit_predict_backend(
            X_lab[tr_idx],
            y_lab[tr_idx],
            X_lab[va_idx],
            train_texts=[texts_lab[i] for i in tr_idx],
            val_texts=[texts_lab[i] for i in va_idx],
            tfidf_max_features=config.tfidf_max_features,
            tfidf_svd_components=config.tfidf_svd_components,
        )

    rho, _ = spearmanr(y_lab, oof_preds)
    mae = float(mean_absolute_error(y_lab, oof_preds))
    f1 = float(f1_score(y_lab >= config.high_quality_cutoff, oof_preds >= config.high_quality_cutoff, zero_division=0))

    # Zero in-sample leakage: labeled samples get OOF predictions; only unlabeled samples get full-fit predictions
    all_preds = np.zeros(len(samples), dtype=np.float32)
    for local_i, global_i in enumerate(labeled_idx):
        all_preds[global_i] = oof_preds[local_i]
        samples[global_i].meta["quality_score_source"] = "oof"

    if unlabeled_idx:
        unlab_preds = _fit_predict_backend(
            X_lab,
            y_lab,
            X_all[unlabeled_idx],
            train_texts=texts_lab,
            val_texts=[texts_all[i] for i in unlabeled_idx],
            tfidf_max_features=config.tfidf_max_features,
            tfidf_svd_components=config.tfidf_svd_components,
        )
        for local_i, global_i in enumerate(unlabeled_idx):
            all_preds[global_i] = unlab_preds[local_i]
            samples[global_i].meta["quality_score_source"] = "full_fit"

    q_thresh = float(np.quantile(all_preds, config.drop_bottom_quantile))
    threshold = max(config.min_predicted_score, q_thresh)

    kept, dropped = [], []
    for s, pred in zip(samples, all_preds):
        s.quality_score = round(float(pred), 4)
        if s.quality_score >= threshold:
            kept.append(s)
        else:
            dropped.append(s)

    cv_metrics = {
        "labeled_count": len(labeled_idx),
        "unlabeled_count": len(unlabeled_idx),
        "backend": "LightGBM+TFIDF_SVD" if len(labeled_idx) >= 100 else "Ridge",
        "spearman": round(float(rho) if not np.isnan(rho) else 0.0, 4),
        "expected_real_spearman_range": "0.45~0.65 (discrete 0-5 teacher labels)",
        "mae": round(mae, 4),
        "binary_f1": round(f1, 4),
        "threshold_used": round(threshold, 4),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
    }
    return ClassifierFilterResult(kept=kept, dropped=dropped, cv_metrics=cv_metrics, threshold_used=threshold)
