from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_FILE = MODELS_DIR / "model.joblib"

TARGET = "account_type"

# Boolean-like columns that need casting
BOOL_COLS = ["default_profile", "default_profile_image", "geo_enabled", "verified"]

# All candidate features (raw + engineered) — the selector will rank them
CANDIDATE_FEATURES = [
    "favourites_count",
    "followers_count",
    "friends_count",
    "statuses_count",
    "average_tweets_per_day",
    "account_age_days",
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "verified",
    # engineered
    "popularity",
    "tweet_rate",
    "follower_friend_ratio",
    "has_description",
    "has_location",
]

# How many top features to keep (set to None to keep all)
TOP_K_FEATURES = 12


# ── Preprocessing ──────────────────────────────────────────────────────────────

def load_and_preprocess(path: Path) -> pd.DataFrame:
    """Load CSV and return a clean DataFrame ready for feature engineering."""
    df = pd.read_csv(path, low_memory=False)

    # Drop unnamed index column if present
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        df.drop(columns=unnamed, inplace=True)

    # Convert boolean-like columns to int
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0).astype(int)

    # Drop rows without a target label
    df = df[df[TARGET].isin(["human", "bot"])].copy()

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that improve discrimination."""
    df = df.copy()

    # Popularity: log of (followers + friends + 1)
    df["popularity"] = np.log1p(df["followers_count"] + df["friends_count"])

    # Tweet rate: statuses / account age (avoid div-by-zero)
    df["tweet_rate"] = df["statuses_count"] / (df["account_age_days"].clip(lower=1))

    # Follower-to-friend ratio
    df["follower_friend_ratio"] = df["followers_count"] / (df["friends_count"] + 1)

    # Binary flags from text fields
    df["has_description"] = df["description"].notna().astype(int)
    df["has_location"] = (
        df["location"].notna() & (df["location"].str.strip().str.lower() != "unknown")
    ).astype(int)

    return df


# ── Training ───────────────────────────────────────────────────────────────────

def train(verbose: bool = True) -> dict:
    """
    Full training pipeline with ML-based feature selection.

    Returns a dict with keys:
      model, scaler, selector, features, selected_features,
      accuracy, roc_auc, report, confusion, label_map,
      cv_mean, cv_std, feature_scores
    """
    if verbose:
        print("=" * 60)
        print("  X / Twitter Bot Detection — Model Training")
        print("=" * 60)

    # 1. Load & preprocess
    if verbose:
        print(f"\n[1/6] Loading dataset from:\n      {DATA_PATH}")
    df = load_and_preprocess(DATA_PATH)
    if verbose:
        print(f"      Rows loaded : {len(df):,}")
        print(f"      Class dist  : {df[TARGET].value_counts().to_dict()}")

    # 2. Feature engineering
    if verbose:
        print("\n[2/6] Engineering features …")
    df = engineer_features(df)

    # Keep only the candidate columns that exist
    available = [f for f in CANDIDATE_FEATURES if f in df.columns]
    X = df[available].fillna(0).values
    le = LabelEncoder().fit(df[TARGET])
    y = le.transform(df[TARGET])   # bot=0, human=1 (alphabetical)
    label_map = dict(zip(le.classes_, le.transform(le.classes_)))
    if verbose:
        print(f"      Label map       : {label_map}")
        print(f"      Candidate feats : {len(available)}")

    # 3. ML-based feature selection (mutual information)
    if verbose:
        print("\n[3/6] Feature selection (mutual_info_classif) …")
    k = min(TOP_K_FEATURES or len(available), len(available))
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_selected = selector.fit_transform(X, y)

    # Build the selected feature list
    mask = selector.get_support()
    selected_features = [f for f, m in zip(available, mask) if m]

    # Build a score table for reporting
    scores = selector.scores_
    score_table = sorted(
        zip(available, scores), key=lambda t: t[1], reverse=True
    )
    if verbose:
        print(f"      Selecting top {k} of {len(available)} features")
        print(f"\n      {'Feature':<30s} {'MI Score':>10s}  Selected")
        print(f"      {'─' * 30} {'─' * 10}  {'─' * 8}")
        for feat, sc in score_table:
            sel = "  ✓" if feat in selected_features else ""
            print(f"      {feat:<30s} {sc:10.4f}{sel}")
        print(f"\n      Selected features: {selected_features}")

    # 4. Train / test split
    if verbose:
        print("\n[4/6] Splitting train/test (80/20, stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5. Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 6. Fit Random Forest
    if verbose:
        print("\n[5/6] Fitting RandomForestClassifier …")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    # 7. Evaluate
    if verbose:
        print("\n[6/6] Evaluating …")
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    cm = confusion_matrix(y_test, y_pred)

    if verbose:
        print(f"\n  Accuracy : {acc:.4f}")
        print(f"  ROC-AUC  : {roc:.4f}")
        print(f"\n  Classification Report:\n{report}")
        print(f"  Confusion Matrix:\n{cm}")

    # 5-fold cross-validation score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, scaler.transform(X_selected), y, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    if verbose:
        print(f"\n  5-fold CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importance (of the selected features)
    if verbose:
        fi = pd.Series(model.feature_importances_, index=selected_features).sort_values(ascending=False)
        print("\n  Feature Importances (selected):")
        print(fi.to_string())

    return {
        "model": model,
        "scaler": scaler,
        "selector": selector,
        "all_candidate_features": available,
        "selected_features": selected_features,
        "label_map": label_map,
        "accuracy": acc,
        "roc_auc": roc,
        "report": report,
        "confusion": cm,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "feature_scores": dict(score_table),
    }


# ── Save / Load helpers ────────────────────────────────────────────────────────

def save_artifacts(result: dict) -> None:
    """Persist everything into a single file under models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model":                  result["model"],
        "scaler":                 result["scaler"],
        "selector":               result["selector"],
        "all_candidate_features": result["all_candidate_features"],
        "selected_features":      result["selected_features"],
        "label_map":              result["label_map"],
        "accuracy":               result["accuracy"],
        "roc_auc":                result["roc_auc"],
        "cv_mean":                result["cv_mean"],
        "cv_std":                 result["cv_std"],
        "feature_scores":         result["feature_scores"],
    }
    joblib.dump(bundle, MODEL_FILE)
    print(f"\n  ✓ Bundle → {MODEL_FILE}  ({MODEL_FILE.stat().st_size / 1_048_576:.1f} MB)")


def load_artifacts() -> dict:
    """
    Load and return the full bundle dict.
    Raises FileNotFoundError if the model hasn't been trained yet.
    """
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}\n"
            "Run  uv run model.py  first to train and save the model."
        )
    return joblib.load(MODEL_FILE)


def predict_single(account: dict) -> dict:
    """
    Predict bot/human for a single account dict.

    The dict should contain raw account fields (followers_count, etc.).
    Engineered features are derived automatically. Returns:
      {
        "label":       "bot" | "human",
        "confidence":  float (0-1, probability of predicted class),
        "bot_prob":    float,
        "human_prob":  float,
      }
    """
    bundle = load_artifacts()
    model             = bundle["model"]
    scaler            = bundle["scaler"]
    selector          = bundle["selector"]
    all_features      = bundle["all_candidate_features"]
    selected_features = bundle["selected_features"]
    label_map         = bundle["label_map"]
    inv_map = {v: k for k, v in label_map.items()}

    # ── Build full candidate feature vector ────────────────────────────────
    row = dict.fromkeys(all_features, 0.0)

    # Copy raw numeric fields
    for f in all_features:
        if f in account:
            try:
                row[f] = float(account[f])
            except (ValueError, TypeError):
                pass

    # Derive engineered features from raw inputs
    followers = float(account.get("followers_count", 0))
    friends   = float(account.get("friends_count", 0))
    statuses  = float(account.get("statuses_count", 0))
    age_days  = max(float(account.get("account_age_days", 1)), 1)

    if "popularity" in all_features:
        row["popularity"] = float(np.log1p(followers + friends))
    if "tweet_rate" in all_features:
        row["tweet_rate"] = statuses / age_days
    if "follower_friend_ratio" in all_features:
        row["follower_friend_ratio"] = followers / (friends + 1)
    if "has_description" in all_features:
        row["has_description"] = 1 if account.get("description", "").strip() else 0
    if "has_location" in all_features:
        loc = account.get("location", "")
        row["has_location"] = 1 if loc.strip() and loc.lower() != "unknown" else 0

    # Build array in the same column order used during training, then select
    X_all = np.array([[row[f] for f in all_features]])
    X_sel = selector.transform(X_all)
    X_s = scaler.transform(X_sel)

    pred_idx = int(model.predict(X_s)[0])
    proba = model.predict_proba(X_s)[0]

    bot_idx   = label_map.get("bot", 0)
    human_idx = label_map.get("human", 1)

    return {
        "label":      inv_map[pred_idx],
        "confidence": float(proba[pred_idx]),
        "bot_prob":   float(proba[bot_idx]),
        "human_prob": float(proba[human_idx]),
    }


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = train(verbose=True)
    print("\nSaving artifacts …")
    save_artifacts(result)
