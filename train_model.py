# train_model.py
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

def _cluster_to_int(val):
    try:
        return int(val)
    except Exception:
        s = str(val).replace("_", " ").strip()
        # Expect values like "Cluster 0", "Cluster 1"
        parts = s.split()
        for tok in reversed(parts):
            if tok.isdigit():
                return int(tok)
        raise ValueError(f"Unrecognized cluster label: {val!r}")

from pycaret.classification import setup as csetup_cls, compare_models, finalize_model, save_model, plot_model
from pycaret.clustering import setup as csetup_clu, create_model as create_cluster_model, assign_model as assign_cluster_model, save_model as save_cluster_model

# Optional: matplotlib only used implicitly by PyCaret plot_model
import matplotlib.pyplot as plt  # noqa: F401

SEED = 42
np.random.seed(SEED)

MODELS_DIR = Path("models")
DATA_DIR = Path("data")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Keep your original schema and add one invented feature for Hacktivist signaling
FEATURES = [
    'having_IP_Address', 'URL_Length', 'Shortining_Service',
    'having_At_Symbol', 'double_slash_redirecting', 'Prefix_Suffix',
    'having_Sub_Domain', 'SSLfinal_State', 'URL_of_Anchor', 'Links_in_tags',
    'SFH', 'Abnormal_URL',
    'has_political_keyword'  # NEW: drives Hacktivist profile
]

PROFILE_NAMES = ["State-Sponsored", "Organized Cybercrime", "Hacktivist"]


# ------------------------
# Synthetic Data Generator
# ------------------------
def _choice(vals, p, n):
    return np.random.choice(vals, size=n, p=p)


def generate_synthetic_data(n_per_profile=300, n_benign=600):
    """
    Generate synthetic records for:
      - State-Sponsored (subtle, HTTPS, some deception)
      - Organized Cybercrime (noisy, shorteners, IPs, abnormal structures)
      - Hacktivist (opportunistic, political lexicon)
      - Benign
    Values match your existing {-1, 0, 1} / {0,1} conventions.
    """

    rows = []

    # --- State-Sponsored ---
    n = n_per_profile
    rows.append(pd.DataFrame({
        'having_IP_Address':      _choice([1, -1],           [0.10, 0.90], n),   # rarely uses IP literal
        'URL_Length':             _choice([1, 0, -1],        [0.35, 0.55, 0.10], n),  # moderate/long
        'Shortining_Service':     _choice([1, -1],           [0.10, 0.90], n),   # rarely shorteners
        'having_At_Symbol':       _choice([1, -1],           [0.10, 0.90], n),
        'double_slash_redirecting': _choice([1, -1],         [0.10, 0.90], n),
        'Prefix_Suffix':          _choice([1, -1],           [0.65, 0.35], n),   # uses hyphen deception sometimes
        'having_Sub_Domain':      _choice([1, 0, -1],        [0.45, 0.45, 0.10], n),
        'SSLfinal_State':         _choice([-1, 0, 1],        [0.10, 0.10, 0.80], n),  # mostly HTTPS valid
        'URL_of_Anchor':          _choice([-1, 0, 1],        [0.45, 0.35, 0.20], n),
        'Links_in_tags':          _choice([-1, 0, 1],        [0.40, 0.40, 0.20], n),
        'SFH':                    _choice([-1, 0, 1],        [0.60, 0.30, 0.10], n),
        'Abnormal_URL':           _choice([1, -1],           [0.35, 0.65], n),
        'has_political_keyword':  _choice([1, 0],            [0.10, 0.90], n),
        'label':                  1,
        'profile_truth':          'State-Sponsored'
    }))

    # --- Organized Cybercrime ---
    n = n_per_profile
    rows.append(pd.DataFrame({
        'having_IP_Address':      _choice([1, -1],           [0.55, 0.45], n),   # frequent IP literal
        'URL_Length':             _choice([1, 0, -1],        [0.60, 0.30, 0.10], n),  # often long/noisy
        'Shortining_Service':     _choice([1, -1],           [0.70, 0.30], n),   # heavy shortener usage
        'having_At_Symbol':       _choice([1, -1],           [0.45, 0.55], n),
        'double_slash_redirecting': _choice([1, -1],         [0.45, 0.55], n),
        'Prefix_Suffix':          _choice([1, -1],           [0.65, 0.35], n),
        'having_Sub_Domain':      _choice([1, 0, -1],        [0.60, 0.30, 0.10], n),
        'SSLfinal_State':         _choice([-1, 0, 1],        [0.45, 0.35, 0.20], n),
        'URL_of_Anchor':          _choice([-1, 0, 1],        [0.55, 0.30, 0.15], n),
        'Links_in_tags':          _choice([-1, 0, 1],        [0.55, 0.30, 0.15], n),
        'SFH':                    _choice([-1, 0, 1],        [0.65, 0.25, 0.10], n),
        'Abnormal_URL':           _choice([1, -1],           [0.70, 0.30], n),   # abnormal structure common
        'has_political_keyword':  _choice([1, 0],            [0.05, 0.95], n),
        'label':                  1,
        'profile_truth':          'Organized Cybercrime'
    }))

    # --- Hacktivist ---
    n = n_per_profile
    rows.append(pd.DataFrame({
        'having_IP_Address':      _choice([1, -1],           [0.15, 0.85], n),
        'URL_Length':             _choice([1, 0, -1],        [0.35, 0.45, 0.20], n),
        'Shortining_Service':     _choice([1, -1],           [0.25, 0.75], n),
        'having_At_Symbol':       _choice([1, -1],           [0.30, 0.70], n),
        'double_slash_redirecting': _choice([1, -1],         [0.25, 0.75], n),
        'Prefix_Suffix':          _choice([1, -1],           [0.45, 0.55], n),
        'having_Sub_Domain':      _choice([1, 0, -1],        [0.35, 0.50, 0.15], n),
        'SSLfinal_State':         _choice([-1, 0, 1],        [0.20, 0.25, 0.55], n),
        'URL_of_Anchor':          _choice([-1, 0, 1],        [0.40, 0.30, 0.30], n),
        'Links_in_tags':          _choice([-1, 0, 1],        [0.35, 0.35, 0.30], n),
        'SFH':                    _choice([-1, 0, 1],        [0.50, 0.30, 0.20], n),
        'Abnormal_URL':           _choice([1, -1],           [0.35, 0.65], n),
        'has_political_keyword':  _choice([1, 0],            [0.70, 0.30], n),   # key differentiator
        'label':                  1,
        'profile_truth':          'Hacktivist'
    }))

    # --- Benign ---
    n = n_benign
    rows.append(pd.DataFrame({
        'having_IP_Address':      _choice([1, -1],           [0.05, 0.95], n),
        'URL_Length':             _choice([1, 0, -1],        [0.10, 0.60, 0.30], n),
        'Shortining_Service':     _choice([1, -1],           [0.05, 0.95], n),
        'having_At_Symbol':       _choice([1, -1],           [0.05, 0.95], n),
        'double_slash_redirecting': _choice([1, -1],         [0.05, 0.95], n),
        'Prefix_Suffix':          _choice([1, -1],           [0.10, 0.90], n),
        'having_Sub_Domain':      _choice([1, 0, -1],        [0.10, 0.40, 0.50], n),
        'SSLfinal_State':         _choice([-1, 0, 1],        [0.05, 0.15, 0.80], n),
        'URL_of_Anchor':          _choice([-1, 0, 1],        [0.10, 0.20, 0.70], n),
        'Links_in_tags':          _choice([-1, 0, 1],        [0.10, 0.20, 0.70], n),
        'SFH':                    _choice([-1, 0, 1],        [0.10, 0.10, 0.80], n),
        'Abnormal_URL':           _choice([1, -1],           [0.10, 0.90], n),
        'has_political_keyword':  _choice([1, 0],            [0.00, 1.00], n),
        'label':                  0,
        'profile_truth':          'Benign'
    }))

    df = pd.concat(rows, ignore_index=True)
    # Shuffle
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Save a copy for inspection
    df.to_csv(DATA_DIR / "phishing_synthetic.csv", index=False)
    return df


# ------------------------
# Training: Classifier
# ------------------------
def train_classifier(df: pd.DataFrame):
    print("Initializing PyCaret Classification setup...")
    _ = csetup_cls(
        data=df[FEATURES + ['label']],
        target='label',
        session_id=SEED,
        verbose=False,
        fold=3,   # faster CV while developing
    )
    print("Comparing models...")
    # Keep it fast during development; add 'lightgbm' later if you like
    best_model = compare_models(n_select=1, include=['rf', 'et'])
    print("Finalizing model...")
    final_model = finalize_model(best_model)

    # Feature importance plot (PyCaret saves in CWD)
    print("Saving feature importance plot...")
    plot_model(final_model, plot='feature', save=True)
    src = Path("Feature Importance.png")
    dst = MODELS_DIR / "feature_importance.png"
    if src.exists():
        try:
            src.replace(dst)
        except Exception:
            os.rename(str(src), str(dst))

    print("Saving classifier model...")
    save_model(final_model, str(MODELS_DIR / 'phishing_url_detector'))
    return final_model


# ------------------------
# Training: Clusterer (Attribution)
# ------------------------
def _map_clusters_to_profiles(assigned_df: pd.DataFrame):
    """
    Heuristic mapping based on cluster means:
      - Cluster with highest mean 'has_political_keyword' -> Hacktivist
      - Of the remaining, cluster with highest 'organized score' -> Organized Cybercrime
      - Remaining -> State-Sponsored
    """
    means = assigned_df.groupby("Cluster")[FEATURES].mean()

    # 1) Hacktivist
    hack_cluster = means['has_political_keyword'].idxmax()

    # 2) Organized score: shorteners + IPs + long URLs + abnormal + subdomains + at + redirect + prefix_suffix
    organized_score = (
        means['Shortining_Service']*1.0 +
        ((means['having_IP_Address'] + 1)/2)*1.0 +  # convert {-1,1}ish to 0..1
        ((means['URL_Length'] + 1)/2)*0.8 +
        ((means['Abnormal_URL'] + 1)/2)*1.0 +
        ((means['having_Sub_Domain'] + 1)/2)*0.6 +
        ((means['having_At_Symbol'] + 1)/2)*0.4 +
        ((means['double_slash_redirecting'] + 1)/2)*0.4 +
        ((means['Prefix_Suffix'] + 1)/2)*0.6
    )
    organized_cluster = organized_score.drop(hack_cluster).idxmax()

    # 3) State-Sponsored: the one left
    remaining = set(means.index) - {hack_cluster, organized_cluster}
    state_cluster = remaining.pop()

    mapping = {
        int(state_cluster): "State-Sponsored",
        int(organized_cluster): "Organized Cybercrime",
        int(hack_cluster): "Hacktivist"
    }
    return mapping, means.reset_index()


def train_clusterer(df: pd.DataFrame):
    df_mal = df[df['label'] == 1].copy()

    print("Initializing PyCaret Clustering setup...")
    _ = csetup_clu(
        data=df_mal[FEATURES],   # features-only (label dropped)
        session_id=SEED,
        verbose=False,
        normalize=True
    )

    print("Training KMeans (k=3) for attribution...")
    clu = create_cluster_model("kmeans", num_clusters=3)

    print("Assigning clusters to training data...")
    assigned = assign_cluster_model(clu)  # returns a DF with a 'Cluster' column
    assigned_df = df_mal.reset_index(drop=True).copy()
    # Normalize labels like "Cluster 1" → 1
    assigned_df["Cluster"] = assigned["Cluster"].apply(_cluster_to_int)

    # Build profile mapping + per-cluster means for explanations
    mapping, means = _map_clusters_to_profiles(assigned_df)

    print("Saving clustering model and artifacts...")
    # Save under the name the rubric calls for…
    save_cluster_model(clu, str(MODELS_DIR / "threat_actor_profiler"))
    # …and keep a backward-compatible alias your app already knows
    save_cluster_model(clu, str(MODELS_DIR / "threat_cluster"))

    # Per-cluster feature means (for rationale in the UI)
    means_out = {
        str(int(row["Cluster"])): {f: float(row[f]) for f in FEATURES}
        for _, row in means.iterrows()
    }
    with open(MODELS_DIR / "cluster_feature_means.json", "w") as f:
        json.dump(means_out, f, indent=2)

    # Cluster → Profile mapping
    with open(MODELS_DIR / "cluster_profile_mapping.json", "w") as f:
        json.dump({str(k): v for k, v in mapping.items()}, f, indent=2)

    # Persist features used by both models
    with open(MODELS_DIR / "features.json", "w") as f:
        json.dump(FEATURES, f, indent=2)

    print("Cluster → Profile mapping:")
    print(json.dumps(mapping, indent=2))
    return clu, mapping



# ------------------------
# Entry point
# ------------------------
def train():
    model_path = MODELS_DIR / 'phishing_url_detector.pkl'
    if model_path.exists():
        print("Classifier already exists. Skipping classifier training.")
    df = generate_synthetic_data()

    # Always (re)train classifier if missing
    if not model_path.exists():
        _ = train_classifier(df)
    else:
        # Still refresh the training CSV for reproducibility
        df.to_csv(DATA_DIR / "phishing_synthetic.csv", index=False)

    # (Re)train clusterer/artifacts every time to keep mapping consistent with fresh data
    _ = train_clusterer(df)
    print("✔ Training complete.")


if __name__ == "__main__":
    train()
