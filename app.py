# app.py
import os
import re
import json
import math
import traceback
import pandas as pd
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

# PyCaret 3.x
from pycaret.classification import load_model as load_model_cls, predict_model as predict_cls
from pycaret.clustering import load_model as load_model_clu, predict_model as predict_clu

def _cluster_to_int(val):
    try:
        return int(val)
    except Exception:
        s = str(val).replace("_", " ").strip()
        # pull the last numeric token if present (e.g., "Cluster 1" -> 1)
        for tok in reversed(s.split()):
            if tok.isdigit():
                return int(tok)
        # fallback
        return 0

MODELS_DIR = Path("models")

# Accept either training basename
_CLF_CANDIDATES = ["phish_clf", "phishing_url_detector"]

def _pick_clf_base():
    for base in _CLF_CANDIDATES:
        if (MODELS_DIR / f"{base}.pkl").exists():
            return MODELS_DIR / base
    # fallback to first (so UI can show missing file path cleanly)
    return MODELS_DIR / _CLF_CANDIDATES[0]

CLF_PATH = _pick_clf_base()
CLU_PATH = MODELS_DIR / "threat_cluster"
MAP_PATH = MODELS_DIR / "cluster_profile_mapping.json"
MEANS_PATH = MODELS_DIR / "cluster_feature_means.json"
FEAT_PATH = MODELS_DIR / "features.json"

st.set_page_config(page_title="Mini‑SOAR: Phishing + Attribution", page_icon="🛡️", layout="centered")

st.title("🛡️ Cognitive SOAR: From Prediction to Attribution")
st.caption("URL phishing detection + threat actor attribution (prototype)")

# ---------- Lightweight URL feature extraction (keeps dependencies minimal)
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "buff.ly",
    "ow.ly", "bit.do", "cutt.ly", "rebrand.ly", "shorturl.at"
}
SUSPICIOUS_TLDS = {"zip", "top", "work", "xyz", "click", "country", "gq", "ml", "tk", "cf"}
POLITICAL_KEYWORDS = {
    "vote","election","protest","whistleblower","leak","freedom","wikileaks",
    "activist","privacy","censorship","petition","palestine","israel","ukraine","assange"
}
IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def extract_training_features(url: str, features_expected) -> pd.DataFrame:
    # ensure scheme for parsing
    raw = url
    if not (raw.startswith("http://") or raw.startswith("https://")):
        raw = "http://" + raw

    p = urlparse(raw)
    host = p.hostname or ""
    scheme = p.scheme.lower()
    pathq = (p.path or "") + (("?" + p.query) if p.query else "")

    parts = host.split(".") if host else []
    tld = parts[-1].lower() if parts else ""
    subdomain_count = max(len(parts) - 2, 0)

    SHORTENERS = {
        "bit.ly","tinyurl.com","t.co","goo.gl","is.gd","buff.ly",
        "ow.ly","bit.do","cutt.ly","rebrand.ly","shorturl.at"
    }
    SUSPICIOUS_TLDS = {"zip","top","work","xyz","click","country","gq","ml","tk","cf"}
    IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
    POLITICAL_KEYWORDS = {
        "vote","election","protest","whistleblower","leak","freedom","wikileaks",
        "activist","privacy","censorship","petition","palestine","israel","ukraine","assange"
    }

    url_no_scheme = raw.split("://", 1)[-1]
    digits = sum(ch.isdigit() for ch in url_no_scheme)
    length = max(len(url_no_scheme), 1)
    digit_ratio = digits / length

    has_ip = 1 if IPV4_RE.match(host or "") else 0
    is_shortener = 1 if host in SHORTENERS else 0
    prefix_suffix = 1 if "-" in host else 0
    has_at = 1 if "@" in url_no_scheme else 0
    double_slash = 1 if "//" in (url_no_scheme.split("/",1)[-1] if "/" in url_no_scheme else "") else 0
    has_political = 1 if any(k in (host + pathq).lower() for k in POLITICAL_KEYWORDS) else 0
    suspicious_tld = 1 if tld in SUSPICIOUS_TLDS else 0

    # Map to training feature space / value ranges
    def url_len_bucket(n):
        # classic buckets: <=54:-1, 55-75:0, >75:1
        if n <= 54: return -1
        if n <= 75: return 0
        return 1

    def subdomain_bucket(n):
        # 0 -> -1, 1 -> 0, >=2 -> 1
        if n == 0: return -1
        if n == 1: return 0
        return 1

    row = {
        'having_IP_Address':      1 if has_ip else -1,
        'URL_Length':             url_len_bucket(length),
        'Shortining_Service':     1 if is_shortener else -1,
        'having_At_Symbol':       1 if has_at else -1,
        'double_slash_redirecting': 1 if double_slash else -1,
        'Prefix_Suffix':          1 if prefix_suffix else -1,
        'having_Sub_Domain':      subdomain_bucket(subdomain_count),
        'SSLfinal_State':         1 if scheme == "https" else -1,   # no cert check available here
        'URL_of_Anchor':          0,  # unknown from URL alone → neutral
        'Links_in_tags':          0,  # neutral
        'SFH':                    0,  # neutral
        'Abnormal_URL':           1 if (has_ip or suspicious_tld or digit_ratio > 0.30) else -1,
        'has_political_keyword':  1 if has_political else 0,
    }

    # Ensure exact column order expected by the trained pipeline
    aligned = {col: row.get(col, 0) for col in features_expected}
    return pd.DataFrame([aligned])


def load_artifacts():
    missing = []
    if not (CLF_PATH.with_suffix(".pkl")).exists():
        missing.append(str(CLF_PATH))
    if not (CLU_PATH.with_suffix(".pkl")).exists():
        missing.append(str(CLU_PATH))
    if not MAP_PATH.exists():
        missing.append(str(MAP_PATH))
    if not MEANS_PATH.exists():
        missing.append(str(MEANS_PATH))
    if not FEAT_PATH.exists():
        missing.append(str(FEAT_PATH))

    if missing:
        st.error(
            "Models or artifacts not found. "
            "Please run `python train_model.py` (or `make up` to trigger training in the container)."
        )
        st.code("\n".join(missing))
        st.stop()

    clf = load_model_cls(CLF_PATH)
    clu = load_model_clu(CLU_PATH)

    with open(MAP_PATH) as f:
        cluster_map = {int(k): v for k, v in json.load(f).items()}
    with open(MEANS_PATH) as f:
        cluster_means = {int(k): v for k, v in json.load(f).items()}
    with open(FEAT_PATH) as f:
        features = json.load(f)

    return clf, clu, cluster_map, cluster_means, features


clf, clu, cluster_map, cluster_means, FEATURES = load_artifacts()

# ---------- UI
url = st.text_input("Enter a URL to analyze", placeholder="e.g., https://secure-login-paypa1.com/verify")
analyze = st.button("Analyze")

if analyze:
    try:
        X = extract_training_features(url, FEATURES)
        st.subheader("Feature Snapshot (training schema)")
        st.dataframe(X)

        # Prediction (malicious vs benign)
        pred = predict_cls(clf, data=X.copy())
        # PyCaret adds 'prediction_label' (0/1) and 'prediction_score' (prob)
        yhat = int(pred["prediction_label"].iloc[0])
        score = float(pred["prediction_score"].iloc[0])

        if yhat == 1:
            st.success(f"Prediction: **Malicious** (score={score:.3f})")

            # Attribution via clustering
            clu_pred = predict_clu(clu, data=X.copy())
            # PyCaret returns 'Cluster' column
            raw_label = clu_pred["Cluster"].iloc[0]
            cluster_id = _cluster_to_int(raw_label)
            profile = cluster_map.get(cluster_id, "Unknown")

            st.subheader("Threat Attribution")
            st.info(f"Likely profile: **{profile}**  (cluster {cluster_id})")

            # lightweight rationale: show top 3 signals vs that cluster's means
            means = cluster_means.get(cluster_id, {})
            diffs = []
            for f in FEATURES:
                # positive weight for features that the profile tends to have high values for
                # compute standardized difference where possible
                try:
                    cluster_mean = float(means.get(f, 0.0))
                    value = float(X.iloc[0][f])
                    diffs.append((f, value - cluster_mean))
                except Exception:
                    pass
            # Sort by absolute difference descending
            diffs.sort(key=lambda x: abs(x[1]), reverse=True)
            top = [f"- **{k}** = {X.iloc[0][k]} (cluster mean {means.get(k, 0):.3f})" for k, _ in diffs[:3]]
            st.markdown("**Why this attribution (top signals):**")
            st.markdown("\n".join(top))

        else:
            st.info(f"Prediction: **Benign** (score={score:.3f})")
            st.caption("Attribution is only performed for malicious predictions.")

    except Exception as e:
        st.error("Unexpected error during analysis.")
        st.exception(e)
        st.text(traceback.format_exc())

st.divider()
st.caption("Prototype for coursework: clustering-based attribution runs only on feature heuristics and synthetic training data.")
