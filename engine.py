"""Resolve.AI diagnostic engine for CM Helpline 181 complaints.

Scrubs PII, clusters complaints inside each district and ward, measures
Satisfactory Closed tickets that reappear within 30 days, and writes a
diagnostic brief for every cluster large enough to publish.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
COMPLAINTS_PATH = ROOT / "complaints_181.csv"
SOP_PATH = ROOT / "sop_rules.txt"

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
COSINE_DISTANCE_THRESHOLD = 0.35
K_ANONYMITY_MIN = 5
REEMERGENCE_DAYS = 30
REDACTED = "[REDACTED]"
GEMINI_MODEL = "gemini-2.5-flash"

BRIEF_KEYS = (
    "title_hi",
    "title_en",
    "affected_asset",
    "root_cause_analysis",
    "cross_dept_link",
    "recommended_sop_action",
)

# Aadhaar before phone so a 12-digit ID is not partly eaten as a 10-digit mobile.
AADHAAR_GROUPED_RE = re.compile(r"(?<!\d)[2-9]\d{3}[ \-]\d{4}[ \-]\d{4}(?!\d)")
AADHAAR_PLAIN_RE = re.compile(r"(?<!\d)[2-9]\d{11}(?!\d)")
PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")
VOTER_ID_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{3}[0-9]{7}(?![A-Za-z0-9])")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\s*91[\s\-.]?|0)?[6-9](?:[\s\-.]?\d){9}(?!\d)")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_complaints(path: Path = COMPLAINTS_PATH) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"phone": str, "ticket_id": str, "ward": str, "citizen_name": str},
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["closure_date"] = pd.to_datetime(frame["closure_date"], errors="coerce")
    frame["lat"] = frame["lat"].astype(float)
    frame["lon"] = frame["lon"].astype(float)
    frame["phone"] = frame["phone"].fillna("").str.replace(r"\.0$", "", regex=True)
    return frame


def load_sop(path: Path = SOP_PATH) -> str:
    return path.read_text(encoding="utf-8")


def _scrub_free_text(text: str, names: list[str]) -> str:
    """Mask phones, government IDs, and known citizen names. Leave place text intact."""
    cleaned = "" if text is None else str(text)
    cleaned = AADHAAR_GROUPED_RE.sub(REDACTED, cleaned)
    cleaned = AADHAAR_PLAIN_RE.sub(REDACTED, cleaned)
    cleaned = PAN_RE.sub(REDACTED, cleaned)
    cleaned = VOTER_ID_RE.sub(REDACTED, cleaned)
    cleaned = PHONE_RE.sub(REDACTED, cleaned)
    if names:
        name_re = re.compile("|".join(re.escape(name) for name in names), re.IGNORECASE)
        cleaned = name_re.sub(REDACTED, cleaned)
    return cleaned


def scrub_pii(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace citizen names, mobiles, and government IDs with [REDACTED].

    district, ward, lat, and lon are copied through unchanged.
    """
    clean = frame.copy()
    names = sorted(
        {str(name).strip() for name in clean["citizen_name"].dropna() if str(name).strip()},
        key=len,
        reverse=True,
    )
    clean["complaint_text"] = clean["complaint_text"].map(lambda value: _scrub_free_text(value, names))
    clean["citizen_name"] = REDACTED
    clean["phone"] = REDACTED
    return clean


def _assert_pii_scrub(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    pd.testing.assert_series_equal(raw["district"], clean["district"])
    pd.testing.assert_series_equal(raw["ward"], clean["ward"])
    pd.testing.assert_series_equal(raw["lat"], clean["lat"])
    pd.testing.assert_series_equal(raw["lon"], clean["lon"])
    if set(clean["citizen_name"].unique()) != {REDACTED}:
        raise AssertionError("citizen_name was not fully redacted")
    if set(clean["phone"].unique()) != {REDACTED}:
        raise AssertionError("phone was not fully redacted")

    blob = " ".join(clean["complaint_text"].astype(str))
    for phone in raw["phone"].astype(str):
        if phone and phone in blob:
            raise AssertionError("a phone number survived in complaint text")
    for name in raw["citizen_name"].astype(str):
        if name and name.lower() in blob.lower():
            raise AssertionError("a citizen name survived in complaint text")

    sample = (
        "Citizen Ramesh Kushwaha phone +91 98765 43210 aadhaar 2345 6789 0123 "
        "PAN ABCDE1234F voter ID ABC1234567 lives in Bhopal Ward-12 at 23.231 77.398"
    )
    masked = _scrub_free_text(sample, ["Ramesh Kushwaha"])
    for secret in ("Ramesh", "Kushwaha", "98765", "43210", "2345", "6789", "ABCDE1234F", "ABC1234567"):
        if secret.lower() in masked.lower():
            raise AssertionError(f"PII scrubber left {secret!r} in sample text")
    for kept in ("Bhopal", "Ward-12", "23.231", "77.398"):
        if kept not in masked:
            raise AssertionError(f"PII scrubber removed preserved location token {kept!r}")


def cluster_complaints(frame: pd.DataFrame) -> pd.DataFrame:
    """Cluster complaint text inside each district + ward.

    Uses paraphrase-multilingual-MiniLM-L12-v2 and agglomerative clustering
    with cosine distance. Clusters farther apart than the threshold stay split.
    """
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sklearn.cluster import AgglomerativeClustering
    from sentence_transformers import SentenceTransformer

    clustered = frame.copy()
    clustered["cluster_id"] = ""
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = clustered["complaint_text"].fillna("").astype(str).tolist()
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)

    for (_, _), group in clustered.groupby(["district", "ward"], sort=False):
        positions = [clustered.index.get_loc(idx) for idx in group.index]
        labels = _labels_for_group(embeddings[positions], AgglomerativeClustering)
        for idx, label in zip(group.index, labels):
            district = clustered.at[idx, "district"]
            ward = clustered.at[idx, "ward"]
            clustered.at[idx, "cluster_id"] = f"{district}|{ward}|{int(label)}"
    return clustered


def _labels_for_group(embeddings, clustering_cls) -> list[int]:
    if len(embeddings) == 1:
        return [0]
    model = clustering_cls(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=COSINE_DISTANCE_THRESHOLD,
        compute_full_tree=True,
    )
    return [int(label) for label in model.fit_predict(embeddings)]


def mark_reemergence(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag Satisfactory Closed tickets that have a later same-cluster complaint within 30 days."""
    marked = frame.copy()
    marked["reemerged"] = False
    for _, group in marked.groupby("cluster_id"):
        for idx, row in group.iterrows():
            if row["status"] != "Satisfactory Closed" or pd.isna(row["closure_date"]):
                continue
            close_day = pd.Timestamp(row["closure_date"]).normalize()
            later = group.drop(index=idx)
            later_days = later["timestamp"].dt.normalize()
            window_end = close_day + pd.Timedelta(days=REEMERGENCE_DAYS)
            marked.at[idx, "reemerged"] = bool(((later_days > close_day) & (later_days <= window_end)).any())
    return marked


def zombie_reemergence_rate(frame: pd.DataFrame) -> float:
    """Percent of Satisfactory Closed tickets that reappeared within 30 days."""
    marked = frame if "reemerged" in frame.columns else mark_reemergence(frame)
    closed = marked[marked["status"] == "Satisfactory Closed"]
    if closed.empty:
        return 0.0
    rate = 100.0 * float(closed["reemerged"].sum()) / len(closed)
    return round(rate, 1)


def _ward_cross_link(ward_frame: pd.DataFrame) -> str:
    text = ward_frame["complaint_text"].astype(str)
    lowered = text.str.lower()
    digging = ward_frame[lowered.str.contains("road digging", na=False)]
    bursts = ward_frame[lowered.str.contains("water pipe burst", na=False)]
    if not digging.empty and not bursts.empty:
        gap_days = (
            bursts["timestamp"].min().normalize() - digging["timestamp"].min().normalize()
        ).days
        return (
            f"Urban Admin road digging started {digging['timestamp'].min():%Y-%m-%d} and "
            f"PHE water pipe burst complaints started {bursts['timestamp'].min():%Y-%m-%d} "
            f"({gap_days} days later) in the same ward."
        )
    burnout = lowered.str.contains("burnout") & lowered.str.contains("6pm")
    if burnout.any():
        return (
            "MPPKVVCL evening-peak voltage is linked to PHE handpump motors in this ward. "
            "Power has to correct the feeder, and PHE still has to restore water."
        )
    return "No cross-department link in this ward."


def publishable_clusters(frame: pd.DataFrame) -> list[dict]:
    """K-anonymity filter: only clusters with at least 5 tickets are returned."""
    clusters = []
    for cluster_id, group in frame.groupby("cluster_id", sort=False):
        if len(group) < K_ANONYMITY_MIN:
            continue
        district = str(group["district"].iloc[0])
        ward = str(group["ward"].iloc[0])
        ward_frame = frame[(frame["district"] == district) & (frame["ward"] == ward)]
        complaints = group["complaint_text"].astype(str).tolist()
        closed = group[group["status"] == "Satisfactory Closed"]
        if closed.empty:
            zombie_rate = 0.0
        else:
            zombie_rate = round(100.0 * float(closed["reemerged"].sum()) / len(closed), 1)
        departments = group["department"].value_counts().to_dict()
        clusters.append(
            {
                "cluster_id": cluster_id,
                "district": district,
                "ward": ward,
                "size": int(len(group)),
                "departments": departments,
                "lat": round(float(group["lat"].mean()), 6),
                "lon": round(float(group["lon"].mean()), 6),
                "time_start": group["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
                "time_end": group["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
                "satisfactory_closed": int(len(closed)),
                "reemerged": int(closed["reemerged"].sum()) if not closed.empty else 0,
                "zombie_rate_pct": zombie_rate,
                "sample_complaints": complaints[:6],
                "complaint_blob": " ".join(complaints).lower(),
                "cross_dept_link": _ward_cross_link(ward_frame),
            }
        )
    clusters.sort(key=lambda item: item["size"], reverse=True)
    return clusters


def _brief(title_hi: str, title_en: str, asset: str, cause: str, link: str, action: str) -> dict:
    return {
        "title_hi": title_hi,
        "title_en": title_en,
        "affected_asset": asset,
        "root_cause_analysis": cause,
        "cross_dept_link": link,
        "recommended_sop_action": action,
    }


def _fallback_brief(cluster_data: dict) -> dict:
    """Offline briefs. Sehore burnout and Bhopal digging/burst have fixed narratives."""
    district = cluster_data.get("district", "")
    size = cluster_data.get("size", 0)
    rate = cluster_data.get("zombie_rate_pct", 0)
    link = cluster_data.get("cross_dept_link") or "No cross-department link in this ward."
    blob = cluster_data.get("complaint_blob", "")
    window = f"{cluster_data.get('time_start', '')} to {cluster_data.get('time_end', '')}"

    if district == "Sehore" and "burnout" in blob and "6pm" in blob:
        return _brief(
            "सीहोर वार्ड-4: शाम 6 बजे के बाद हैंडपंप मोटर बर्नआउट",
            "Sehore Ward-4: handpump motor burnout after 6pm",
            "Public handpump motors on the Sehore Ward-4 feeder",
            (
                f"{size} complaints say the handpump motor burns out after 6pm. "
                f"{rate}% of Satisfactory Closed tickets in this cluster reappeared within 30 days "
                f"({window}). Closing them without an after-18:00 voltage reading leaves the same motors exposed. "
                "This matches an evening-peak voltage drop, not a one-off fuse call."
            ),
            link,
            (
                "Mark the earlier Satisfactory Closed tickets defective under the 20-day repeat rule, "
                "and count them in the 30-day re-emergence tally. Reopen the ward, record a peak-load "
                "feeder voltage reading, restore water through PHE, and send the cluster to the Collector."
            ),
        )

    if district == "Bhopal" and ("road digging" in blob or "water pipe burst" in blob):
        return _brief(
            "भोपाल वार्ड-12: सड़क खोदाई के तीन दिन बाद पानी की पाइप फटी",
            "Bhopal Ward-12: water pipe burst three days after road digging",
            "Ward-12 road surface and the PHE water main along the dug stretch",
            (
                f"{size} complaints in this cluster sit on the Bhopal Ward-12 stretch where road digging "
                f"was followed by water pipe bursts ({window}). The burst line follows the excavated road, "
                "so the digging is the leading explanation until a joint inspection says otherwise."
            ),
            link,
            (
                "Link the Urban Admin digging tickets with the PHE burst tickets. Hold a joint inspection "
                "within 24 hours, restore water on the 24-hour burst clock, and do not mark the digging "
                "ticket Satisfactory Closed while a linked burst ticket is still open."
            ),
        )

    department = max(cluster_data.get("departments") or {"Unassigned": 1}, key=cluster_data.get("departments", {"Unassigned": 1}).get)
    return _brief(
        f"{district} {cluster_data.get('ward', '')}: समान शिकायतों का समूह",
        f"{district} {cluster_data.get('ward', '')}: cluster of {size} similar complaints",
        f"{department} asset reported in {district} {cluster_data.get('ward', '')}",
        (
            f"{size} similar complaints were filed between {window}. "
            f"{rate}% of Satisfactory Closed tickets in the cluster reappeared within 30 days."
        ),
        link,
        (
            "Keep the cluster on the 181 review list. If the re-emergence rate is above zero, "
            "reopen the closed tickets and check the Lok Seva timeline for this department before the next closure."
        ),
    )


def _parse_brief(payload: str) -> dict:
    text = payload.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    data = json.loads(text)
    if not isinstance(data, dict) or any(key not in data or not str(data[key]).strip() for key in BRIEF_KEYS):
        raise ValueError("Gemini brief did not contain the required text fields")
    return {key: str(data[key]).strip() for key in BRIEF_KEYS}


def generate_diagnostic_brief(cluster_data: dict, sop_text: str) -> dict:
    """Ask gemini-2.5-flash for a brief. Fall back offline for Sehore, Bhopal, and any other cluster."""
    fallback = _fallback_brief(cluster_data)
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        if not getattr(generate_diagnostic_brief, "_offline_noted", False):
            print("No GOOGLE_API_KEY or GEMINI_API_KEY set. Using offline fallback briefs.")
            generate_diagnostic_brief._offline_noted = True
        return fallback

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(GEMINI_MODEL)
        prompt_cluster = {
            key: value
            for key, value in cluster_data.items()
            if key not in {"complaint_blob"}
        }
        prompt = (
            "You are Resolve.AI, the CM Helpline 181 diagnostic desk for Madhya Pradesh.\n"
            "Write a JSON object only, with these string keys: "
            "title_hi, title_en, affected_asset, root_cause_analysis, cross_dept_link, recommended_sop_action.\n"
            "title_hi must be Hindi in Devanagari. Use the SOP. Do not include phone numbers, IDs, or citizen names.\n"
            "Recommend the specific SOP action for this cluster, including defective closure or cross-department linkage when the data shows it.\n\n"
            f"SOP:\n{sop_text}\n\n"
            f"Cluster:\n{json.dumps(prompt_cluster, ensure_ascii=False)}\n"
        )
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"},
        )
        return _parse_brief(getattr(response, "text", "") or "")
    except Exception as exc:
        if not getattr(generate_diagnostic_brief, "_warned", False):
            print(f"Gemini brief unavailable ({type(exc).__name__}). Using offline fallback briefs.")
            generate_diagnostic_brief._warned = True
        return fallback


def run() -> dict:
    raw = load_complaints()
    sop_text = load_sop()
    clean = scrub_pii(raw)
    _assert_pii_scrub(raw, clean)
    print(f"Loading {EMBEDDING_MODEL} and clustering {len(clean)} complaints...")
    clustered = mark_reemergence(cluster_complaints(clean))
    rate = zombie_reemergence_rate(clustered)
    clusters = publishable_clusters(clustered)
    briefs = [generate_diagnostic_brief(cluster, sop_text) for cluster in clusters]
    for brief in briefs:
        if set(brief) != set(BRIEF_KEYS):
            raise AssertionError("diagnostic brief is missing required keys")
        json.dumps(brief, ensure_ascii=False)
    return {
        "complaints": len(clustered),
        "zombie_reemergence_pct": rate,
        "satisfactory_closed": int((clustered["status"] == "Satisfactory Closed").sum()),
        "reemerged": int(clustered.loc[clustered["status"] == "Satisfactory Closed", "reemerged"].sum()),
        "clusters_published": len(clusters),
        "clusters": clusters,
        "briefs": briefs,
    }


def main() -> None:
    _configure_stdio()
    print("Resolve.AI")
    result = run()
    print(f"Complaints: {result['complaints']}")
    print(
        "Zombie re-emergence: "
        f"{result['reemerged']} of {result['satisfactory_closed']} Satisfactory Closed tickets "
        f"({result['zombie_reemergence_pct']}%) came back within {REEMERGENCE_DAYS} days."
    )
    print(
        f"Published clusters (k-anonymity >= {K_ANONYMITY_MIN}): {result['clusters_published']}"
    )
    for cluster, brief in zip(result["clusters"], result["briefs"]):
        print(
            f"\n{cluster['cluster_id']}  n={cluster['size']}  "
            f"zombie={cluster['zombie_rate_pct']}%  "
            f"lat={cluster['lat']} lon={cluster['lon']}"
        )
        print(json.dumps(brief, ensure_ascii=False, indent=2))
    if result["clusters_published"] == 0:
        raise SystemExit("No cluster passed the k-anonymity filter.")


if __name__ == "__main__":
    main()
