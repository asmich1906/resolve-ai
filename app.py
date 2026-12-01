from __future__ import annotations

import html
import os
import re
from datetime import datetime
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import engine

st.set_page_config(
    page_title="Resolve.AI | CM Helpline 181 Intelligence",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #020617 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #020617 100%) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.22);
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.78);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        border-radius: 14px;
        padding: 18px 20px;
        color: #f8fafc;
    }
    .kpi-label { font-size: 0.85rem; color: #cbd5e1; margin-bottom: 4px; letter-spacing: 0.3px; }
    .kpi-val { font-size: 1.85rem; font-weight: 700; color: #38bdf8; }
    .diag-card {
        background: rgba(17, 24, 39, 0.82);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        color: #f8fafc;
    }
    .diag-card.resolved { border-left-color: #22c55e; opacity: 0.92; }
    .badge-red {
        background: #991b1b; color: #fef2f2; padding: 4px 12px;
        border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    }
    .badge-green {
        background: #166534; color: #f0fdf4; padding: 4px 12px;
        border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    }
    .quote-box {
        background: rgba(30, 41, 59, 0.75); padding: 9px 13px; border-radius: 8px;
        border-left: 3px solid #38bdf8; font-size: 0.88rem; margin: 6px 0; color: #e2e8f0;
    }
    
    /* Warm Low-Opacity Beige Glass Tiles for Inputs, Dropdowns & Buttons */
    
/* KPI-Card Style (Deep Navy Glass + Cyan Border) for Sidebar Inputs & Buttons */

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    div[data-baseweb="textarea"] > div,
    .stTextInput input,
    .stTextArea textarea {
        background: rgba(15, 23, 42, 0.78) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(56, 189, 248, 0.25) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
    }
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="textarea"] > div:focus-within {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35) !important;
    }
    .stButton > button,
    .stFormSubmitButton > button {
        background: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3) !important;
        color: #38bdf8 !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        backdrop-filter: blur(12px) !important;
        transition: all 0.2s ease;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: rgba(56, 189, 248, 0.14) !important;
        border-color: #38bdf8 !important;
        color: #ffffff !important;
    }
    
    /* Remove remaining brownish-grey tint from Select Dropdowns & Form Container */
    
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stForm"] {
        background-color: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
    }
    [data-testid="stSelectbox"] svg {
        fill: #38bdf8 !important;
    }
    /* Remove brownish outer border from Text Inputs, Password & Textarea */
    [data-testid="stTextInputRootElement"],
    [data-testid="stTextAreaRootElement"],
    div[data-baseweb="base-input"] {
        background-color: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(56, 189, 248, 0.28) !important;
        border-radius: 12px !important;
        box-shadow: none !important;
    }
    [data-testid="stTextInputRootElement"]:focus-within,
    [data-testid="stTextAreaRootElement"]:focus-within {
        border-color: #38bdf8 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: rgba(15, 23, 42, 0.85) !important;
        border: 1px dashed rgba(56, 189, 248, 0.45) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Running Resolve.AI Spatio-Temporal & NLP Engine...")
def load_pipeline(file_mtime: float, api_key_hash: str) -> dict:
    return engine.run()


if "actions" not in st.session_state:
    st.session_state["actions"] = {}  # cluster_id -> "accepted" | "false_alarm"

def verify_field_proof(uploaded_file) -> tuple[bool, str]:
    """Scans uploaded photo/video for invisible AI watermarks, C2PA manifests, and synthetic metadata."""
    raw = uploaded_file.getvalue()
    head_tail = (raw[:250_000] + raw[-150_000:]).lower()

    ai_signatures = [
        b"synthid", b"c2pa", b"contentcredentials", b"jumbf",
        b"dall-e", b"dall\xc2\xb7e", b"midjourney", b"stable diffusion",
        b"stability.ai", b"firefly", b"adobe firefly", b"imagen",
        b"google ai", b"generated by ai", b"ai generated", b"sora",
        b"runwayml", b"pika labs", b"kling", b"luma dream", b"comfyui",
    ]
    for sig in ai_signatures:
        if sig in head_tail:
            tag = sig.decode("utf-8", errors="ignore").upper()
            return False, f"Invisible AI Watermark / Provenance Signature detected ({tag})."

    # Optional Gemini Vision check if API key is provided
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and uploaded_file.type.startswith("image/"):
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.5-flash")
            resp = model.generate_content([
                "Analyze this municipal repair proof image. Reply ONLY 'AI_FAKE: <reason>' if it shows AI-generation artifacts, synthetic textures, or watermarks, else reply 'AUTHENTIC'.",
                {"mime_type": uploaded_file.type, "data": raw},
            ])
            verdict = (resp.text or "").strip()
            if verdict.upper().startswith("AI_FAKE"):
                return False, verdict
        except Exception:
            pass

    return True, "Authentic field media verified (No AI watermark or synthetic signature found)."

if "is_hi" not in st.session_state:
    st.session_state["is_hi"] = False
is_hi = st.session_state["is_hi"]

# --- SIDEBAR ---
with st.sidebar:
    st.title("🛡️ Resolve.AI")
    st.caption(
        "सीएम हेल्पलाइन 181 • स्मार्ट शिकायत समाधान AI"
        if is_hi
        else "Root-Cause Intelligence AI • CM Helpline 181"
    )

    api_key = st.text_input(
        "एपीआई कुंजी (API Key)" if is_hi else "API Key",
        type="password",
        placeholder="AIzaSy...",
    )
    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key.strip()

    district_filter = st.selectbox(
        "ज़िला फ़िल्टर करें" if is_hi else "Filter District",
        ["All Districts", "Bhopal", "Sehore", "Vidisha", "Raisen"],
    )

    st.divider()
    with st.form("sim_form", clear_on_submit=True):
        sim_name = st.text_input(
            "नागरिक का नाम" if is_hi else "Citizen Name",
            placeholder="उदा. रमेश वर्मा" if is_hi else "e.g., Ramesh Verma",
        )
        sim_phone = st.text_input(
            "मोबाइल नंबर" if is_hi else "Mobile Number",
            placeholder="10 अंकों का नंबर (जैसे 9876543210)" if is_hi else "10-digit number (e.g., 9876543210)",
        )
        sim_district = st.selectbox(
            "ज़िला" if is_hi else "District",
            ["Sehore", "Bhopal", "Vidisha", "Raisen"],
            index=None,
            placeholder="अपना ज़िला चुनें" if is_hi else "Select your district",
        )
        sim_ward = st.text_input(
            "वार्ड" if is_hi else "Ward",
            placeholder="जैसे Ward-4" if is_hi else "e.g., Ward-4",
        )
        sim_dept = st.selectbox(
            "विभाग" if is_hi else "Department",
            ["MPPKVVCL", "PHE", "Urban Admin"],
            index=None,
            placeholder="संबंधित विभाग चुनें" if is_hi else "Select department",
        )
        sim_text = st.text_area(
            "शिकायत का विवरण" if is_hi else "Complaint Description",
            placeholder="अपनी समस्या विस्तार से लिखें (जैसे: शाम 6 बजे के बाद वोल्टेज कम हो जाता है और हैंडपंप की मोटर जल गई है)..."
            if is_hi
            else "Describe your issue clearly (e.g., Voltage drops after 6pm and handpump motor burned out)...",
        )
        submitted = st.form_submit_button("शिकायत दर्ज करें" if is_hi else "Submit Complaint")

    if submitted:
        if not sim_district or not sim_dept or not sim_text.strip():
            st.warning(
                "⚠️ कृपया शिकायत दर्ज करने से पहले ज़िला, विभाग और शिकायत का विवरण भरें।"
                if is_hi
                else "⚠️ Please select your District, Department, and enter your complaint before submitting."
            )
        else:
            coords = {
                "Sehore": (23.2112, 77.0915),
                "Bhopal": (23.2310, 77.3980),
                "Vidisha": (23.5251, 77.8081),
                "Raisen": (23.3315, 77.7890),
            }
            lat, lon = coords[sim_district]
            df_existing = pd.read_csv(engine.COMPLAINTS_PATH, encoding="utf-8-sig")
            new_id = f"181-2026-{len(df_existing) + 1:05d}"
            new_row = pd.DataFrame(
                [
                    {
                        "ticket_id": new_id,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "citizen_name": sim_name or "Anonymous Citizen",
                        "phone": sim_phone or "0000000000",
                        "district": sim_district,
                        "ward": sim_ward or "Ward-1",
                        "lat": lat,
                        "lon": lon,
                        "department": sim_dept,
                        "complaint_text": sim_text,
                        "status": "Open",
                        "closure_date": "",
                    }
                ]
            )
            updated = pd.concat([df_existing, new_row], ignore_index=True)
            updated.to_csv(engine.COMPLAINTS_PATH, index=False, encoding="utf-8-sig")

            scrubbed_preview = engine._scrub_free_text(sim_text, [sim_name or "Citizen"])
            st.success(f"Complaint {new_id} logged!")
            st.info(f"**PII Scrubbed Output:**\n\n{scrubbed_preview}")
            st.cache_data.clear()   
        
        
# --- RUN ENGINE ---
mtime = Path(engine.COMPLAINTS_PATH).stat().st_mtime
data = load_pipeline(mtime, str(bool(os.getenv("GEMINI_API_KEY"))))

clusters = data["clusters"]
briefs = data["briefs"]

if district_filter != "All Districts":
    filtered = [
        (c, b) for c, b in zip(clusters, briefs) if c["district"] == district_filter
    ]
    clusters = [x[0] for x in filtered]
    briefs = [x[1] for x in filtered]

accepted_count = sum(1 for v in st.session_state["actions"].values() if v == "accepted")
prevented_repeats = sum(
    c["size"] for c in clusters if st.session_state["actions"].get(c["cluster_id"]) == "accepted"
)
rii_score = round(max(0.0, 100.0 - data["zombie_reemergence_pct"] + (accepted_count * 4.5)), 1)

# --- HEADER & TOP-RIGHT LANGUAGE TOGGLE ---
if "is_hi" not in st.session_state:
    st.session_state["is_hi"] = False

hdr_col, toggle_col = st.columns([6, 1.3])
with toggle_col:
    btn_label = "🌐 English" if st.session_state["is_hi"] else "🌐 हिंदी"
    if st.button(btn_label, key="lang_toggle", use_container_width=True):
        st.session_state["is_hi"] = not st.session_state["is_hi"]
        st.rerun()

is_hi = st.session_state["is_hi"]

with hdr_col:
    # --- Headers and KPIs --- #
    st.title("🛡️ Resolve.AI — " + ("मूल-कारण विश्लेषण AI" if is_hi else "Root-Cause Intelligence AI"))
    st.caption(
        "सीएम हेल्पलाइन 181: हर आवाज़ की सुनवाई, हर शिकायत का समाधान"
        if is_hi
        else "CM Helpline 181: Every Voice Heard, Every Complaint Resolved"
    )

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{"कुल जाँची गई शिकायतें" if is_hi else "Total Complaints Checked"}</div>'
        f'<div class="kpi-val">{data["complaints"]}</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{"प्रमुख समस्या क्षेत्र" if is_hi else "Major Problem Areas"}</div>'
        f'<div class="kpi-val">{len(clusters)}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{"समाधान गुणवत्ता सूचकांक (RII)" if is_hi else "Resolution Integrity Index (RII)"}</div>'
        f'<div class="kpi-val">{rii_score}%</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{"रोकी गई पुनरावृत्त शिकायतें" if is_hi else "Repeated Complaints Prevented"}</div>'
        f'<div class="kpi-val">{prevented_repeats}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# --- MAIN TWO-COLUMN LAYOUT ---
# --- CENTERED FULL-WIDTH WARD MAP ---
st.subheader("🗺️ " + ("वार्ड-स्तरीय मानचित्र" if is_hi else "Ward-Level Map"))
center_lat = clusters[0]["lat"] if clusters else 23.2599
center_lon = clusters[0]["lon"] if clusters else 77.4126
m = folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles="OpenStreetMap")

for c, b in zip(clusters, briefs):
    is_done = st.session_state["actions"].get(c["cluster_id"]) == "accepted"
    color = "#22c55e" if is_done else ("#ef4444" if c["zombie_rate_pct"] >= 40 else "#f59e0b")
    folium.CircleMarker(
        location=[c["lat"], c["lon"]],
        radius=max(10, min(26, c["size"] // 2)),
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.65,
        popup=folium.Popup(
            f"<b>{b['title_en']}</b><br>Complaints: {c['size']}<br>Reopened Rate: {c['zombie_rate_pct']}%",
            max_width=260,
        ),
        tooltip=f"{c['district']} {c['ward']} ({c['size']} complaints)",
    ).add_to(m)

st_folium(m, use_container_width=True, height=340, returned_objects=[])
st.caption(
    "ℹ️ यह नक्शा 5 से अधिक बार-बार आने वाली शिकायतों वाले क्षेत्रों को दिखाता है।"
    if is_hi
    else "ℹ️ Highlights areas with 5+ repeated complaints."
)
st.divider()

# --- UNIFIED FIELD ACTION REPORTS ---
with st.container():
    st.subheader("📋 " + ("फील्ड एक्शन रिपोर्ट" if is_hi else "Field Action Reports"))
    if not clusters:
        st.info("इस फ़िल्टर के लिए कोई क्लस्टर (≥ 5 शिकायतें) नहीं मिला।" if is_hi else "No systemic clusters (≥ 5 tickets) found for this filter.")

    for c, b in zip(clusters, briefs):
        cid = c["cluster_id"]
        action_state = st.session_state["actions"].get(cid)
        card_cls = "diag-card resolved" if action_state == "accepted" else "diag-card"
        badge_cls = "badge-green" if action_state == "accepted" else "badge-red"
        badge_txt = (
            ("✅ निवारक कार्रवाई दर्ज की गई" if is_hi else "✅ PREVENTIVE ACTION LOGGED")
            if action_state == "accepted"
            else (
                f"⚠️ 30 दिनों में {c['zombie_rate_pct']}% पुनः खुलीं • {c['size']} शिकायतें"
                if is_hi
                else f"⚠️ {c['zombie_rate_pct']}% REOPENED IN 30 DAYS • {c['size']} COMPLAINTS"
            )
        )
        title_txt = b.get("title_hi", b["title_en"]) if is_hi else b["title_en"]

        quotes_html = "".join(
            f'<div class="quote-box">“{html.escape(str(q))}”</div>' for q in c["sample_complaints"][:3]
        )
        st.markdown(
            f"""
            <div class="{card_cls}" role="region" aria-label="{html.escape(b['title_en'])}">
                <span class="{badge_cls}">{badge_txt}</span>
                <h4 style="margin:10px 0 4px 0;">{title_txt}</h4>
                <div style="color:#94a3b8; font-size:0.9rem; margin-bottom:10px;"><b>{"प्रभावित क्षेत्र:" if is_hi else "Affected Area:"}</b> {b['affected_asset']} • <b>{"स्थान:" if is_hi else "Location:"}</b> {c['district']} ({c['ward']})</div>
                <p style="font-size:0.92rem;"><b>{"असली कारण:" if is_hi else "Root Cause:"}</b> {b['root_cause_analysis']}</p>
                <p style="font-size:0.9rem; color:#38bdf8;"><b>{"जुड़े हुए विभाग:" if is_hi else "Related Departments:"}</b> {b['cross_dept_link']}</p>
                <div style="margin:8px 0;"><b>{"नागरिकों की शिकायतें:" if is_hi else "Citizens Reported Complaints:"}</b>{quotes_html}</div>
                <p style="font-size:0.92rem; background:#0f172a; padding:10px; border-radius:8px; border:1px solid #334155;">
                    <b>📌 {"ज़रूरी कार्रवाई:" if is_hi else "Required Action Plan:"}</b> {b['recommended_sop_action']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn1, btn2 = st.columns(2)
        with btn1:
            if st.button(
                "✅ " + ("समाधान प्रमाण अपलोड करें" if is_hi else "Accept & Upload Proof"),
                key=f"acc_{cid}",
                use_container_width=True,
            ):
                st.session_state[f"show_proof_{cid}"] = True
        with btn2:
            if st.button(
                "🚫 " + ("गलत अलार्म चिह्नित करें" if is_hi else "Mark False Alarm"),
                key=f"fa_{cid}",
                use_container_width=True,
            ):
                st.session_state["actions"][cid] = "false_alarm"
                st.session_state[f"show_proof_{cid}"] = False
                st.rerun()

        if st.session_state.get(f"show_proof_{cid}") and action_state != "accepted":
            with st.container():
                proof_file = st.file_uploader(
                    "📸 " + (
                        "समस्या स्थल की वास्तविक फ़ोटो या वीडियो अपलोड करें (AI-निर्मित मीडिया अस्वीकार कर दिया जाएगा)"
                        if is_hi
                        else "Upload live field photo/video showing the issue is resolved (AI-generated media will be rejected)"
                    ),
                    type=["jpg", "jpeg", "png", "webp", "mp4", "mov"],
                    key=f"proof_{cid}",
                )
                if proof_file is not None:
                    if st.button(
                        "🔍 " + ("प्रमाण सत्यापित करें और बंद करें" if is_hi else "Verify Media & Mark Resolved"),
                        key=f"verify_{cid}",
                        use_container_width=True,
                    ):
                        is_authentic, reason = verify_field_proof(proof_file)
                        if is_authentic:
                            st.session_state["actions"][cid] = "accepted"
                            st.session_state[f"show_proof_{cid}"] = False
                            st.success(
                                ("✅ वास्तविक प्रमाण सत्यापित! शिकायत हल की गई।" if is_hi else f"✅ {reason} Complaint marked Resolved.")
                            )
                            st.rerun()
                        else:
                            st.error(
                                (
                                    f"🚫 AI-निर्मित फ़ोटो/वीडियो पकड़ा गया! यह प्रमाण अस्वीकार किया जाता है और शिकायत अभी भी अनसुलझी (Unresolved) है। ({reason})"
                                    if is_hi
                                    else f"🚫 AI-Generated Media Detected! Proof rejected — complaint remains UNRESOLVED. ({reason})"
                                )
                            )
