import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

# Add src to sys.path
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from evaluate_3class import get_3class_model
from security_utils import build_cxr_audit_report, validate_uploaded_image
from staging import analyze_pneumonia_stage, generate_staging_visualization
from ui_components import (
    inject_clinical_theme,
    render_capability_cards,
    render_clinical_footer,
    render_hero_header,
    render_reference_rows,
    render_sidebar_brand,
    render_sidebar_runtime_tiles,
    render_telemetry_bar,
    render_verdict_banner,
    render_workflow_steps,
)
from utils import get_model, preprocess_image

# Page Configuration (must remain first Streamlit command)
st.set_page_config(
    page_title="Multi-Modal Clinical AI Diagnostic Platform",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_clinical_theme()

render_sidebar_brand("Clinical AI Workstation", "Multi-Modal Diagnostic & Triage Suite")
st.sidebar.markdown("**Diagnostic Modality**")
modality = st.sidebar.radio(
    "Select Diagnostic Pipeline",
    ["🫁 Chest X-Ray (Pneumonia & Brixia)", "👁️ Retinal OCT (8-Class & Triage)"],
    index=0,
    label_visibility="collapsed",
)
st.sidebar.markdown("---")

if modality.startswith("👁️"):
    OCT_ROOT = os.path.abspath(os.path.join(os.path.dirname(SRC_DIR), "..", "retinal_oct_project"))
    if not os.path.isdir(OCT_ROOT):
        st.error("Retinal OCT module (`retinal_oct_project/`) is not available in this deployment.")
        st.stop()
    if OCT_ROOT not in sys.path:
        sys.path.insert(0, OCT_ROOT)
    existing_src = sys.modules.get("src")
    if existing_src is not None and OCT_ROOT not in str(getattr(existing_src, "__file__", "")):
        for mod_key in list(sys.modules):
            if mod_key == "src" or mod_key.startswith("src."):
                del sys.modules[mod_key]
    from src.ui.oct_dashboard import render_oct_dashboard

    render_oct_dashboard(embedded=True)
    st.stop()


@st.cache_resource(max_entries=1)
def load_all_models():
    binary_model = get_model()
    for module in binary_model.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False

    etiology_model = None
    etiology_err = None
    try:
        etiology_model = get_3class_model()
        etiology_model.eval()
    except Exception:
        etiology_err = "3-Class etiology weights could not be initialized."

    return binary_model, etiology_model, etiology_err


try:
    binary_model, etiology_model, etiology_err = load_all_models()
except Exception:
    st.error("Failed to initialize pulmonary diagnostic models. Verify model weights in `models/` and restart.")
    st.stop()

BRIXIA_CRITERIA = [
    {
        "badge": "Stage 0",
        "color": "#059669",
        "title": "Normal (< 5% Area, RSS <= 1)",
        "desc": "Clear lung fields without actionable infiltrate. Routine follow-up.",
    },
    {
        "badge": "Stage 1",
        "color": "#D97706",
        "title": "Mild (5% - 25% Area, Focal)",
        "desc": "Localized mild opacity. Suitable for outpatient / home monitoring.",
    },
    {
        "badge": "Stage 2",
        "color": "#EA580C",
        "title": "Moderate (25% - 50% Area)",
        "desc": "Distinct lobar or segmental involvement. Hospital ward evaluation.",
    },
    {
        "badge": "Stage 3",
        "color": "#DC2626",
        "title": "Severe (> 50% Area, Bilateral)",
        "desc": "Widespread alveolar consolidation. Urgent ICU / respiratory support.",
    },
]

# Sidebar Health & Collapsible Clinical Reference
st.sidebar.markdown("**System & Clinical Readiness**")
model_path_binary = os.path.join(os.path.dirname(SRC_DIR), "models", "fine_tuned_pneumonia.pt")
model_path_3class = os.path.join(os.path.dirname(SRC_DIR), "models", "fine_tuned_3class_pneumonia.pt")
cxr_device = next(binary_model.parameters()).device

render_sidebar_runtime_tiles([
    ("Compute", str(cxr_device).upper()),
    ("Max Upload", "20 MB"),
])

if os.path.exists(model_path_binary):
    st.sidebar.success("✅ Binary Detection Active (99.7% Recall)")
else:
    st.sidebar.warning("⚠️ Using Base Pretrained Model")

if etiology_model is not None and os.path.exists(model_path_3class):
    st.sidebar.success("✅ 3-Class Etiology Active (Bacterial/Viral)")
elif etiology_err:
    st.sidebar.warning(f"⚠️ {etiology_err}")

with st.sidebar.expander("📋 Brixia Staging Criteria", expanded=False):
    render_reference_rows(BRIXIA_CRITERIA, layout="list")

# Hero Header
render_hero_header(
    eyebrow="PULMONARY RADIOLOGY AI • DENSENET-121 + BRIXIA PROTOCOL",
    title_text="🫁 Chest X-ray Pneumonia Diagnostic & Staging Platform",
    subtitle="Dual-engine thoracic radiograph screening with pathogen etiology differentiation and automated 6-zone Brixia severity scoring.",
    pills=[
        "Binary Recall: 99.7%",
        "3-Class Etiology",
        "Brixia 6-Zone RSS (0–18)",
        "Grad-CAM Saliency",
        "PHI De-Identified",
    ],
)

project_root = Path(SRC_DIR).resolve().parent
demo_pneumonia = next((project_root / "datasets" / "test" / "PNEUMONIA").glob("*.jpeg"), None)
demo_normal = next((project_root / "datasets" / "test" / "NORMAL").glob("*.jpeg"), None)

# Top Row: Stable Left Ingestion Slot + Contextual Right Panel
top_left, top_right = st.columns([1.05, 1.35], gap="large")

with top_left:
    with st.container(border=True):
        st.markdown("#### 📥 Diagnostic Scan Ingestion")
        st.caption("JPG, JPEG, PNG up to 20 MB • EXIF & identifiers stripped in-memory.")
        uploaded_file = st.file_uploader(
            "Upload a Chest Radiograph (CXR)",
            type=["jpg", "jpeg", "png"],
            key="cxr_uploader",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            st.session_state.pop("cxr_demo_bytes", None)
            st.session_state.pop("cxr_demo_label", None)

        if uploaded_file is None and (demo_pneumonia is not None or demo_normal is not None):
            b1, b2 = st.columns(2)
            with b1:
                if demo_pneumonia is not None and st.button("🧪 Demo Pneumonia", width="stretch"):
                    st.session_state["cxr_demo_bytes"] = demo_pneumonia.read_bytes()
                    st.session_state["cxr_demo_label"] = "demo_pneumonia.jpeg"
                    st.rerun()
            with b2:
                if demo_normal is not None and st.button("🧪 Demo Normal", width="stretch"):
                    st.session_state["cxr_demo_bytes"] = demo_normal.read_bytes()
                    st.session_state["cxr_demo_label"] = "demo_normal.jpeg"
                    st.rerun()
            if "cxr_demo_bytes" in st.session_state:
                if st.button("✕ Clear Active Demo Scan", width="stretch"):
                    st.session_state.pop("cxr_demo_bytes", None)
                    st.session_state.pop("cxr_demo_label", None)
                    st.rerun()

raw_bytes = None
scan_name = "scan"
if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    scan_name = uploaded_file.name
elif "cxr_demo_bytes" in st.session_state:
    raw_bytes = st.session_state["cxr_demo_bytes"]
    scan_name = st.session_state.get("cxr_demo_label", "demo_scan.jpeg")

if raw_bytes is None:
    with top_right:
        with st.container(border=True):
            st.markdown("#### 🔬 Clinical System Capabilities")
            render_capability_cards(
                [
                    {
                        "label": "High-Sensitivity Screening",
                        "value": "99.7% Recall",
                        "desc": "Fine-tuned DenseNet-121 rule-out classifier minimizes missed pneumonia.",
                        "accent": "#0F4C81",
                    },
                    {
                        "label": "Etiology Differentiation",
                        "value": "Bacterial vs. Viral",
                        "desc": "Dedicated 3-class model supports targeted antimicrobial stewardship.",
                        "accent": "#0284C7",
                    },
                    {
                        "label": "Anatomical Severity",
                        "value": "6-Zone Brixia RSS",
                        "desc": "Quantifies bilateral lung involvement across 6 zones (0–18 points).",
                        "accent": "#EA580C",
                    },
                    {
                        "label": "Audit & Privacy Guard",
                        "value": "Zero PHI Leak",
                        "desc": "Strips EXIF metadata, flags low-signal artifacts, exports TXT/JSON.",
                        "accent": "#059669",
                    },
                ],
                columns=2,
            )
            render_workflow_steps([
                ("01", "Security Gate", "20 MB / 36 MP validation & SHA-256 scan ID."),
                ("02", "Dual Inference", "DenseNet-121 probability + 6-Zone Brixia scoring."),
                ("03", "PACS XAI & Audit", "Grad-CAM evidence + de-identified TXT/JSON export."),
            ])

    with st.container(border=True):
        st.markdown("#### 📋 Brixia Radiographic Staging Reference")
        render_reference_rows(BRIXIA_CRITERIA, layout="grid")

else:
    try:
        scan_meta = validate_uploaded_image(raw_bytes, scan_name)
    except ValueError as val_err:
        st.error(f"Upload validation failed: {val_err}")
        st.stop()

    with top_right:
        with st.container(border=True):
            st.markdown("#### 🛡️ De-Identified Case Integrity & Telemetry")
            render_telemetry_bar([
                ("Scan SHA-256 ID", scan_meta["scan_id"]),
                ("Dimensions", f"{scan_meta['width']} x {scan_meta['height']} px"),
                ("Format / Size", f"{scan_meta['format']} ({scan_meta['size_bytes'] / 1024:.1f} KB)"),
                ("Signal Std Dev", f"{scan_meta['intensity_std']:.1f}"),
            ])
            if scan_meta["low_signal_warning"]:
                st.warning(
                    "⚠️ **Low-Signal Quality Warning**: Near-constant pixel intensity "
                    f"(std={scan_meta['intensity_std']:.2f}). Verify acquisition before clinical use."
                )
            else:
                st.success("✅ **Signal & Integrity Checks Passed**: EXIF & identifiers stripped in-memory.")

    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".png" if scan_meta["format"].upper() == "PNG" else ".jpeg"
        temp_img_path = os.path.join(tmpdir, f"cxr_input{ext}")
        with open(temp_img_path, "wb") as f:
            f.write(raw_bytes)

        try:
            col1, col2 = st.columns([1.05, 1], gap="large")

            with col1:
                with st.container(border=True):
                    st.markdown("#### 1. Clinical Diagnosis & Staging")
                    with st.spinner("Analyzing radiograph with DenseNet-121..."):
                        img_tensor, orig_img = preprocess_image(temp_img_path)
                        with torch.no_grad():
                            device = next(binary_model.parameters()).device
                            outputs = binary_model(img_tensor.to(device))

                        if outputs.shape[1] == 2:
                            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
                            p_normal = float(probs[0])
                            p_pneumonia = float(probs[1])
                        else:
                            probs = torch.sigmoid(outputs)[0].cpu().numpy()
                            p_pneumonia = (
                                float(probs[binary_model.pathologies.index("Pneumonia")])
                                if "Pneumonia" in binary_model.pathologies
                                else 0.0
                            )
                            p_normal = 1.0 - p_pneumonia

                        staging_res = analyze_pneumonia_stage(binary_model, temp_img_path, p_pneumonia=p_pneumonia)
                        stg = staging_res["stage_info"]

                        mcol1, mcol2 = st.columns(2)
                        with mcol1:
                            st.metric("Pneumonia Prob.", f"{p_pneumonia*100:.1f}%")
                        with mcol2:
                            st.metric("Healthy / Normal Prob.", f"{p_normal*100:.1f}%")

                        etiology_label = None
                        etiology_conf = None
                        if p_pneumonia > 0.5:
                            st.error("⚠️ **CLINICAL VERDICT: PNEUMONIA DETECTED**")
                            if etiology_model is not None:
                                et_device = next(etiology_model.parameters()).device
                                with torch.no_grad():
                                    et_out = etiology_model(img_tensor.to(et_device))
                                    et_probs = torch.softmax(et_out, dim=1)[0].cpu().numpy()
                                    et_bacterial = float(et_probs[0])
                                    et_viral = float(et_probs[2])

                                if et_bacterial > et_viral:
                                    etiology_label = "Bacterial Pneumonia"
                                    etiology_conf = et_bacterial
                                else:
                                    etiology_label = "Viral Pneumonia"
                                    etiology_conf = et_viral
                                st.info(f"🔬 **Etiology**: Likely **{etiology_label}** ({etiology_conf*100:.1f}% confidence)")
                        else:
                            st.success("✅ **CLINICAL VERDICT: NORMAL CHEST X-RAY**")

                        render_verdict_banner(
                            badge_text=str(stg["stage_name"]),
                            accent_color=str(stg["badge_color"]),
                            summary=str(stg["clinical_summary"]),
                            care_label="Recommended Care Setting",
                            care_value=str(stg["care_setting"]),
                            action_label="Triage Pathway",
                            action_value=str(stg["triage_recommendation"]),
                        )

                        p1, p2 = st.columns(2)
                        with p1:
                            st.markdown(f"**Radiographic Severity (RSS)**: `{stg['rss_score']} / 18`")
                            st.progress(min(1.0, stg["rss_score"] / 18.0))
                        with p2:
                            st.markdown(f"**Lung Involvement**: `{stg['lung_involvement_pct']:.1f}%`")
                            st.progress(min(1.0, stg["lung_involvement_pct"] / 100.0))

                        st.markdown("##### Anatomical 6-Zone Breakdown (Brixia Protocol)")
                        table_data = []
                        for zid, zdata in staging_res["zone_results"].items():
                            table_data.append({
                                "Zone ID": zid,
                                "Anatomical Location": zdata["name"],
                                "Score (0-3)": f"{zdata['score']} / 3",
                                "Severity": zdata["severity"],
                                "Active Opacity Area": f"{zdata['active_ratio']*100:.1f}%",
                            })
                        st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)

                        json_report, txt_report = build_cxr_audit_report(
                            scan_meta, p_pneumonia, p_normal, etiology_label, etiology_conf, staging_res
                        )
                        dl1, dl2 = st.columns(2)
                        with dl1:
                            st.download_button(
                                "📄 Export Clinical Report (TXT)",
                                data=txt_report,
                                file_name=f"cxr_report_{scan_meta['scan_id']}.txt",
                                mime="text/plain",
                                width="stretch",
                            )
                        with dl2:
                            st.download_button(
                                "🧾 Export Structured Audit (JSON)",
                                data=json_report,
                                file_name=f"cxr_report_{scan_meta['scan_id']}.json",
                                mime="application/json",
                                width="stretch",
                            )

            with col2:
                with st.container(border=True):
                    st.markdown("#### 2. Explainable AI & Saliency Evidence")
                    annotated_vis = generate_staging_visualization(
                        staging_res["original_img"],
                        staging_res["superimposed_img"],
                        staging_res["zone_results"],
                        stg,
                    )

                    tab1, tab2, tab3, tab4 = st.tabs(
                        ["6-Zone Staging Grid", "Grad-CAM Overlay", "Thermal Heatmap", "Original Scan"]
                    )

                    with tab1:
                        st.image(annotated_vis, caption="6-Zone Brixia Radiographic Scoring Grid", width="stretch")

                    with tab2:
                        st.image(
                            staging_res["superimposed_img"],
                            caption="Grad-CAM Saliency Overlay (0.6 Heatmap + 0.4 CXR)",
                            width="stretch",
                        )

                    with tab3:
                        hm_colored = cv2.applyColorMap(np.uint8(255 * staging_res["heatmap_norm"]), cv2.COLORMAP_JET)
                        hm_colored = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)
                        st.image(hm_colored, caption="Continuous Attention Density (Jet Colormap)", width="stretch")

                    with tab4:
                        st.image(orig_img, caption="Preprocessed Input Radiograph (224x224)", width="stretch")

        except Exception:
            st.error("Unable to complete radiograph analysis. Please verify the uploaded scan is a valid Chest X-ray.")

render_clinical_footer(
    "This AI diagnostic tool assists clinical triage and is not an autonomous substitute for a board-certified radiologist or attending physician."
)