import html
import os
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
from utils import get_model, preprocess_image

# Page Configuration (must remain first Streamlit command)
st.set_page_config(
    page_title="Multi-Modal Clinical AI Diagnostic Platform",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("🏥 Clinical Modality")
modality = st.sidebar.radio(
    "Select Diagnostic Pipeline",
    ["🫁 Chest X-Ray (Pneumonia & Brixia)", "👁️ Retinal OCT (8-Class & Triage)"],
    index=0,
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

    render_oct_dashboard()
    st.stop()

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 12px;
    }
    .stage-badge {
        font-size: 1.15rem;
        font-weight: 700;
        padding: 8px 14px;
        border-radius: 6px;
        color: white;
        display: inline-block;
        margin: 6px 0 12px 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("🫁 Chest X-ray Pneumonia Diagnostic & Staging Platform")
st.markdown("**Dual-Engine Clinical AI: DenseNet-121 Detection + 6-Zone Radiographic Severity Staging (Brixia Protocol)**")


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

# Sidebar Health & Clinical Reference
st.sidebar.header("System & Clinical Readiness")
model_path_binary = os.path.join(os.path.dirname(SRC_DIR), "models", "fine_tuned_pneumonia.pt")
model_path_3class = os.path.join(os.path.dirname(SRC_DIR), "models", "fine_tuned_3class_pneumonia.pt")
cxr_device = next(binary_model.parameters()).device

st.sidebar.caption(f"Compute Runtime: `{str(cxr_device).upper()}` | Max Upload: `20 MB`")
if os.path.exists(model_path_binary):
    st.sidebar.success("✅ Binary Detection Model Active (99.7% Recall)")
else:
    st.sidebar.warning("⚠️ Using Base Pretrained Model")

if etiology_model is not None and os.path.exists(model_path_3class):
    st.sidebar.success("✅ 3-Class Etiology Model Active (Bacterial vs. Viral)")
elif etiology_err:
    st.sidebar.warning(f"⚠️ {etiology_err}")

st.sidebar.markdown("---")
st.sidebar.subheader("Clinical Staging Criteria")
st.sidebar.markdown(r"""
- **Stage 0 (Normal)**: $<5\%$ lung area, $\text{RSS} \le 1$
- **Stage 1 (Mild)**: $5\% - 25\%$ lung area, focal infiltration (Home / Outpatient)
- **Stage 2 (Moderate)**: $25\% - 50\%$ lung area, lobar consolidation (Hospital Ward)
- **Stage 3 (Severe)**: $>50\%$ lung area, diffuse bilateral involvement (Urgent ICU)
""")

uploaded_file = st.file_uploader("Upload a Chest Radiograph (CXR)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    try:
        scan_meta = validate_uploaded_image(raw_bytes, uploaded_file.name)
    except ValueError as val_err:
        st.error(f"Upload validation failed: {val_err}")
        st.stop()

    if scan_meta["low_signal_warning"]:
        st.warning(
            "⚠️ **Low-Signal / Non-Diagnostic Quality Warning**: Uploaded radiograph exhibits near-constant "
            f"pixel intensity (std={scan_meta['intensity_std']:.2f}). Please verify acquisition before clinical use."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".png" if scan_meta["format"].upper() == "PNG" else ".jpeg"
        temp_img_path = os.path.join(tmpdir, f"cxr_input{ext}")
        with open(temp_img_path, "wb") as f:
            f.write(raw_bytes)

        try:
            col1, col2 = st.columns([1, 1], gap="medium")

            with col1:
                st.subheader("1. Clinical Diagnosis & Staging")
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
                        st.metric("Pneumonia Probability", f"{p_pneumonia*100:.1f}%")
                    with mcol2:
                        st.metric("Healthy / Normal Probability", f"{p_normal*100:.1f}%")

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

                    safe_stage_name = html.escape(str(stg["stage_name"]))
                    safe_badge_color = html.escape(str(stg["badge_color"]))
                    st.markdown(
                        f"""
                        <div style="background-color: {safe_badge_color}; color: white; padding: 10px 16px;
                                    border-radius: 8px; font-weight: bold; font-size: 1.1rem; margin-top: 10px;">
                            {safe_stage_name}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown(f"**Pathology Description**: {stg['clinical_summary']}")
                    st.markdown(f"🏥 **Recommended Care Setting**: `{stg['care_setting']}`")
                    st.markdown(f"📋 **Triage Pathway**: {stg['triage_recommendation']}")

                    st.markdown("---")
                    st.markdown(f"**Radiographic Severity Score (RSS)**: `{stg['rss_score']} / 18 points`")
                    st.progress(min(1.0, stg["rss_score"] / 18.0))

                    st.markdown(f"**Lung Parenchymal Involvement**: `{stg['lung_involvement_pct']:.1f}%` of total lung fields")
                    st.progress(min(1.0, stg["lung_involvement_pct"] / 100.0))

                    st.markdown("#### Anatomical 6-Zone Breakdown (Brixia Protocol)")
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
                        )
                    with dl2:
                        st.download_button(
                            "🧾 Export Structured Audit (JSON)",
                            data=json_report,
                            file_name=f"cxr_report_{scan_meta['scan_id']}.json",
                            mime="application/json",
                        )

            with col2:
                st.subheader("2. Explainable AI & Saliency Evidence")
                annotated_vis = generate_staging_visualization(
                    staging_res["original_img"],
                    staging_res["superimposed_img"],
                    staging_res["zone_results"],
                    stg,
                )

                tab1, tab2, tab3, tab4 = st.tabs(["6-Zone Staging Grid", "Grad-CAM Overlay", "Thermal Heatmap", "Original Scan"])

                with tab1:
                    st.image(annotated_vis, caption="6-Zone Brixia Radiographic Scoring Grid", width="stretch")

                with tab2:
                    st.image(staging_res["superimposed_img"], caption="Grad-CAM Saliency Overlay (0.6 Heatmap + 0.4 CXR)", width="stretch")

                with tab3:
                    hm_colored = cv2.applyColorMap(np.uint8(255 * staging_res["heatmap_norm"]), cv2.COLORMAP_JET)
                    hm_colored = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)
                    st.image(hm_colored, caption="Continuous Attention Density (Jet Colormap)", width="stretch")

                with tab4:
                    st.image(orig_img, caption="Preprocessed Input Radiograph (224x224)", width="stretch")

        except Exception:
            st.error("Unable to complete radiograph analysis. Please verify the uploaded scan is a valid Chest X-ray.")

st.markdown("---")
st.markdown(
    "*Clinical Decision-Support Disclaimer: This AI diagnostic tool assists clinical triage and is not an "
    "autonomous substitute for a board-certified radiologist or attending physician.*"
)
