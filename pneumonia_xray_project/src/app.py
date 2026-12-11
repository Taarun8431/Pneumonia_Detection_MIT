import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import os
import sys
import tempfile
import pandas as pd

# Add src to sys.path
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils import get_model, preprocess_image
from gradcam import GradCAM
from staging import analyze_pneumonia_stage, generate_staging_visualization
from evaluate_3class import get_3class_model

# Page Configuration
st.set_page_config(
    page_title="Multi-Modal Clinical AI Diagnostic Platform",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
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
    if OCT_ROOT not in sys.path:
        sys.path.insert(0, OCT_ROOT)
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

# Sidebar
st.sidebar.header("System & Clinical Parameters")
model_path_binary = os.path.join(os.path.dirname(SRC_DIR), 'models', 'fine_tuned_pneumonia.pt')
model_path_3class = os.path.join(os.path.dirname(SRC_DIR), 'models', 'fine_tuned_3class_pneumonia.pt')

if os.path.exists(model_path_binary):
    st.sidebar.success("✅ Binary Detection Model Active (99.7% Recall)")
else:
    st.sidebar.warning("⚠️ Using Base Pretrained Model")

if os.path.exists(model_path_3class):
    st.sidebar.success("✅ 3-Class Etiology Model Active (Bacterial vs. Viral)")

st.sidebar.markdown("---")
st.sidebar.subheader("Clinical Staging Criteria")
st.sidebar.markdown(r"""
- **Stage 0 (Normal)**: $<5\%$ lung area, $\text{RSS} \le 1$
- **Stage 1 (Mild)**: $5\% - 25\%$ lung area, focal infiltration (Home / Outpatient)
- **Stage 2 (Moderate)**: $25\% - 50\%$ lung area, lobar consolidation (Hospital Ward)
- **Stage 3 (Severe)**: $>50\%$ lung area, diffuse bilateral involvement (Urgent ICU)
""")

@st.cache_resource
def load_all_models():
    binary_model = get_model()
    for module in binary_model.modules():
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False
            
    etiology_model = None
    try:
        etiology_model = get_3class_model()
        etiology_model.eval()
    except Exception as e:
        pass
        
    return binary_model, etiology_model

binary_model, etiology_model = load_all_models()

uploaded_file = st.file_uploader("Upload a Chest Radiograph (CXR)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save to a clean temporary file that automatically cleans up
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpeg') as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        temp_img_path = tmp_file.name

    try:
        col1, col2 = st.columns([1, 1], gap="medium")

        with col1:
            st.subheader("1. Clinical Diagnosis & Staging")
            with st.spinner("Analyzing radiograph with DenseNet-121..."):
                # Preprocess and binary inference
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
                    p_pneumonia = float(probs[binary_model.pathologies.index("Pneumonia")]) if "Pneumonia" in binary_model.pathologies else 0.0
                    p_normal = 1.0 - p_pneumonia

                # Execute 6-Zone Staging
                staging_res = analyze_pneumonia_stage(binary_model, temp_img_path, p_pneumonia=p_pneumonia)
                stg = staging_res['stage_info']

                # Diagnosis Header
                mcol1, mcol2 = st.columns(2)
                with mcol1:
                    st.metric("Pneumonia Probability", f"{p_pneumonia*100:.1f}%")
                with mcol2:
                    st.metric("Healthy / Normal Probability", f"{p_normal*100:.1f}%")

                if p_pneumonia > 0.5:
                    st.error("⚠️ **CLINICAL VERDICT: PNEUMONIA DETECTED**")
                    
                    # Etiology check if 3-class model available
                    if etiology_model is not None:
                        with torch.no_grad():
                            et_out = etiology_model(img_tensor.to(device))
                            et_probs = torch.softmax(et_out, dim=1)[0].cpu().numpy()
                            # 0: Bacterial, 1: Normal, 2: Viral
                            et_bacterial = float(et_probs[0])
                            et_viral = float(et_probs[2])
                            
                        if et_bacterial > et_viral:
                            st.info(f"🔬 **Etiology**: Likely **Bacterial Pneumonia** ({et_bacterial*100:.1f}% confidence)")
                        else:
                            st.info(f"🔬 **Etiology**: Likely **Viral Pneumonia** ({et_viral*100:.1f}% confidence)")
                else:
                    st.success("✅ **CLINICAL VERDICT: NORMAL CHEST X-RAY**")

                # Staging Card
                st.markdown(f"""
                <div style="background-color: {stg['badge_color']}; color: white; padding: 10px 16px; border-radius: 8px; font-weight: bold; font-size: 1.1rem; margin-top: 10px;">
                    {stg['stage_name']}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"**Pathology Description**: {stg['clinical_summary']}")
                st.markdown(f"🏥 **Recommended Care Setting**: `{stg['care_setting']}`")
                st.markdown(f"📋 **Triage Pathway**: {stg['triage_recommendation']}")

                st.markdown("---")
                st.markdown(f"**Radiographic Severity Score (RSS)**: `{stg['rss_score']} / 18 points`")
                st.progress(min(1.0, stg['rss_score'] / 18.0))

                st.markdown(f"**Lung Parenchymal Involvement**: `{stg['lung_involvement_pct']:.1f}%` of total lung fields")
                st.progress(min(1.0, stg['lung_involvement_pct'] / 100.0))

                # Zone-by-Zone Table
                st.markdown("#### Anatomical 6-Zone Breakdown (Brixia Protocol)")
                table_data = []
                for zid, zdata in staging_res['zone_results'].items():
                    table_data.append({
                        "Zone ID": zid,
                        "Anatomical Location": zdata['name'],
                        "Score (0-3)": f"{zdata['score']} / 3",
                        "Severity": zdata['severity'],
                        "Active Opacity Area": f"{zdata['active_ratio']*100:.1f}%"
                    })
                st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

        with col2:
            st.subheader("2. Explainable AI & Saliency Evidence")
            annotated_vis = generate_staging_visualization(
                staging_res['original_img'],
                staging_res['superimposed_img'],
                staging_res['zone_results'],
                stg
            )

            tab1, tab2, tab3, tab4 = st.tabs(["6-Zone Staging Grid", "Grad-CAM Overlay", "Thermal Heatmap", "Original Scan"])

            with tab1:
                st.image(annotated_vis, caption="6-Zone Brixia Radiographic Scoring Grid", use_container_width=True)

            with tab2:
                st.image(staging_res['superimposed_img'], caption="Grad-CAM Saliency Overlay (0.6 Heatmap + 0.4 CXR)", use_container_width=True)

            with tab3:
                hm_colored = cv2.applyColorMap(np.uint8(255 * staging_res['heatmap_norm']), cv2.COLORMAP_JET)
                hm_colored = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)
                st.image(hm_colored, caption="Continuous Attention Density (Jet Colormap)", use_container_width=True)

            with tab4:
                st.image(orig_img, caption="Preprocessed Input Radiograph (224x224)", use_container_width=True)

    finally:
        # Cleanup temporary uploaded file safely
        if os.path.exists(temp_img_path):
            try:
                os.remove(temp_img_path)
            except Exception:
                pass

st.markdown("---")
st.markdown("*Note: This AI diagnostic tool assists clinical decision-making and is not an autonomous substitute for a board-certified radiologist.*")
