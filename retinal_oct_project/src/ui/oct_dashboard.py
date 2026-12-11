"""Standalone & embeddable Streamlit Clinical Dashboard for Retinal OCT Classification & Triage."""

import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration.temperature_scaling import apply_temperature_numpy
from src.core.config import load_config
from src.core.reproducibility import get_device
from src.data.dataset import load_oct_image_for_inference
from src.models.factory import create_oct_model, get_gradcam_target_layer
from src.triage.clinical_triage import evaluate_clinical_triage
from src.xai.gradcam import OCTGradCAM, overlay_heatmap
from src.xai.lime_explainer import compute_lime_explanation
from src.xai.occlusion import compute_occlusion_sensitivity


@st.cache_resource
def load_oct_checkpoint(ckpt_path_str: str):
    device = get_device()
    ckpt = torch.load(ckpt_path_str, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    classes = ckpt["classes"]
    model = create_oct_model(model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    cal_path = Path(ckpt_path_str).with_name(f"{Path(ckpt_path_str).stem}_calibration.json")
    temperature = 1.0
    if cal_path.exists():
        with open(cal_path, "r", encoding="utf-8") as f:
            temperature = float(json.load(f).get("optimal_temperature", 1.0))

    return model, ckpt, temperature, device


def render_oct_dashboard():
    cfg = load_config()
    st.title("👁️ RetinalVision-Calibrated: OCT Diagnostic & Clinical Triage")
    st.markdown(
        "**8-Class Retinal Pathology Classification • Post-Hoc Temperature Calibration • "
        "4-Tier Clinical Referral Triage • Multi-Method XAI**"
    )

    models_dir = cfg.paths.models_dir
    ckpts = sorted(models_dir.glob("*.pt")) if models_dir.exists() else []
    if not ckpts:
        st.warning("No trained OCT checkpoints found in `models/`. Train a model first using `python -m src.training.trainer`.")
        return

    ens_a = models_dir / "baseline_inception_v3.pt"
    ens_b = models_dir / "proposed_xception_cbam_clinical.pt"
    ensemble_available = ens_a.exists() and ens_b.exists()

    options = []
    if ensemble_available:
        options.append("Calibrated Ensemble (InceptionV3 + Xception-CBAM)")
    options.extend([p.name for p in ckpts])

    selected_opt = st.sidebar.selectbox("Select OCT Model / Ensemble", options, index=0)
    enable_occlusion = st.sidebar.checkbox("Compute Occlusion Sensitivity", value=True)
    enable_lime = st.sidebar.checkbox("Compute LIME Superpixel Map (slower)", value=False)

    if selected_opt.startswith("Calibrated Ensemble"):
        model_a, ckpt_a, temp_a, device = load_oct_checkpoint(str(ens_a))
        model_b, ckpt_b, temp_b, _ = load_oct_checkpoint(str(ens_b))
        primary_model, ckpt = model_b, ckpt_b
        st.sidebar.success(
            f"Active: **Calibrated Ensemble** | $T_{{Inc}}={temp_a:.3f}$, $T_{{CBAM}}={temp_b:.3f}$"
        )
    else:
        chosen_path = models_dir / selected_opt
        primary_model, ckpt, temperature, device = load_oct_checkpoint(str(chosen_path))
        st.sidebar.success(f"Loaded `{ckpt['model_name']}` | Temp $T={temperature:.3f}$")

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **4-Tier Clinical Referral Pathway**
    - **Urgent**: `CNV`
    - **Semi-Urgent**: `DME`
    - **Routine**: `AMD`, `DR`, `CSR`, `MH`, `DRUSEN`
    - **Observation**: `NORMAL`
    """)

    uploaded = st.file_uploader("Upload a 2D Retinal OCT B-Scan (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    try:
        tensor, rgb_uint8 = load_oct_image_for_inference(
            tmp_path,
            image_size=int(ckpt.get("image_size", cfg.data.image_size)),
            mean=tuple(ckpt["mean"]),
            std=tuple(ckpt["std"]),
        )
        tensor = tensor.to(device)

        with torch.no_grad():
            if selected_opt.startswith("Calibrated Ensemble"):
                logits_a = model_a(tensor).cpu().numpy()
                logits_b = model_b(tensor).cpu().numpy()
                cal_probs = 0.5 * (
                    apply_temperature_numpy(logits_a, temp_a)[0]
                    + apply_temperature_numpy(logits_b, temp_b)[0]
                )
            else:
                logits = primary_model(tensor).cpu().numpy()
                cal_probs = apply_temperature_numpy(logits, temperature)[0]

        triage = evaluate_clinical_triage(
            cal_probs,
            ckpt["classes"],
            entropy_threshold=cfg.triage.uncertainty_entropy_threshold,
            margin_threshold=cfg.triage.uncertainty_margin_threshold,
        )

        col1, col2 = st.columns([1, 1], gap="medium")
        with col1:
            st.subheader("1. Calibrated Diagnosis & Clinical Triage")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", triage["predicted_class"])
            m2.metric("Calibrated Confidence", f"{triage['confidence']*100:.1f}%")
            m3.metric("Norm. Entropy", f"{triage['normalized_entropy']:.3f}")

            st.markdown(
                f"""
                <div style="background-color:{triage['badge_color']};color:white;padding:10px 16px;
                            border-radius:8px;font-weight:700;font-size:1.05rem;margin:8px 0;">
                    Referral Tier: {triage['referral_tier']} — {triage['full_name']}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if triage["is_uncertain"]:
                st.warning(
                    f"⚠️ **Uncertainty Gate Triggered**: Top-2 margin `{triage['confidence_margin']:.2f}`, "
                    f"runner-up `{triage['runner_up_class']}` ({triage['runner_up_confidence']*100:.1f}%). "
                    "Recommend specialist verification."
                )
            if triage["escalation_note"]:
                st.error(triage["escalation_note"])

            st.markdown(f"**Clinical Summary:** {triage['clinical_summary']}")
            st.markdown(f"**Recommended Action:** {triage['recommended_action']}")

            prob_df = pd.DataFrame(
                [{"Class": k, "Probability (%)": round(v * 100, 2)} for k, v in triage["class_probabilities"].items()]
            ).sort_values("Probability (%)", ascending=False)
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

        with col2:
            st.subheader("2. Multi-Method Explainable AI (XAI)")
            pred_idx = ckpt["classes"].index(triage["predicted_class"])
            target_layer = get_gradcam_target_layer(primary_model, ckpt["model_name"])
            with OCTGradCAM(primary_model, target_layer) as cam:
                hm_cam = cam.generate(tensor, class_idx=pred_idx)
            gradcam_overlay = overlay_heatmap(rgb_uint8, hm_cam)

            tabs = ["Grad-CAM Overlay", "Original OCT"]
            if enable_occlusion:
                tabs.append("Occlusion Sensitivity")
            if enable_lime:
                tabs.append("LIME Superpixels")
            tab_objs = st.tabs(tabs)

            with tab_objs[0]:
                st.image(gradcam_overlay, caption="Grad-CAM Lesion Attention Overlay", use_container_width=True)
            with tab_objs[1]:
                st.image(rgb_uint8, caption="Preprocessed OCT Slice (224×224)", use_container_width=True)

            idx_tab = 2
            if enable_occlusion:
                with tab_objs[idx_tab]:
                    with st.spinner("Computing Occlusion Sensitivity..."):
                        hm_occ = compute_occlusion_sensitivity(primary_model, tensor, class_idx=pred_idx)
                    st.image(
                        overlay_heatmap(rgb_uint8, hm_occ),
                        caption="Occlusion Sensitivity Map",
                        use_container_width=True,
                    )
                idx_tab += 1

            if enable_lime:
                with tab_objs[idx_tab]:
                    with st.spinner("Computing LIME Superpixel Explanation..."):
                        lime_img, _ = compute_lime_explanation(
                            primary_model, rgb_uint8, tuple(ckpt["mean"]), tuple(ckpt["std"]), device, class_idx=pred_idx
                        )
                    st.image(lime_img, caption="LIME Positive Evidence Regions", use_container_width=True)

    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    st.set_page_config(page_title="RetinalVision-Calibrated", page_icon="👁️", layout="wide")
    render_oct_dashboard()
