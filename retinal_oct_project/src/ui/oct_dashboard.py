"""Standalone & embeddable Streamlit Clinical Dashboard for Retinal OCT Classification & Triage."""

import html
import json
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration.temperature_scaling import apply_temperature_numpy
from src.core.config import load_config
from src.core.reproducibility import get_device
from src.core.validation import build_oct_audit_report, validate_uploaded_oct_image
from src.data.dataset import load_oct_image_for_inference
from src.models.factory import create_oct_model, get_gradcam_target_layer
from src.triage.clinical_triage import evaluate_clinical_triage
from src.xai.gradcam import OCTGradCAM, overlay_heatmap
from src.xai.lime_explainer import compute_lime_explanation
from src.xai.occlusion import compute_occlusion_sensitivity


@st.cache_resource(max_entries=2)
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
        st.warning(
            "No trained OCT checkpoints were found in `retinal_oct_project/models/`. "
            "Train checkpoints with `python -m src.training.trainer` or copy `.pt` weights into `models/` before running clinical inference."
        )
        st.markdown("---")
        st.markdown(
            "*Clinical Decision-Support Disclaimer: This AI diagnostic tool assists ophthalmic triage and is not an "
            "autonomous substitute for a board-certified ophthalmologist.*"
        )
        return

    ens_a = models_dir / "baseline_inception_v3.pt"
    ens_b = models_dir / "proposed_xception_cbam_clinical.pt"
    ensemble_available = ens_a.exists() and ens_b.exists()

    options = []
    if ensemble_available:
        options.append("Calibrated Ensemble (InceptionV3 + Xception-CBAM)")
    options.extend([p.name for p in ckpts])

    st.sidebar.header("OCT System & Calibration")
    selected_opt = st.sidebar.selectbox("Select OCT Model / Ensemble", options, index=0)
    enable_occlusion = st.sidebar.checkbox("Compute Occlusion Sensitivity", value=True)
    enable_lime = st.sidebar.checkbox("Compute LIME Superpixel Map (slower)", value=False)

    try:
        if selected_opt.startswith("Calibrated Ensemble"):
            model_a, ckpt_a, temp_a, device = load_oct_checkpoint(str(ens_a))
            model_b, ckpt_b, temp_b, _ = load_oct_checkpoint(str(ens_b))
            primary_model, ckpt = model_b, ckpt_b
            st.sidebar.caption(f"Compute Runtime: `{str(device).upper()}` | Max Upload: `20 MB`")
            st.sidebar.success(
                f"✅ Active: **Calibrated Ensemble** | $T_{{Inc}}={temp_a:.3f}$, $T_{{CBAM}}={temp_b:.3f}$"
            )
        else:
            chosen_path = models_dir / selected_opt
            primary_model, ckpt, temperature, device = load_oct_checkpoint(str(chosen_path))
            st.sidebar.caption(f"Compute Runtime: `{str(device).upper()}` | Max Upload: `20 MB`")
            st.sidebar.success(f"✅ Loaded `{ckpt['model_name']}` | Temp $T={temperature:.3f}$")
    except Exception:
        st.error("Unable to load the selected OCT model checkpoint. Verify checkpoint integrity and calibration files.")
        return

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
        st.markdown("---")
        st.markdown(
            "*Clinical Decision-Support Disclaimer: This AI diagnostic tool assists ophthalmic triage and is not an "
            "autonomous substitute for a board-certified ophthalmologist.*"
        )
        return

    raw_bytes = uploaded.getvalue()
    try:
        scan_meta = validate_uploaded_oct_image(raw_bytes)
    except ValueError as val_err:
        st.error(f"Upload validation failed: {val_err}")
        return

    if scan_meta["low_signal_warning"]:
        st.warning(
            "⚠️ **Low-Signal / Non-Diagnostic Quality Warning**: Uploaded OCT scan exhibits near-constant "
            f"intensity (std={scan_meta['intensity_std']:.2f}). Possible blink/signal dropout — please verify or retake scan."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".png" if scan_meta["format"].upper() == "PNG" else ".jpg"
        tmp_path = os.path.join(tmpdir, f"oct_input{ext}")
        with open(tmp_path, "wb") as f:
            f.write(raw_bytes)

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

                safe_color = html.escape(str(triage["badge_color"]))
                safe_tier = html.escape(str(triage["referral_tier"]))
                safe_name = html.escape(str(triage["full_name"]))
                st.markdown(
                    f"""
                    <div style="background-color:{safe_color};color:white;padding:10px 16px;
                                border-radius:8px;font-weight:700;font-size:1.05rem;margin:8px 0;">
                        Referral Tier: {safe_tier} — {safe_name}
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
                st.dataframe(prob_df, width="stretch", hide_index=True)

                json_report, txt_report = build_oct_audit_report(scan_meta, selected_opt, triage)
                dl1, dl2 = st.columns(2)
                with dl1:
                    st.download_button(
                        "📄 Export Triage Report (TXT)",
                        data=txt_report,
                        file_name=f"oct_triage_{scan_meta['scan_id']}.txt",
                        mime="text/plain",
                    )
                with dl2:
                    st.download_button(
                        "🧾 Export Structured Audit (JSON)",
                        data=json_report,
                        file_name=f"oct_triage_{scan_meta['scan_id']}.json",
                        mime="application/json",
                    )

            with col2:
                st.subheader("2. Multi-Method Explainable AI (XAI)")
                pred_idx = ckpt["classes"].index(triage["predicted_class"])
                gradcam_overlay = None
                try:
                    target_layer = get_gradcam_target_layer(primary_model, ckpt["model_name"])
                    with OCTGradCAM(primary_model, target_layer) as cam:
                        hm_cam = cam.generate(tensor, class_idx=pred_idx)
                    gradcam_overlay = overlay_heatmap(rgb_uint8, hm_cam)
                except Exception:
                    st.warning("Grad-CAM saliency could not be computed for this scan.")

                tabs = ["Grad-CAM Overlay", "Original OCT"]
                if enable_occlusion:
                    tabs.append("Occlusion Sensitivity")
                if enable_lime:
                    tabs.append("LIME Superpixels")
                tab_objs = st.tabs(tabs)

                with tab_objs[0]:
                    if gradcam_overlay is not None:
                        st.image(gradcam_overlay, caption="Grad-CAM Lesion Attention Overlay", width="stretch")
                with tab_objs[1]:
                    st.image(rgb_uint8, caption="Preprocessed OCT Slice (224×224)", width="stretch")

                idx_tab = 2
                if enable_occlusion:
                    with tab_objs[idx_tab]:
                        try:
                            with st.spinner("Computing Occlusion Sensitivity..."):
                                hm_occ = compute_occlusion_sensitivity(primary_model, tensor, class_idx=pred_idx)
                            st.image(
                                overlay_heatmap(rgb_uint8, hm_occ),
                                caption="Occlusion Sensitivity Map",
                                width="stretch",
                            )
                        except Exception:
                            st.warning("Occlusion Sensitivity calculation encountered an issue.")
                    idx_tab += 1

                if enable_lime:
                    with tab_objs[idx_tab]:
                        try:
                            with st.spinner("Computing LIME Superpixel Explanation..."):
                                lime_img, _ = compute_lime_explanation(
                                    primary_model, rgb_uint8, tuple(ckpt["mean"]), tuple(ckpt["std"]), device, class_idx=pred_idx
                                )
                            st.image(lime_img, caption="LIME Positive Evidence Regions", width="stretch")
                        except Exception:
                            st.warning("LIME Superpixel explanation encountered an issue.")

        except Exception:
            st.error("Unable to complete OCT scan analysis. Please verify the uploaded image is a valid 2D OCT slice.")

    st.markdown("---")
    st.markdown(
        "*Clinical Decision-Support Disclaimer: This AI diagnostic tool assists ophthalmic triage and is not an "
        "autonomous substitute for a board-certified ophthalmologist.*"
    )


if __name__ == "__main__":
    st.set_page_config(page_title="RetinalVision-Calibrated", page_icon="👁️", layout="wide")
    render_oct_dashboard()
