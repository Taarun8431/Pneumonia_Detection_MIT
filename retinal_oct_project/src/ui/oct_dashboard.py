"""Standalone & embeddable Streamlit Clinical Dashboard for Retinal OCT Classification & Triage."""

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
from src.ui.theme import (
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
from src.xai.gradcam import OCTGradCAM, overlay_heatmap
from src.xai.lime_explainer import compute_lime_explanation
from src.xai.occlusion import compute_occlusion_sensitivity

OCT_TIER_CRITERIA = [
    {
        "badge": "Urgent",
        "color": "#DC2626",
        "title": "CNV (Choroidal Neovascularization)",
        "desc": "Urgent retina specialist referral (<1–2 weeks) for anti-VEGF evaluation.",
    },
    {
        "badge": "Semi-Urgent",
        "color": "#EA580C",
        "title": "DME (Diabetic Macular Edema)",
        "desc": "Prompt medical retina review for intraretinal fluid & anti-VEGF/laser care.",
    },
    {
        "badge": "Routine",
        "color": "#D97706",
        "title": "AMD, DR, CSR, MH, DRUSEN",
        "desc": "Scheduled ophthalmology evaluation, Amsler/OCT tracking, and follow-up.",
    },
    {
        "badge": "Observe",
        "color": "#059669",
        "title": "NORMAL (Healthy Retinal Layers)",
        "desc": "Intact foveal contour without exudative pathology. Periodic screening.",
    },
]

OCT_DISCLAIMER = (
    "This AI diagnostic tool assists ophthalmic triage and is not an "
    "autonomous substitute for a board-certified ophthalmologist."
)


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


def render_oct_dashboard(embedded: bool = False):
    if not embedded:
        inject_clinical_theme()
        render_sidebar_brand("RetinalVision-Calibrated", "Ophthalmic OCT Triage Workstation")

    cfg = load_config()
    render_hero_header(
        eyebrow="OPHTHALMIC RETINA AI • CALIBRATED XCEPTION-CBAM + INCEPTIONV3",
        title_text="👁️ RetinalVision-Calibrated: OCT Diagnostic & Clinical Triage",
        subtitle="8-class macular OCT pathology classification with post-hoc temperature scaling, uncertainty gating, and 4-tier referral routing.",
        pills=[
            "8 Retinal Classes",
            "Post-Hoc Temp Calibration",
            "4-Tier Clinical Triage",
            "Grad-CAM + Occlusion + LIME",
            "PHI De-Identified",
        ],
    )

    models_dir = cfg.paths.models_dir
    ckpts = sorted(models_dir.glob("*.pt")) if models_dir.exists() else []
    if not ckpts:
        st.warning(
            "No trained OCT checkpoints were found in `retinal_oct_project/models/`. "
            "Train checkpoints with `python -m src.training.trainer` or copy `.pt` weights into `models/` before running clinical inference."
        )
        render_clinical_footer(OCT_DISCLAIMER)
        return

    ens_a = models_dir / "baseline_inception_v3.pt"
    ens_b = models_dir / "proposed_xception_cbam_clinical.pt"
    ensemble_available = ens_a.exists() and ens_b.exists()

    options = []
    if ensemble_available:
        options.append("Calibrated Ensemble (InceptionV3 + Xception-CBAM)")
    options.extend([p.name for p in ckpts])

    st.sidebar.markdown("**OCT System & Calibration**")
    selected_opt = st.sidebar.selectbox("Select OCT Model / Ensemble", options, index=0)
    enable_occlusion = st.sidebar.checkbox("Compute Occlusion Sensitivity", value=True)
    enable_lime = st.sidebar.checkbox("Compute LIME Superpixel Map (slower)", value=False)

    try:
        if selected_opt.startswith("Calibrated Ensemble"):
            model_a, ckpt_a, temp_a, device = load_oct_checkpoint(str(ens_a))
            model_b, ckpt_b, temp_b, _ = load_oct_checkpoint(str(ens_b))
            primary_model, ckpt = model_b, ckpt_b
            render_sidebar_runtime_tiles([
                ("Compute", str(device).upper()),
                ("Max Upload", "20 MB"),
                ("T (IncV3)", f"{temp_a:.3f}"),
                ("T (CBAM)", f"{temp_b:.3f}"),
            ])
            st.sidebar.success("✅ Calibrated Ensemble Active")
        else:
            chosen_path = models_dir / selected_opt
            primary_model, ckpt, temperature, device = load_oct_checkpoint(str(chosen_path))
            render_sidebar_runtime_tiles([
                ("Compute", str(device).upper()),
                ("Max Upload", "20 MB"),
                ("Backbone", str(ckpt["model_name"])),
                ("Temp T", f"{temperature:.3f}"),
            ])
            st.sidebar.success(f"✅ Loaded `{ckpt['model_name']}`")
    except Exception:
        st.error("Unable to load the selected OCT model checkpoint. Verify checkpoint integrity and calibration files.")
        return

    with st.sidebar.expander("📋 4-Tier Referral Criteria", expanded=False):
        render_reference_rows(OCT_TIER_CRITERIA, layout="list")

    oct_demo_root = PROJECT_ROOT.parent / "MAHE DATASET" / "retinal_oct_c8" / "clean" / "images_224" / "test"
    demo_cnv = next((oct_demo_root / "CNV").glob("*.png"), None) if oct_demo_root.exists() else None
    demo_norm = next((oct_demo_root / "NORMAL").glob("*.png"), None) if oct_demo_root.exists() else None

    # Top Row: Stable Left Ingestion Slot + Contextual Right Panel
    top_left, top_right = st.columns([1.05, 1.35], gap="large")

    with top_left:
        with st.container(border=True):
            st.markdown("#### 📥 Diagnostic Scan Ingestion")
            st.caption("JPG, JPEG, PNG up to 20 MB • Quality checks & EXIF stripping run in-memory.")
            uploaded = st.file_uploader(
                "Upload a 2D Retinal OCT B-Scan (JPG / PNG)",
                type=["jpg", "jpeg", "png"],
                key="oct_uploader",
                label_visibility="collapsed",
            )

            if uploaded is not None:
                st.session_state.pop("oct_demo_bytes", None)

            if uploaded is None and (demo_cnv is not None or demo_norm is not None):
                b1, b2 = st.columns(2)
                with b1:
                    if demo_cnv is not None and st.button("🧪 Demo Urgent CNV", width="stretch"):
                        st.session_state["oct_demo_bytes"] = demo_cnv.read_bytes()
                        st.rerun()
                with b2:
                    if demo_norm is not None and st.button("🧪 Demo Normal OCT", width="stretch"):
                        st.session_state["oct_demo_bytes"] = demo_norm.read_bytes()
                        st.rerun()
                if "oct_demo_bytes" in st.session_state:
                    if st.button("✕ Clear Active Demo OCT", width="stretch"):
                        st.session_state.pop("oct_demo_bytes", None)
                        st.rerun()

    raw_bytes = None
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
    elif "oct_demo_bytes" in st.session_state:
        raw_bytes = st.session_state["oct_demo_bytes"]

    if raw_bytes is None:
        with top_right:
            with st.container(border=True):
                st.markdown("#### 🔬 Ophthalmic System Capabilities")
                render_capability_cards(
                    [
                        {
                            "label": "Multiclass Retinal AI",
                            "value": "8 Pathologies",
                            "desc": "Detects CNV, DME, AMD, DR, CSR, MH, DRUSEN, and NORMAL B-scans.",
                            "accent": "#0F4C81",
                        },
                        {
                            "label": "Confidence Calibration",
                            "value": "ECE < 0.01",
                            "desc": "Post-hoc Temperature Scaling aligns predicted risk probabilities.",
                            "accent": "#0284C7",
                        },
                        {
                            "label": "Safety Escalation Gate",
                            "value": "4-Tier Referral",
                            "desc": "Flags ambiguous predictions when Urgent CNV or DME is runner-up.",
                            "accent": "#DC2626",
                        },
                        {
                            "label": "Multi-Method XAI",
                            "value": "3 Saliency Modes",
                            "desc": "Grad-CAM, Occlusion Sensitivity, and LIME verify lesion focus.",
                            "accent": "#059669",
                        },
                    ],
                    columns=2,
                )
                render_workflow_steps([
                    ("01", "B-Scan Gate", "20 MB / 36 MP validation & low-signal artifact checks."),
                    ("02", "Calibrated Triage", "Temperature-scaled fusion + entropy safety gating."),
                    ("03", "Lesion XAI & Audit", "Grad-CAM / Occlusion overlays & TXT/JSON export."),
                ])

        with st.container(border=True):
            st.markdown("#### 📋 4-Tier Ophthalmic Clinical Referral Matrix")
            render_reference_rows(OCT_TIER_CRITERIA, layout="grid")

        render_clinical_footer(OCT_DISCLAIMER)
        return

    try:
        scan_meta = validate_uploaded_oct_image(raw_bytes)
    except ValueError as val_err:
        st.error(f"Upload validation failed: {val_err}")
        return

    with top_right:
        with st.container(border=True):
            st.markdown("#### 🛡️ De-Identified Case Integrity & Telemetry")
            render_telemetry_bar([
                ("Scan SHA-256 ID", scan_meta["scan_id"]),
                ("Dimensions", f"{scan_meta['width']} x {scan_meta['height']} px"),
                ("Format / Size", f"{scan_meta['format']} ({scan_meta['size_bytes'] / 1024:.1f} KB)"),
                ("Calibration Model", f"{selected_opt.split('(')[0].strip()} (Std {scan_meta['intensity_std']:.1f})"),
            ])
            if scan_meta["low_signal_warning"]:
                st.warning(
                    "⚠️ **Low-Signal Quality Warning**: Near-constant pixel intensity "
                    f"(std={scan_meta['intensity_std']:.2f}). Possible blink/dropout — verify before clinical use."
                )
            else:
                st.success("✅ **Signal & Integrity Checks Passed**: EXIF & identifiers stripped in-memory.")

    with tempfile.TemporaryDirectory() as tmpdir:
        ext = ".png" if scan_meta["format"].upper() == "PNG" else ".jpg"
        tmp_path = os.path.join(tmpdir, f"oct_input{ext}")
        with open(tmp_path, "wb") as f:
            f.write(raw_bytes)

        try:
            with st.spinner("Running calibrated RetinalVision inference and saliency mapping..."):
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

            col1, col2 = st.columns([1.05, 1], gap="large")
            with col1:
                with st.container(border=True):
                    st.markdown("#### 1. Calibrated Diagnosis & Clinical Triage")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Prediction", triage["predicted_class"])
                    m2.metric("Confidence", f"{triage['confidence']*100:.1f}%")
                    m3.metric("Entropy", f"{triage['normalized_entropy']:.3f}")

                    render_verdict_banner(
                        badge_text=f"Referral Tier: {triage['referral_tier']} — {triage['full_name']}",
                        accent_color=str(triage["badge_color"]),
                        summary=str(triage["clinical_summary"]),
                        care_label="Runner-Up Differential",
                        care_value=f"{triage['runner_up_class']} ({triage['runner_up_confidence']*100:.1f}%, margin {triage['confidence_margin']:.2f})",
                        action_label="Recommended Action",
                        action_value=str(triage["recommended_action"]),
                    )

                    if triage["is_uncertain"]:
                        st.warning(
                            f"⚠️ **Uncertainty Gate Triggered**: Top-2 margin `{triage['confidence_margin']:.2f}`, "
                            f"runner-up `{triage['runner_up_class']}` ({triage['runner_up_confidence']*100:.1f}%). "
                            "Recommend specialist verification."
                        )
                    if triage["escalation_note"]:
                        st.error(triage["escalation_note"])

                    st.markdown("##### Calibrated 8-Class Probability Distribution")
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
                            width="stretch",
                        )
                    with dl2:
                        st.download_button(
                            "🧾 Export Structured Audit (JSON)",
                            data=json_report,
                            file_name=f"oct_triage_{scan_meta['scan_id']}.json",
                            mime="application/json",
                            width="stretch",
                        )

            with col2:
                with st.container(border=True):
                    st.markdown("#### 2. Multi-Method Explainable AI (XAI)")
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

    render_clinical_footer(OCT_DISCLAIMER)


if __name__ == "__main__":
    st.set_page_config(page_title="RetinalVision-Calibrated", page_icon="👁️", layout="wide")
    render_oct_dashboard(embedded=False)