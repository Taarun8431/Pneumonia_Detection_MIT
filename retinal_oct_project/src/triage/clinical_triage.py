"""4-Tier Retinal Referral Triage, Uncertainty Gate, and Clinical Penalty Scoring."""

from typing import Dict, List
import numpy as np


TIER_ORDER = ["Urgent", "Semi-Urgent", "Routine", "Observation"]

DISEASE_INFO = {
    "CNV": {
        "full_name": "Choroidal Neovascularization",
        "referral_tier": "Urgent",
        "clinical_summary": "Abnormal subretinal neovascular membrane with potential exudation/hemorrhage; high risk of rapid central vision loss.",
        "recommended_action": "Urgent retina specialist referral (<1–2 weeks) for anti-VEGF evaluation.",
        "badge_color": "#DC2626",
    },
    "DME": {
        "full_name": "Diabetic Macular Edema",
        "referral_tier": "Semi-Urgent",
        "clinical_summary": "Intraretinal cystoid fluid accumulation and macular thickening secondary to diabetic microangiopathy.",
        "recommended_action": "Semi-urgent medical retina review for focal laser / anti-VEGF management.",
        "badge_color": "#EA580C",
    },
    "AMD": {
        "full_name": "Age-Related Macular Degeneration",
        "referral_tier": "Routine",
        "clinical_summary": "Macular RPE degeneration / atrophic or exudative changes affecting central visual acuity.",
        "recommended_action": "Routine ophthalmology follow-up, Amsler grid monitoring, and AREDS2/imaging correlation.",
        "badge_color": "#D97706",
    },
    "DR": {
        "full_name": "Diabetic Retinopathy",
        "referral_tier": "Routine",
        "clinical_summary": "Diabetic retinal microvascular pathology; screen closely for progression to DME or proliferative disease.",
        "recommended_action": "Routine diabetic eye clinic referral and glycemic/fundus correlation.",
        "badge_color": "#D97706",
    },
    "CSR": {
        "full_name": "Central Serous Retinopathy",
        "referral_tier": "Routine",
        "clinical_summary": "Localized serous detachment of the neurosensory retina due to subretinal fluid leakage.",
        "recommended_action": "Routine medical retina assessment; monitor spontaneous resolution or chronicity.",
        "badge_color": "#D97706",
    },
    "MH": {
        "full_name": "Macular Hole",
        "referral_tier": "Routine",
        "clinical_summary": "Partial- or full-thickness anatomical defect in the foveal retina.",
        "recommended_action": "Routine vitreoretinal surgical consultation for OCT staging and repair candidacy.",
        "badge_color": "#D97706",
    },
    "DRUSEN": {
        "full_name": "Drusen (Early Dry AMD Marker)",
        "referral_tier": "Routine",
        "clinical_summary": "Sub-RPE deposits along Bruch's membrane indicating early dry AMD risk.",
        "recommended_action": "Routine monitoring, lifestyle counseling, and baseline OCT tracking.",
        "badge_color": "#2563EB",
    },
    "NORMAL": {
        "full_name": "Normal Retina",
        "referral_tier": "Observation",
        "clinical_summary": "Intact foveal contour and continuous retinal layers without detectable fluid or membrane pathology.",
        "recommended_action": "Observation only; routine periodic eye screening as clinically indicated.",
        "badge_color": "#10B981",
    },
}


def compute_normalized_entropy(probs: np.ndarray) -> float:
    """Compute Shannon entropy normalized to [0, 1] across K classes."""
    p = np.clip(probs, 1e-12, 1.0)
    entropy = -float(np.sum(p * np.log(p)))
    max_entropy = float(np.log(len(p)))
    return entropy / max_entropy if max_entropy > 0 else 0.0


def evaluate_clinical_triage(
    probs: np.ndarray,
    classes: List[str],
    entropy_threshold: float = 0.55,
    margin_threshold: float = 0.20,
) -> Dict:
    """Produce clinical diagnosis, 4-tier referral recommendation, and uncertainty flag."""
    sorted_idx = np.argsort(probs)[::-1]
    top1_idx, top2_idx = int(sorted_idx[0]), int(sorted_idx[1])

    pred_class = classes[top1_idx]
    second_class = classes[top2_idx]
    p_top1 = float(probs[top1_idx])
    p_top2 = float(probs[top2_idx])
    margin = p_top1 - p_top2
    norm_entropy = compute_normalized_entropy(probs)

    uncertain = (norm_entropy >= entropy_threshold) or (margin <= margin_threshold)
    info = DISEASE_INFO[pred_class]

    # Risk-aware escalation: if uncertain and CNV/DME is runner-up with substantial probability, flag clinician review
    tier = info["referral_tier"]
    escalation_note = None
    if uncertain and second_class in {"CNV", "DME"} and p_top2 >= 0.20:
        escalation_note = (
            f"Borderline uncertainty (margin={margin:.2f}, entropy={norm_entropy:.2f}) "
            f"with non-trivial {second_class} probability ({p_top2*100:.1f}%). Prioritize specialist review."
        )

    return {
        "predicted_class": pred_class,
        "full_name": info["full_name"],
        "confidence": p_top1,
        "runner_up_class": second_class,
        "runner_up_confidence": p_top2,
        "confidence_margin": margin,
        "normalized_entropy": norm_entropy,
        "is_uncertain": uncertain,
        "referral_tier": tier,
        "badge_color": info["badge_color"],
        "clinical_summary": info["clinical_summary"],
        "recommended_action": info["recommended_action"],
        "escalation_note": escalation_note,
        "class_probabilities": {c: float(probs[i]) for i, c in enumerate(classes)},
    }


def compute_clinical_penalty_score(
    y_true_classes: List[str],
    y_pred_classes: List[str],
    tier_mapping: Dict[str, List[str]],
    penalty_matrix: Dict[str, List[int]],
) -> Dict:
    """Compute De Fauw et al.-inspired average & total clinical misclassification penalty."""
    class_to_tier = {}
    for tier, members in tier_mapping.items():
        for m in members:
            class_to_tier[m.upper()] = tier

    tier_to_idx = {t: i for i, t in enumerate(TIER_ORDER)}
    total_penalty = 0
    tier_confusions = np.zeros((4, 4), dtype=int)

    for yt, yp in zip(y_true_classes, y_pred_classes):
        tt = class_to_tier[yt.upper()]
        pt = class_to_tier[yp.upper()]
        tier_confusions[tier_to_idx[tt], tier_to_idx[pt]] += 1
        total_penalty += penalty_matrix[tt][tier_to_idx[pt]]

    n = max(len(y_true_classes), 1)
    return {
        "total_penalty_points": int(total_penalty),
        "average_penalty_per_scan": float(total_penalty / n),
        "tier_confusion_matrix": tier_confusions.tolist(),
        "tier_labels": TIER_ORDER,
    }
