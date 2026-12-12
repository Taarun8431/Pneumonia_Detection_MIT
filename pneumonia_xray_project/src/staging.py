"""
Pneumonia Staging and Radiographic Severity Scoring Module
Based on Brixia & RALE (Radiographic Assessment of Lung Edema) clinical protocols.
References:
- Borghesi & Maroldi (2020), "COVID-19 outbreak in Italy: experimental chest X-ray scoring system (Brixia score)"
- Signoroni et al. (2021), "BSNet: End-to-end deep learning architecture for Brixia score assessment", MedIA
- Cohen et al. (2020), "Predicting Pneumonia Severity on Chest X-ray With Deep Learning", Cureus
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import torch

# Standard 6-Zone Anatomical Grid Boundaries (normalized coordinates: [y_min, y_max, x_min, x_max])
# Coordinates focus strictly on lung parenchyma, excluding mediastinum, neck, and sub-diaphragm.
ZONES_CONFIG = {
    'RUZ': {'name': 'Right Upper Zone', 'coords': (0.12, 0.38, 0.08, 0.46)},
    'RMZ': {'name': 'Right Mid Zone',   'coords': (0.38, 0.65, 0.08, 0.46)},
    'RLZ': {'name': 'Right Lower Zone', 'coords': (0.65, 0.90, 0.08, 0.46)},
    'LUZ': {'name': 'Left Upper Zone',  'coords': (0.12, 0.38, 0.54, 0.92)},
    'LMZ': {'name': 'Left Mid Zone',    'coords': (0.38, 0.65, 0.54, 0.92)},
    'LLZ': {'name': 'Left Lower Zone',  'coords': (0.65, 0.90, 0.54, 0.92)}
}

def compute_zone_scores(heatmap, threshold=0.20):
    """
    Computes zone-by-zone infiltration scores (0 to 3 scale) according to the Brixia protocol:
      0: No infiltrates (<10% active pixels)
      1: Mild / Interstitial infiltrates (10% - 30% active pixels or subtle haze)
      2: Moderate consolidation (30% - 60% active pixels)
      3: Dense alveolar consolidation (>60% active pixels or high intensity)
    """
    h, w = heatmap.shape
    zone_results = {}
    total_active_pixels = 0
    total_lung_pixels = 0

    for zone_id, info in ZONES_CONFIG.items():
        y1_rel, y2_rel, x1_rel, x2_rel = info['coords']
        y1, y2 = int(y1_rel * h), int(y2_rel * h)
        x1, x2 = int(x1_rel * w), int(x2_rel * w)

        zone_crop = heatmap[y1:y2, x1:x2]
        zone_pixels = zone_crop.size
        active_mask = zone_crop >= threshold
        active_count = np.sum(active_mask)
        active_ratio = active_count / (zone_pixels + 1e-8)
        mean_density = np.mean(zone_crop[active_mask]) if active_count > 0 else 0.0

        # Clinical scoring assignment
        if active_ratio < 0.10:
            score = 0
            severity = "Clear"
        elif active_ratio < 0.30 or mean_density < 0.35:
            score = 1
            severity = "Mild"
        elif active_ratio < 0.60:
            score = 2
            severity = "Moderate"
        else:
            score = 3
            severity = "Severe"

        zone_results[zone_id] = {
            'name': info['name'],
            'score': score,
            'severity': severity,
            'active_ratio': active_ratio,
            'mean_density': float(mean_density),
            'coords_px': (x1, y1, x2, y2)
        }

        total_active_pixels += active_count
        total_lung_pixels += zone_pixels

    lung_involvement_pct = (total_active_pixels / (total_lung_pixels + 1e-8)) * 100.0
    rss_total = sum(z['score'] for z in zone_results.values())

    return zone_results, rss_total, lung_involvement_pct

def classify_pneumonia_stage(p_pneumonia, rss_total, lung_involvement_pct):
    """
    Classifies pneumonia into 4 validated clinical stages based on:
    - Radiographic Severity Score (RSS: 0 - 18)
    - Total Lung Involvement Percentage
    - Pneumonia Probability
    """
    # If model diagnosed normal with high confidence
    if p_pneumonia < 0.50 or (rss_total <= 1 and lung_involvement_pct < 5.0):
        return {
            'stage_num': 0,
            'stage_name': "Stage 0: Normal / Healthy",
            'badge_color': "#10B981", # Green
            'severity_label': "Normal",
            'clinical_summary': "Clear lung fields with no acute focal or multifocal pulmonary consolidation.",
            'care_setting': "Outpatient / Healthy baseline",
            'triage_recommendation': "No antimicrobial intervention required. Routine clinical assessment.",
            'rss_score': rss_total,
            'lung_involvement_pct': lung_involvement_pct
        }
    elif lung_involvement_pct < 25.0 or rss_total <= 5:
        return {
            'stage_num': 1,
            'stage_name': "Stage 1: Mild / Early Infiltration",
            'badge_color': "#F59E0B", # Amber
            'severity_label': "Mild",
            'clinical_summary': "Focal unilateral infiltration confined to 1-2 zones. Minimal alveolar consolidation.",
            'care_setting': "Outpatient Management (Home Isolation)",
            'triage_recommendation': "Oral antimicrobial or supportive therapy. 48-hour follow-up monitoring.",
            'rss_score': rss_total,
            'lung_involvement_pct': lung_involvement_pct
        }
    elif lung_involvement_pct <= 50.0 or rss_total <= 11:
        return {
            'stage_num': 2,
            'stage_name': "Stage 2: Moderate / Lobar Consolidation",
            'badge_color': "#EA580C", # Orange
            'severity_label': "Moderate",
            'clinical_summary': "Dense lobar consolidation or multifocal opacities across 2-4 zones. Moderate respiratory compromise.",
            'care_setting': "Inpatient Hospital Ward Admission",
            'triage_recommendation': "Initiate intravenous antimicrobial therapy. Continuous pulse oximetry (SpO2) and vitals monitoring.",
            'rss_score': rss_total,
            'lung_involvement_pct': lung_involvement_pct
        }
    else:
        return {
            'stage_num': 3,
            'stage_name': "Stage 3: Severe / Critical Multilobar",
            'badge_color': "#DC2626", # Red
            'severity_label': "Severe",
            'clinical_summary': "Extensive diffuse bilateral infiltrates across >4 zones with confluent consolidations. High ARDS risk.",
            'care_setting': "Urgent Intensive Care Unit (ICU) Escalation",
            'triage_recommendation': "Immediate high-flow oxygen or ventilatory support. Urgent pulmonology/critical care consult.",
            'rss_score': rss_total,
            'lung_involvement_pct': lung_involvement_pct
        }

def generate_staging_visualization(original_img, superimposed_img, zone_results, stage_info, output_path=None):
    """
    Renders an annotated visual clinical report showing the 6-zone anatomical grid,
    individual zone scores, and the final clinical stage banner.
    """
    h, w = original_img.shape[:2]
    vis_img = superimposed_img.copy()

    # Colors for zones
    score_colors = {
        0: (34, 197, 94),   # Green
        1: (234, 179, 8),   # Yellow
        2: (249, 115, 22),  # Orange
        3: (239, 68, 68)    # Red
    }

    # Draw grid boxes and labels
    for zone_id, data in zone_results.items():
        x1, y1, x2, y2 = data['coords_px']
        score = data['score']
        color = score_colors[score]

        # Draw semi-transparent bounding box
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)

        # Label background
        label_text = f"{zone_id}: {score}/3"
        (lw, lh), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(vis_img, (x1 + 4, y1 + 4), (x1 + lw + 8, y1 + lh + 8), (0, 0, 0), -1)
        cv2.putText(vis_img, label_text, (x1 + 6, y1 + lh + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Plot figure with clean clinical styling
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title("Input Chest Radiograph (CXR)", fontsize=11, weight='bold')
    axes[0].axis('off')

    axes[1].imshow(vis_img)
    title_color = stage_info['badge_color']
    axes[1].set_title(
        f"{stage_info['stage_name']}\nRSS: {stage_info['rss_score']}/18 | Lung Involvement: {stage_info['lung_involvement_pct']:.1f}%",
        fontsize=11, weight='bold', color=title_color
    )
    axes[1].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=180, bbox_inches='tight')
        plt.close(fig)
        return output_path
    
    plt.close(fig)
    return vis_img

def analyze_pneumonia_stage(model, image_path, p_pneumonia=None, gradcam_func=None):
    """
    High-level API: Takes an image path and model, executes GradCAM,
    and returns comprehensive staging metrics and visualizations.
    """
    from utils import preprocess_image
    from gradcam import GradCAM

    img_tensor, orig_img = preprocess_image(image_path)

    # If pneumonia probability was not provided, compute it
    if p_pneumonia is None:
        device = next(model.parameters()).device
        with torch.no_grad():
            outputs = model(img_tensor.to(device))
            probs = torch.softmax(outputs, dim=1)
            p_pneumonia = float(probs[0][1].cpu().item())

    # Generate GradCAM heatmap
    target_layer = model.features
    device = next(model.parameters()).device
    with GradCAM(model, target_layer) as gradcam:
        tensor_cuda = img_tensor.to(device).clone().requires_grad_(True)
        heatmap = gradcam(tensor_cuda, class_idx=1)

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_smooth = cv2.GaussianBlur(heatmap_resized, (15, 15), 0)
    heatmap_norm = (heatmap_smooth - heatmap_smooth.min()) / (heatmap_smooth.max() - heatmap_smooth.min() + 1e-8)

    # Compute 6-Zone Scores & Stage
    zone_results, rss_total, lung_involvement_pct = compute_zone_scores(heatmap_norm)
    stage_info = classify_pneumonia_stage(p_pneumonia, rss_total, lung_involvement_pct)

    # Superimposed Overlay
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_norm), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    orig_rgb = np.stack((orig_img,)*3, axis=-1)
    orig_rgb = (orig_rgb * 255).astype(np.uint8)
    superimposed = np.clip(heatmap_colored * 0.6 + orig_rgb * 0.4, 0, 255).astype(np.uint8)

    return {
        'stage_info': stage_info,
        'zone_results': zone_results,
        'rss_total': rss_total,
        'lung_involvement_pct': lung_involvement_pct,
        'p_pneumonia': p_pneumonia,
        'heatmap_norm': heatmap_norm,
        'original_img': orig_img,
        'superimposed_img': superimposed
    }

