import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ASSETS_DIR = r"c:\Users\Taaru\OneDrive\Desktop\MIT\pdf_assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

def render_math(latex_str, filename, figsize=(5.5, 0.5), fontsize=10):
    fig = plt.figure(figsize=figsize, dpi=300)
    fig.patch.set_alpha(0.0)
    plt.axis('off')
    plt.text(0.5, 0.5, f"${latex_str}$", fontsize=fontsize, ha='center', va='center', color='#1B365D')
    out_path = os.path.join(ASSETS_DIR, filename)
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0.03, transparent=True, dpi=300)
    plt.close()
    print(f"Rendered: {filename}")

def generate_equations():
    # Eq 1: Multi-label vector
    render_math(
        r"\hat{\mathbf{y}} = [\hat{y}_{\mathrm{pneu}}, \ \hat{y}_{\mathrm{eff}}]^T = [\sigma(z_{\mathrm{pneu}}), \ \sigma(z_{\mathrm{eff}})]^T \in [0, 1]^2, \quad \sigma(z) = \frac{1}{1 + e^{-z}}",
        "eq1_multilabel.png",
        figsize=(6.2, 0.5),
        fontsize=10.5
    )
    
    # Eq 2: Hounsfield scaling
    render_math(
        r"x_{\mathrm{scaled}} = (x_{\mathrm{norm}} \times 2048) - 1024, \quad x_{\mathrm{scaled}} \in [-1024, 1024]",
        "eq2_hounsfield.png",
        figsize=(5.5, 0.45),
        fontsize=10
    )
    
    # Eq 3: Weighted BCE Loss
    render_math(
        r"\mathcal{L}_{\mathrm{BCE}} = -\frac{1}{N} \sum_{i=1}^N \sum_{c \in \{\mathrm{pneu}, \mathrm{eff}\}} \left[ w_c y_{i,c} \log(\hat{y}_{i,c}) + (1 - y_{i,c}) \log(1 - \hat{y}_{i,c}) \right]",
        "eq3_bce.png",
        figsize=(6.5, 0.6),
        fontsize=9.5
    )
    
    # Eq 4: Generalized Cross Entropy
    render_math(
        r"\mathcal{L}_{\mathrm{GCE}, c} = \frac{1 - \hat{y}_{i,c}^q}{q}, \quad q \in (0, 1] \quad (\mathrm{Proposed\ default:}\ q = 0.7)",
        "eq4_gce.png",
        figsize=(6.0, 0.5),
        fontsize=10
    )
    
    # Eq 5: Grad-CAM
    render_math(
        r"\alpha_k^c = \frac{1}{Z} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial y^c}{\partial A_{i,j}^k}, \quad L_{\mathrm{Grad-CAM}}^c = \mathrm{ReLU}\left( \sum_k \alpha_k^c A^k \right)",
        "eq5_gradcam.png",
        figsize=(6.2, 0.6),
        fontsize=10
    )

def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    fig.patch.set_facecolor('#ffffff')

    layers = [
        {"y": 80, "h": 14, "title": "Tier 1: Data Ingestion & Cohort Harmonization Layer", 
         "color": "#EFF6FF", "border": "#2563EB",
         "items": ["Chest Radiograph Repositories (DICOM / PNG / JPEG)", "CheXpert, MIMIC-CXR & Clinical Hospital Cohorts", "Strict Patient-Level Disjoint Splitting (Train/Val/Test)", "Manifest Integrity Verification & SHA-256 Hashing"]},
        
        {"y": 60, "h": 14, "title": "Tier 2: Preprocessing & Label Policy Layer", 
         "color": "#F0FDF4", "border": "#16A34A",
         "items": ["Grayscale Standardization & Aspect-Ratio Resize (224x224 / 320x320)", "Dynamic Hounsfield Attenuation Scaling: [-1024, 1024]", "Uncertain-Label Policy: U-Smooth (0.55-0.65) & U-Zeros", "Laterality-Preserving Augmentation (Rotation +/-15 deg, Jitter)"]},
        
        {"y": 40, "h": 14, "title": "Tier 3: Deep Neural Network & Multi-Target Training Layer", 
         "color": "#FEFCE8", "border": "#CA8A04",
         "items": ["DenseNet-121 Backbone (torchxrayvision Pretrained Weights)", "4 DenseBlocks (Feature Reuse) + 3 Transition Layers", "Global Average Pooling (1024-dim Latent Representation)", "Dual Classification Head: Linear(1024 -> 2) + Independent Sigmoids"]},
        
        {"y": 20, "h": 14, "title": "Tier 4: Explainable AI (XAI) & Calibration Subsystem", 
         "color": "#FEF2F2", "border": "#DC2626",
         "items": ["Dual-Pathology Grad-CAM Hook on Last Convolutional Layer (denseblock4)", "Pathology-Specific Gradient Backpropagation & Feature Weighting", "Gaussian Smoothing Filter (15x15) & Artifact Thresholding (>0.2)", "Post-Hoc Temperature Scaling for Probability Calibration"]},
        
        {"y": 0, "h": 14, "title": "Tier 5: Clinical Inference & Interactive Presentation Layer", 
         "color": "#FAF5FF", "border": "#9333EA",
         "items": ["Streamlit Real-Time Diagnostic Dashboard (`src/app.py`)", "Single-Click Radiograph Ingestion & Sub-Second Latency", "Three-Tier Triage Risk Alerts: High Risk (>=0.50), Borderline, Low Risk", "Side-by-Side Grad-CAM Heatmap Inspection (Pneumonia vs Effusion)"]}
    ]

    for l in layers:
        rect = patches.FancyBboxPatch((3, l["y"]), 94, l["h"], 
                                      boxstyle="round,pad=0.6,rounding_size=2",
                                      facecolor=l["color"], edgecolor=l["border"], 
                                      linewidth=1.8, zorder=2)
        ax.add_patch(rect)
        
        # Header text
        ax.text(5.5, l["y"] + l["h"] - 3.4, l["title"], 
                fontsize=10.5, fontweight='bold', color='#111827', zorder=3)
        
        # Items text
        sub_text = "  •  ".join(l["items"][:2]) + "\n" + "  •  ".join(l["items"][2:])
        ax.text(5.5, l["y"] + 3.2, sub_text, 
                fontsize=8.5, color='#374151', zorder=3, linespacing=1.4)

    # Clean downward arrows between layers
    for y_bottom in [80, 60, 40, 20]:
        ax.annotate('', 
                    xy=(50, y_bottom - 5.5), 
                    xytext=(50, y_bottom),
                    arrowprops=dict(facecolor='#4B5563', edgecolor='#4B5563', 
                                    width=2, headwidth=7, headlength=6, shrink=0.05),
                    zorder=4)

    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, 'system_architecture_diagram.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print("Clean architecture diagram generated.")

def generate_model_flow_diagram():
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis('off')
    fig.patch.set_facecolor('#ffffff')

    boxes = [
        {"x": 2, "y": 12, "w": 14, "h": 26, "title": "Input Radiograph\n(Frontal AP/PA)\n\n224 x 224 x 1\nRange: [-1024, 1024]", "fc": "#EFF6FF", "ec": "#2563EB"},
        {"x": 19, "y": 8, "w": 25, "h": 34, "title": "DenseNet-121 Backbone\n(torchxrayvision Pretrained)\n\n• 4 Dense Blocks (6, 12, 24, 16)\n• 3 Transition Layers\n• Dense Feature Concatenation\n• Final Conv Map: 7x7x1024", "fc": "#FEFCE8", "ec": "#CA8A04"},
        {"x": 47, "y": 14, "w": 13, "h": 22, "title": "Global Avg\nPooling (GAP)\n\n1024-dim\nFeature Vector", "fc": "#F0FDF4", "ec": "#16A34A"},
        {"x": 63, "y": 13, "w": 15, "h": 24, "title": "Dual-Target Head\n\nDropout (p=0.2)\nLinear(1024 -> 2)\n[z_pneu, z_eff]", "fc": "#FAF5FF", "ec": "#9333EA"},
        {"x": 81, "y": 27, "w": 17, "h": 17, "title": "Pneumonia Output\n\nσ(z_pneu) ∈ [0, 1]\nThreshold: 0.50\nGrad-CAM Map 1", "fc": "#FEF2F2", "ec": "#DC2626"},
        {"x": 81, "y": 6, "w": 17, "h": 17, "title": "Effusion Output\n\nσ(z_eff) ∈ [0, 1]\nThreshold: 0.50\nGrad-CAM Map 2", "fc": "#FEF2F2", "ec": "#DC2626"}
    ]

    for b in boxes:
        rect = patches.FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"],
                                      boxstyle="round,pad=0.5,rounding_size=1.5",
                                      facecolor=b["fc"], edgecolor=b["ec"], linewidth=1.6)
        ax.add_patch(rect)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"]/2, b["title"],
                ha='center', va='center', fontsize=8, fontweight='bold', color='#111827')

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(facecolor='#4B5563', edgecolor='#4B5563',
                                    width=1.5, headwidth=6, headlength=5, shrink=0.05))

    draw_arrow(16, 25, 19, 25)
    draw_arrow(44, 25, 47, 25)
    draw_arrow(60, 25, 63, 25)
    draw_arrow(78, 29, 81, 35)
    draw_arrow(78, 21, 81, 15)

    plt.tight_layout()
    out_path = os.path.join(ASSETS_DIR, 'model_pipeline_diagram.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print("Clean model flow diagram generated.")

if __name__ == "__main__":
    generate_equations()
    generate_architecture_diagram()
    generate_model_flow_diagram()
