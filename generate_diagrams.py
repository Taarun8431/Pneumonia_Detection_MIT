import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Background subtle styling
    fig.patch.set_facecolor('#ffffff')

    layers = [
        {"y": 82, "h": 14, "title": "1. Data Ingestion & Harmonization Layer", 
         "color": "#E8F0FE", "border": "#1A73E8",
         "items": ["Chest X-Ray Datasets (DICOM / JPEG / PNG)", "CheXpert & MAHE Clinical Cohorts", "Patient-Level Disjoint Splits (Train/Val/Test)", "Manifest Validation & Caching"]},
        
        {"y": 62, "h": 14, "title": "2. Preprocessing & Label Policy Layer", 
         "color": "#E6F4EA", "border": "#1E8E3E",
         "items": ["Grayscale Conversion & Aspect-Ratio Resize (224x224)", "Hounsfield Intensity Scaling ([-1024, 1024])", "Label Uncertainty Policies (U-Zeros, U-Smooth)", "Data Augmentation (Rotation +/-15 deg, Jitter)"]},
        
        {"y": 42, "h": 14, "title": "3. Deep Learning Backbone & Multi-Target Head", 
         "color": "#FEF7E0", "border": "#F9AB00",
         "items": ["DenseNet-121 (torchxrayvision Pretrained Backbone)", "DenseBlocks 1-4 with Dense Feature Reuse", "Global Average Pooling (GAP 1024-d)", "Dual-Target Head: P(Pneumonia) & P(Pleural Effusion)"]},
        
        {"y": 22, "h": 14, "title": "4. Explainable AI & Calibration Engine", 
         "color": "#FCE8E6", "border": "#D93025",
         "items": ["Grad-CAM Hook on Last Convolutional Layer (denseblock4)", "Target-Specific Backpropagation & Feature Weighting", "Gaussian Smoothing (15x15) & Noise Thresholding (>0.2)", "Temperature Scaling for Calibrated Probabilities"]},
        
        {"y": 2, "h": 14, "title": "5. Clinical Inference & Interactive Interface", 
         "color": "#F3E8FD", "border": "#9334E6",
         "items": ["Streamlit Diagnostic Dashboard (`app.py`)", "Real-Time X-Ray Upload & Dual Disease Screening", "Side-by-Side Grad-CAM Heatmap Overlay", "Decision Threshold Alerts & Clinical Risk Triage"]}
    ]

    for l in layers:
        # Box
        rect = patches.FancyBboxPatch((4, l["y"]), 92, l["h"], 
                                      boxstyle="round,pad=0.8,rounding_size=2",
                                      facecolor=l["color"], edgecolor=l["border"], 
                                      linewidth=1.8, zorder=2)
        ax.add_patch(rect)
        
        # Header text
        ax.text(6, l["y"] + l["h"] - 3.2, l["title"], 
                fontsize=10.5, fontweight='bold', color='#1F2937', zorder=3)
        
        # Items text
        sub_text = "  |  ".join(l["items"][:2]) + "\n" + "  |  ".join(l["items"][2:])
        ax.text(6, l["y"] + 3.2, sub_text, 
                fontsize=8.5, color='#374151', zorder=3, linespacing=1.4)

    # Connecting arrows
    for y_top in [82, 62, 42, 22]:
        ax.annotate('', xy=(50, y_top), xytext=(50, y_top + 0.5),
                    arrowprops=dict(arrowstyle="->", color="#4B5563", lw=2, mutation_scale=12))

    plt.tight_layout()
    plt.savefig('c:/Users/Taaru/OneDrive/Desktop/MIT/system_architecture_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Architecture diagram generated.")

def generate_model_flow_diagram():
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis('off')
    fig.patch.set_facecolor('#ffffff')

    # Draw workflow nodes
    boxes = [
        {"x": 2, "y": 14, "w": 13, "h": 22, "title": "Input Radiograph\n(Grayscale)\n224 x 224 x 1", "fc": "#E8F0FE", "ec": "#1A73E8"},
        {"x": 18, "y": 11, "w": 23, "h": 28, "title": "DenseNet-121 Backbone\n(torchxrayvision Pretrained)\n\n• 4 Dense Blocks (6, 12, 24, 16)\n• 3 Transition Layers\n• Receptive Field: 7x7x1024", "fc": "#FEF7E0", "ec": "#F9AB00"},
        {"x": 44, "y": 14, "w": 14, "h": 22, "title": "Global Average\nPooling (GAP)\n\n1024-dim Vector", "fc": "#E6F4EA", "ec": "#1E8E3E"},
        {"x": 61, "y": 14, "w": 16, "h": 22, "title": "Multi-Label Head\nLinear(1024 -> 2)\nDual Sigmoids", "fc": "#F3E8FD", "ec": "#9334E6"},
        {"x": 80, "y": 27, "w": 18, "h": 14, "title": "Target 1:\nP(Pneumonia) >= 0.5\n+ Grad-CAM Map 1", "fc": "#FCE8E6", "ec": "#D93025"},
        {"x": 80, "y": 8, "w": 18, "h": 14, "title": "Target 2:\nP(Pleural Effusion) >= 0.5\n+ Grad-CAM Map 2", "fc": "#FCE8E6", "ec": "#D93025"}
    ]

    for b in boxes:
        rect = patches.FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"],
                                      boxstyle="round,pad=0.6,rounding_size=1.5",
                                      facecolor=b["fc"], edgecolor=b["ec"], linewidth=1.6)
        ax.add_patch(rect)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"]/2, b["title"],
                ha='center', va='center', fontsize=8, fontweight='bold', color='#1F2937')

    # Draw arrows
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#374151", lw=1.8, mutation_scale=10))

    draw_arrow(15, 25, 18, 25)
    draw_arrow(41, 25, 44, 25)
    draw_arrow(58, 25, 61, 25)
    draw_arrow(77, 28, 80, 34)
    draw_arrow(77, 22, 80, 15)

    plt.tight_layout()
    plt.savefig('c:/Users/Taaru/OneDrive/Desktop/MIT/model_pipeline_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Model flow diagram generated.")

if __name__ == "__main__":
    generate_architecture_diagram()
    generate_model_flow_diagram()
