import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, 
    Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

ASSETS_DIR = r"c:\Users\Taaru\OneDrive\Desktop\MIT\pdf_assets"
WORKSPACE_DIR = r"c:\Users\Taaru\OneDrive\Desktop\MIT"

class CollegeAssignmentCanvas(canvas.Canvas):
    """
    Two-pass canvas for exact total page count, clean academic running header and footer.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        
        # Running top header for pages 2+
        if self._pageNumber > 1:
            self.setFont('Helvetica-Bold', 7.5)
            self.setFillColor(colors.HexColor('#1B365D'))
            self.drawString(54, 802, "SYSTEM DESIGN SPECIFICATION")
            self.setFont('Helvetica', 7.5)
            self.setFillColor(colors.HexColor('#4B5563'))
            self.drawRightString(541, 802, "Dual-Pathology CXR Classification: Pneumonia & Pleural Effusion")
            self.setStrokeColor(colors.HexColor('#CBD5E1'))
            self.setLineWidth(0.6)
            self.line(54, 796, 541, 796)

        # Running bottom footer for all pages
        self.setStrokeColor(colors.HexColor('#CBD5E1'))
        self.setLineWidth(0.6)
        self.line(54, 44, 541, 44)

        self.setFont('Helvetica', 7.5)
        self.setFillColor(colors.HexColor('#6B7280'))
        self.drawString(54, 32, "College Assignment Submission | Department of Computer Science & Engineering")
        self.drawRightString(541, 32, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()

def build_pdf(filename=os.path.join(WORKSPACE_DIR, "System_Design_Document.pdf")):
    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        leftMargin=54,
        rightMargin=54,
        topMargin=48,
        bottomMargin=48
    )

    styles = getSampleStyleSheet()

    # Color Palette
    C_PRIMARY = colors.HexColor('#1B365D')    # Deep Navy
    C_SECONDARY = colors.HexColor('#2B547E')  # Steel Blue
    C_TEXT = colors.HexColor('#1F2937')       # Dark Charcoal
    C_MUTED = colors.HexColor('#4B5563')      # Slate Grey
    C_BG_LIGHT = colors.HexColor('#F8FAFC')   # Light background
    C_BORDER = colors.HexColor('#E2E8F0')     # Border grey
    C_ACCENT = colors.HexColor('#2563EB')     # Blue accent

    # Typography styles
    doc_title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=C_PRIMARY,
        spaceAfter=4
    )

    doc_subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10.5,
        leading=14,
        textColor=C_SECONDARY,
        spaceAfter=10
    )

    h1_style = ParagraphStyle(
        'H1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=C_PRIMARY,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'H2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=C_SECONDARY,
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=C_TEXT,
        spaceAfter=5
    )

    bullet_style = ParagraphStyle(
        'Bullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.5,
        textColor=C_TEXT,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=0
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.8,
        leading=10.5,
        textColor=C_TEXT
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.8,
        leading=10.5,
        textColor=C_PRIMARY
    )

    caption_style = ParagraphStyle(
        'Caption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=7.5,
        leading=10,
        textColor=C_MUTED,
        alignment=1,
        spaceBefore=3,
        spaceAfter=6
    )

    story = []

    # =========================================================================
    # PAGE 1: TITLE, METADATA & SECTION 1 (PROBLEM STATEMENT)
    # =========================================================================
    banner_data = [
        [
            Paragraph("<b>COURSE ASSIGNMENT: SYSTEM DESIGN SPECIFICATION</b>", ParagraphStyle('B1', fontName='Helvetica-Bold', fontSize=8, textColor=colors.HexColor('#1E40AF'))),
            Paragraph("<b>ACADEMIC YEAR: 2026</b>", ParagraphStyle('B2', fontName='Helvetica-Bold', fontSize=8, textColor=C_MUTED, alignment=2))
        ]
    ]
    banner_table = Table(banner_data, colWidths=[330, 157])
    banner_table.setStyle(TableStyle([
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(banner_table)
    story.append(Spacer(1, 2))

    story.append(Paragraph("Multi-Disease Chest Radiograph Screening System", doc_title_style))
    story.append(Paragraph("System Design Specification for Joint Detection of Pneumonia and Pleural Effusion with Explainable AI", doc_subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_PRIMARY, spaceBefore=0, spaceAfter=6))

    # Metadata Box
    meta_data = [
        [
            Paragraph("<b>Project Domain:</b> Deep Learning & Medical Image Analysis", table_cell_style),
            Paragraph("<b>Core Model:</b> DenseNet-121 (torchxrayvision Pretrained)", table_cell_style)
        ],
        [
            Paragraph("<b>Target Pathologies:</b> Pneumonia & Pleural Effusion (Dual-Label)", table_cell_style),
            Paragraph("<b>Explainability:</b> Dual-Target Grad-CAM Localization", table_cell_style)
        ],
        [
            Paragraph("<b>Submission Format:</b> College Technical Assignment Specification", table_cell_style),
            Paragraph("<b>Deployment Stack:</b> PyTorch, OpenCV, Streamlit UI", table_cell_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[240, 247])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), C_BG_LIGHT),
        ('BOX', (0,0), (-1,-1), 0.75, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 6))

    # 1. PROBLEM STATEMENT
    story.append(Paragraph("1. Problem Statement", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=C_SECONDARY, spaceBefore=0, spaceAfter=5))

    story.append(Paragraph(
        "Chest radiography (CXR) represents the frontline imaging modality for acute respiratory triage globally. "
        "However, clinical deployment of computer-aided detection systems faces critical bottlenecks that current single-disease classifiers fail to address.",
        body_style
    ))

    story.append(Paragraph("1.1 Clinical Background & Pathological Overlap", h2_style))
    story.append(Paragraph(
        "In thoracic radiology, <b>Pneumonia</b> and <b>Pleural Effusion</b> are among the most frequent and life-threatening respiratory conditions. "
        "Pneumonia manifests as alveolar airspace inflammation, dense parenchymal consolidations, or patchy infiltrative opacities. "
        "Conversely, Pleural Effusion denotes an abnormal accumulation of pathological fluid within the pleural space, presenting as blunting "
        "of the lateral and posterior costophrenic sulci, homogeneous basilar opacities, and mediastinal shift in extensive cases. "
        "Crucially, these conditions exhibit profound clinical co-occurrence: <i>parapneumonic effusion</i> develops in approximately 20% to 40% of "
        "patients hospitalized with bacterial pneumonia. Furthermore, lower-lobe consolidative pneumonia frequently mimics, borders, or physically "
        "obscures dependent pleural fluid on standard frontal projections, necessitating joint, unified radiographic evaluation.",
        body_style
    ))

    story.append(Paragraph("1.2 Severe Limitations of Single-Disease Classifiers", h2_style))
    story.append(Paragraph(
        "The project repository originally contained a single-disease detection pipeline focused exclusively on binary classification (Normal vs. Pneumonia). "
        "In actual clinical workflows, single-disease architectures introduce severe systemic risks:",
        body_style
    ))
    story.append(Paragraph("• <b>Diagnostic Blind Spots & False Alarms:</b> When evaluated on radiographs exhibiting pleural effusion without pneumonia, a binary pneumonia detector misinterprets the basilar pleural opacity as pneumonia (a false positive) or categorizes the scan as 'normal' (a critical false negative for effusion).", bullet_style))
    story.append(Paragraph("• <b>Inability to Capture Comorbidities:</b> Mutually exclusive or isolated models cannot capture dual-pathology presentations where pneumonia triggers secondary pleural effusion, leaving clinicians without a complete diagnostic assessment.", bullet_style))
    story.append(Paragraph("• <b>Misalignment with Radiology Workflows:</b> Practicing radiologists review chest radiographs comprehensively across all major cardiopulmonary compartments. A viable AI screening system must provide multi-pathology capability.", bullet_style))

    story.append(Paragraph("1.3 Clinical Label Noise, Ambiguity, and Uncertainty in Medical Datasets", h2_style))
    story.append(Paragraph(
        "Large-scale public radiograph cohorts (e.g., CheXpert, NIH ChestX-ray14, MIMIC-CXR) derive labels using automated natural language processing (NLP) "
        "tools applied to free-text radiology reports. Consequently, between 10% and 25% of labels contain explicit uncertainty mentions "
        "('cannot exclude consolidation', 'trace pleural effusion suspected'). Forcing deep networks to treat uncertain findings as strict negative or positive "
        "labels corrupts gradients, impairs generalization on external clinical cohorts, and yields brittle decision boundaries.",
        body_style
    ))

    story.append(Paragraph("1.4 Scope and Objectives", h2_style))
    story.append(Paragraph(
        "This project expands the baseline codebase into a multi-label screening system that concurrently detects <b>Pneumonia</b> and <b>Pleural Effusion</b>. "
        "The core objectives are: (i) establish independent dual-pathology probability scores; (ii) integrate noise-robust label policies; "
        "(iii) ensure high screening sensitivity (>90%) to prevent missed critical cases; and (iv) provide pathology-specific Grad-CAM heatmaps for transparent visual audit.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: SECTION 2 (PROPOSED APPROACH & METHODOLOGY)
    # =========================================================================
    story.append(Paragraph("2. Proposed Approach & Methodology", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=C_SECONDARY, spaceBefore=0, spaceAfter=5))

    story.append(Paragraph("2.1 Independent Multi-Label Problem Formulation", h2_style))
    story.append(Paragraph(
        "Rather than framing diagnosis as a mutually exclusive softmax task, we formulate disease screening as an independent multi-label classification problem. "
        "For an input radiograph <b>x</b>, the network projects extracted visual features into two independent sigmoid probabilities:",
        body_style
    ))

    # Math Eq 1
    eq1_img = os.path.join(ASSETS_DIR, "eq1_multilabel.png")
    if os.path.exists(eq1_img):
        story.append(Spacer(1, 1))
        story.append(Image(eq1_img, width=370, height=30))
        story.append(Spacer(1, 3))

    story.append(Paragraph(
        "This formulation cleanly spans all four valid clinical patient states as structured below:",
        body_style
    ))

    states_data = [
        [Paragraph("<b>Clinical State</b>", table_header_style), Paragraph("<b>Target Vector [y_pneu, y_eff]</b>", table_header_style), Paragraph("<b>Radiographic Manifestation & Clinical Interpretation</b>", table_header_style)],
        [Paragraph("<b>1. Normal</b>", table_cell_bold), Paragraph("[0, 0]", table_cell_style), Paragraph("Clear lung fields; sharp costophrenic angles; normal cardiothoracic ratio.", table_cell_style)],
        [Paragraph("<b>2. Isolated Pneumonia</b>", table_cell_bold), Paragraph("[1, 0]", table_cell_style), Paragraph("Parenchymal consolidation or patchy air-space opacity; clear pleural sulci.", table_cell_style)],
        [Paragraph("<b>3. Isolated Effusion</b>", table_cell_bold), Paragraph("[0, 1]", table_cell_style), Paragraph("Blunting of costophrenic sulcus or basilar meniscus; no consolidative infiltrate.", table_cell_style)],
        [Paragraph("<b>4. Dual Pathology</b>", table_cell_bold), Paragraph("[1, 1]", table_cell_style), Paragraph("Parapneumonic effusion: alveolar consolidation accompanied by dependent pleural fluid.", table_cell_style)],
    ]
    states_table = Table(states_data, colWidths=[95, 110, 282])
    states_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('BOX', (0,0), (-1,-1), 0.75, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_BG_LIGHT]),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(states_table)
    story.append(Spacer(1, 5))

    story.append(Paragraph("2.2 Medical Transfer Learning with DenseNet-121", h2_style))
    story.append(Paragraph(
        "Standard convolutional networks pretrained on natural ImageNet photographs learn representations geared toward RGB edges, textures, "
        "and everyday objects. Medical radiographs, however, are single-channel, high-dynamic-range images governed by subtle grayscale attenuation values. "
        "We employ a <b>DenseNet-121</b> backbone initialized with weights pretrained on over 80,000 hospital chest radiographs (CheXpert, MIMIC-CXR, NIH) "
        "via <code>torchxrayvision</code> (`densenet121-res224-all`). DenseNet's dense connectivity promotes direct feature concatenation across layers, "
        "preserving fine parenchymal opacities and subtle pleural lines throughout the deep network without vanishing gradient degradation.",
        body_style
    ))

    story.append(Paragraph("2.3 Noise-Robust Learning & Uncertainty Policies", h2_style))
    story.append(Paragraph(
        "To manage report-derived label noise and uncertainty, our methodology integrates established principles from medical imaging literature:",
        body_style
    ))
    story.append(Paragraph("• <b>U-Smooth Policy:</b> Ambiguous labels cataloged with uncertainty (u = -1) are mapped to calibrated soft targets (y* ∈ [0.55, 0.65]), preventing the loss function from forcing artificial binary overconfidence on borderline radiographs.", bullet_style))
    story.append(Paragraph("• <b>Sensitivity-Prioritized Loss:</b> In clinical triage, missing a disease case (false negative) is far more detrimental than a false positive. We deploy Weighted Binary Cross-Entropy with positive weights w_pneu = 3.0 and w_eff = 2.5, penalizing missed findings and enforcing high screening sensitivity (>90%).", bullet_style))
    story.append(Paragraph("• <b>Generalized Cross-Entropy (GCE):</b> To bound gradients on heavily corrupted subsets, the architecture supports GCE loss L_q = (1 - p^q)/q (q ≈ 0.7), which mathematically moderates updates from noisy outlier samples.", bullet_style))

    story.append(Paragraph("2.4 Explainability via Class-Specific Grad-CAM", h2_style))
    story.append(Paragraph(
        "To provide verifiable clinical transparency, the architecture incorporates Gradient-weighted Class Activation Mapping (Grad-CAM) hooked "
        "directly into the final dense convolutional block. Because the model predicts multiple pathologies independently, Grad-CAM computes "
        "separate gradient flows for Pneumonia and Pleural Effusion. This enables clinicians to verify that Pneumonia activations localize within lung "
        "parenchyma while Pleural Effusion activations localize to the costophrenic angles and dependent pleural spaces.",
        body_style
    ))

    story.append(Paragraph("2.5 Interactive Clinical Deployment", h2_style))
    story.append(Paragraph(
        "The model is deployed through a zero-latency Streamlit clinical interface. The dashboard allows single-click radiograph ingestion, executes "
        "instant preprocessing, provides dual probability gauges, highlights borderline uncertainty bands (0.40 ≤ P < 0.50), and renders side-by-side "
        "visual heatmap overlays for immediate diagnostic support.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: SECTION 3.1 (SYSTEM DESIGN: ARCHITECTURAL OVERVIEW)
    # =========================================================================
    story.append(Paragraph("3. System Design & Architecture", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=C_SECONDARY, spaceBefore=0, spaceAfter=5))

    story.append(Paragraph("3.1 Architectural Decomposition", h2_style))
    story.append(Paragraph(
        "The system follows a modular, five-tier architecture designed for end-to-end data integrity, reproducible training, "
        "transparent explainability, and real-time clinical inference. Figure 1 illustrates the tiered architectural layout.",
        body_style
    ))

    # Embed Figure 1
    arch_img = os.path.join(ASSETS_DIR, "system_architecture_diagram.png")
    if os.path.exists(arch_img):
        story.append(Image(arch_img, width=470, height=290))
        story.append(Paragraph("Figure 1: Five-tier layered system architecture showing end-to-end processing from raw radiograph ingestion to clinical explainability and interactive inference.", caption_style))

    story.append(Spacer(1, 4))

    # Architecture Table
    arch_table_data = [
        [Paragraph("<b>Architectural Tier</b>", table_header_style), Paragraph("<b>Key Sub-modules</b>", table_header_style), Paragraph("<b>Functional Responsibility & Data Contracts</b>", table_header_style)],
        [Paragraph("<b>Tier 1: Data Ingestion</b>", table_cell_bold), Paragraph("Dataset Loaders, Manifest Validator, Split Hashing", table_cell_style), Paragraph("Ingests DICOM, PNG, and JPEG radiographs; enforces patient-level disjoint hashing to ensure zero patient data leakage across training, validation, and test cohorts.", table_cell_style)],
        [Paragraph("<b>Tier 2: Preprocessing</b>", table_cell_bold), Paragraph("Aspect Resizer, Hounsfield Scaler, Label Policy", table_cell_style), Paragraph("Standardizes images to 224x224 (and 320x320); maps pixel intensities to [-1024, 1024]; applies laterality-preserving augmentations; applies U-Smooth / U-Zeros label policies.", table_cell_style)],
        [Paragraph("<b>Tier 3: Model & Train</b>", table_cell_bold), Paragraph("DenseNet-121 Backbone, Dual-Sigmoid Head, GCE", table_cell_style), Paragraph("Extracts 1024-d dense feature representations; executes multi-label forward pass; computes weighted BCE and GCE losses with AdamW optimization and cosine decay.", table_cell_style)],
        [Paragraph("<b>Tier 4: Explainability</b>", table_cell_bold), Paragraph("Grad-CAM Hook, Gaussian Filter, Thresholding", table_cell_style), Paragraph("Hooks final convolutional layer (`denseblock4`); generates class-specific gradient activation maps; applies 15x15 Gaussian smoothing and 0.2 cutoff thresholding.", table_cell_style)],
        [Paragraph("<b>Tier 5: Presentation</b>", table_cell_bold), Paragraph("Streamlit Dashboard, CLI Runner (`app.py`, `inference.py`)", table_cell_style), Paragraph("Renders real-time web UI; presents calibrated dual-pathology gauges, three-tier risk alerts (High Risk, Borderline, Low Risk), and side-by-side visual overlays.", table_cell_style)],
    ]
    arch_table = Table(arch_table_data, colWidths=[95, 140, 252])
    arch_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('BOX', (0,0), (-1,-1), 0.75, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_BG_LIGHT]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(arch_table)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: DATA PIPELINE & MODEL ARCHITECTURE
    # =========================================================================
    story.append(Paragraph("3.2 Data Processing Pipeline & Transformation Standards", h2_style))
    story.append(Paragraph(
        "Chest radiography requires strict numerical and geometric transformations to align with pretrained medical feature extractors:",
        body_style
    ))
    story.append(Paragraph("• <b>Grayscale Standardization & Spatial Resizing:</b> Raw radiographs (AP and PA views) are converted to single-channel 2D matrices and resized to 224 × 224 pixels (with modular support for 320 × 320) using aspect-ratio preserving padding to avoid anatomical distortion.", bullet_style))
    story.append(Paragraph("• <b>Hounsfield-Equivalent Dynamic Scaling:</b> Unlike generic computer vision models requiring ImageNet normalization, <code>torchxrayvision</code> models require pixel values scaled to the medical attenuation range <b>[-1024, 1024]</b>. Images normalized to [0, 1] undergo the affine transformation:", bullet_style))

    # Math Eq 2
    eq2_img = os.path.join(ASSETS_DIR, "eq2_hounsfield.png")
    if os.path.exists(eq2_img):
        story.append(Spacer(1, 1))
        story.append(Image(eq2_img, width=320, height=22))
        story.append(Spacer(1, 2))

    story.append(Paragraph("• <b>Anatomical Laterality Constraint (Augmentation):</b> Data augmentation includes random rotations (±15°) and subtle brightness/contrast adaptation (±10%). <b>Horizontal flipping is strictly prohibited</b> during training and inference. Inverting the horizontal axis alters cardiac laterality (e.g., misrepresenting the cardiac apex, dextrocardia, and aortic knob landmarks), violating clinical safety.", bullet_style))

    story.append(Spacer(1, 3))
    story.append(Paragraph("3.3 Deep Neural Network Architecture & Multi-Target Head", h2_style))
    story.append(Paragraph(
        "The neural backbone utilizes DenseNet-121, consisting of 121 layers organized into four dense blocks interconnected by transition layers. "
        "Figure 2 illustrates the tensor dimensions, forward pooling operations, and dual classification head.",
        body_style
    ))

    # Embed Figure 2
    model_img = os.path.join(ASSETS_DIR, "model_pipeline_diagram.png")
    if os.path.exists(model_img):
        story.append(Image(model_img, width=470, height=215))
        story.append(Paragraph("Figure 2: DenseNet-121 dual-pathology network architecture detailing tensor dimensions, Global Average Pooling, multi-label linear projection, and Grad-CAM backpropagation hook.", caption_style))

    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Tensor Flow & Structural Specifications:</b><br/>"
        "1. <b>Input Tensor:</b> Grayscale radiograph matrix with shape <code>(Batch, 1, 224, 224)</code>.<br/>"
        "2. <b>Stem Convolution:</b> Initial 7×7 Conv (stride 2) followed by 3×3 MaxPooling (stride 2) yields feature map <code>(Batch, 64, 56, 56)</code>.<br/>"
        "3. <b>Dense Blocks 1 to 4:</b> Layers feature dense iterative connectivity with growth rate <i>k = 32</i> (containing 6, 12, 24, and 16 dual-layer convolution units respectively), separated by 1×1 Conv and 2×2 Average Pooling transition layers.<br/>"
        "4. <b>Final Convolutional Feature Map:</b> Output from <code>features.denseblock4</code> yields spatial tensor <code>(Batch, 1024, 7, 7)</code>.<br/>"
        "5. <b>Global Average Pooling (GAP):</b> Collapses spatial 7×7 dimensions into a 1024-dimensional feature embedding <code>(Batch, 1024)</code>.<br/>"
        "6. <b>Dual Classification Head:</b> Dropout regularization (p = 0.2) feeding a linear layer <code>nn.Linear(1024, 2)</code> produces unnormalized logits [z_pneu, z_eff]. Dual element-wise Sigmoids generate independent pathology probabilities.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: TRAINING PROTOCOL & EXPLAINABILITY (GRAD-CAM)
    # =========================================================================
    story.append(Paragraph("3.4 Training Protocol & Loss Formulation", h2_style))
    story.append(Paragraph(
        "To manage class imbalance and prioritize high clinical sensitivity, the primary loss function is formulated as a Weighted Multi-Label Binary Cross-Entropy loss:",
        body_style
    ))

    # Math Eq 3
    eq3_img = os.path.join(ASSETS_DIR, "eq3_bce.png")
    if os.path.exists(eq3_img):
        story.append(Spacer(1, 1))
        story.append(Image(eq3_img, width=390, height=32))
        story.append(Spacer(1, 2))

    story.append(Paragraph(
        "where positive class weights are configured to <b>w_pneu = 3.0</b> and <b>w_eff = 2.5</b>. This forces the model to heavily penalize false negatives, "
        "directly driving screening sensitivity to the clinical target of 90%–95%. For cohorts exhibiting substantial NLP report extraction noise, the architecture "
        "supports Generalized Cross-Entropy (GCE) loss:",
        body_style
    ))

    # Math Eq 4
    eq4_img = os.path.join(ASSETS_DIR, "eq4_gce.png")
    if os.path.exists(eq4_img):
        story.append(Spacer(1, 1))
        story.append(Image(eq4_img, width=360, height=26))
        story.append(Spacer(1, 2))

    story.append(Paragraph(
        "Optimization utilizes AdamW with an initial learning rate of 1e-4, weight decay of 1e-4, cosine learning rate decay, and automatic mixed precision (AMP). "
        "Strict patient-level splitting guarantees that no radiograph from the same patient appears across both training and test partitions.",
        body_style
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("3.5 Explainability Subsystem (Grad-CAM Implementation)", h2_style))
    story.append(Paragraph(
        "Grad-CAM visual localization is achieved by computing the gradient of the predicted class score y^c with respect to feature activation map A^k "
        "at the final convolutional block (<code>features.denseblock4</code>). Spatial global-average pooling yields importance weights α_k^c:",
        body_style
    ))

    # Math Eq 5
    eq5_img = os.path.join(ASSETS_DIR, "eq5_gradcam.png")
    if os.path.exists(eq5_img):
        story.append(Spacer(1, 1))
        story.append(Image(eq5_img, width=370, height=30))
        story.append(Spacer(1, 3))

    story.append(Paragraph(
        "The resulting coarse heatmap is refined through a dedicated four-step post-processing pipeline: (i) bilinear upsampling to the input radiograph resolution; "
        "(ii) 15×15 Gaussian kernel smoothing (σ = 0) to eliminate grid artifacts; (iii) intensity thresholding (< 0.2 zeroed) to suppress background clutter; "
        "and (iv) alpha-blending (60% Jet colormap + 40% grayscale radiograph). Figure 3 displays an empirical result generated by the system.",
        body_style
    ))

    # Embed Figure 3
    gradcam_img = os.path.join(WORKSPACE_DIR, "gradcam_result.png")
    if os.path.exists(gradcam_img):
        story.append(Image(gradcam_img, width=450, height=153))
        story.append(Paragraph("Figure 3: Empirical Grad-CAM visualization generated by the system showing raw radiograph (left), smoothed activation heatmap (center), and superimposed clinical overlay highlighting pulmonary consolidation (right).", caption_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: INFERENCE ENGINE, MODULE TABLE & SUMMARY
    # =========================================================================
    story.append(Paragraph("3.6 Inference Engine & Interactive Web Interface", h2_style))
    story.append(Paragraph(
        "The interactive deployment layer (<code>src/app.py</code> and <code>src/inference.py</code>) provides real-time clinical screening:",
        body_style
    ))
    story.append(Paragraph("• <b>Resource Caching:</b> Pretrained DenseNet weights and feature hooks are held in memory using <code>@st.cache_resource</code>, achieving sub-second inference latencies on standard CPU/GPU hardware.", bullet_style))
    story.append(Paragraph("• <b>Concurrent Dual-Pathology Metrics:</b> The diagnostic interface displays independent probability gauges for Pneumonia and Pleural Effusion simultaneously.", bullet_style))
    story.append(Paragraph("• <b>Calibrated Three-Tier Triage Alerts:</b> Predictions are categorized into actionable triage zones: (1) <b>High Risk / Positive</b> (P ≥ 0.50, Red Alert); (2) <b>Indeterminate / Borderline</b> (0.40 ≤ P < 0.50, Amber Warning prompting senior radiologist review); and (3) <b>Low Risk / Negative</b> (P < 0.40, Green Confirmation).", bullet_style))
    story.append(Paragraph("• <b>Pathology-Specific Heatmap Toggles:</b> Clinicians can toggle between the Pneumonia localization heatmap and Pleural Effusion heatmap to visually verify parenchymal versus basilar pleural involvement.", bullet_style))

    story.append(Spacer(1, 4))
    story.append(Paragraph("3.7 Software Modular Decomposition", h2_style))
    story.append(Paragraph(
        "The project repository is structured into modular components adhering to software engineering best practices. Table 2 outlines the codebase decomposition.",
        body_style
    ))

    # Module decomposition table
    module_table_data = [
        [Paragraph("<b>Script / Module</b>", table_header_style), Paragraph("<b>Inputs</b>", table_header_style), Paragraph("<b>Outputs</b>", table_header_style), Paragraph("<b>Functional Description</b>", table_header_style)],
        [Paragraph("<code>src/utils.py</code>", table_cell_bold), Paragraph("Image file path, Raw array", table_cell_style), Paragraph("Tensor (1,1,224,224), Clean array", table_cell_style), Paragraph("Handles model instantiation, checkpoint detection, grayscale conversion, and [-1024, 1024] medical scaling.", table_cell_style)],
        [Paragraph("<code>src/train.py</code>", table_cell_bold), Paragraph("Dataset directory, Hyperparameters", table_cell_style), Paragraph("Trained checkpoint weights (`.pt`)", table_cell_style), Paragraph("Fine-tunes DenseNet-121 dual-target head using weighted BCE / GCE loss with sensitivity prioritization.", table_cell_style)],
        [Paragraph("<code>src/gradcam.py</code>", table_cell_bold), Paragraph("PyTorch model, Input tensor, Target index", table_cell_style), Paragraph("Smoothed heatmap overlay (RGB array)", table_cell_style), Paragraph("Hooks last dense block, calculates target gradients, applies Gaussian smoothing (15x15) and Jet overlay.", table_cell_style)],
        [Paragraph("<code>src/inference.py</code>", table_cell_bold), Paragraph("Radiograph image path", table_cell_style), Paragraph("Console metrics, Dual-target probabilities", table_cell_style), Paragraph("Command-line inference runner for headless batch evaluation and automated verification pipelines.", table_cell_style)],
        [Paragraph("<code>src/app.py</code>", table_cell_bold), Paragraph("Uploaded radiograph (PNG/JPG/DICOM)", table_cell_style), Paragraph("Interactive browser UI, Gauges, Heatmaps", table_cell_style), Paragraph("Streamlit clinical web dashboard providing drag-and-drop upload, dual risk scores, and visual heatmap toggles.", table_cell_style)],
        [Paragraph("<code>src/evaluate.py</code>", table_cell_bold), Paragraph("Held-out test split, Model checkpoint", table_cell_style), Paragraph("Confusion matrix, Macro-AUC, F1-scores", table_cell_style), Paragraph("Computes per-label sensitivity, specificity, and ROC curves; generates and saves confusion matrix plots.", table_cell_style)],
    ]
    module_table = Table(module_table_data, colWidths=[80, 85, 115, 207])
    module_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), C_PRIMARY),
        ('BOX', (0,0), (-1,-1), 0.75, C_BORDER),
        ('INNERGRID', (0,0), (-1,-1), 0.5, C_BORDER),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, C_BG_LIGHT]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(module_table)
    story.append(Spacer(1, 8))

    # Summary Callout Box
    summary_box_data = [[
        Paragraph(
            "<b>System Design Summary & Architectural Verification:</b><br/>"
            "This system design specification expands chest radiograph AI diagnosis from single-pathology pneumonia classification "
            "into a comprehensive, noise-tolerant multi-label screening system covering both <b>Pneumonia</b> and <b>Pleural Effusion</b>. "
            "By synthesizing medical transfer learning on DenseNet-121, rigorous [-1024, 1024] dynamic scaling, noise-robust loss formulations (U-Smooth & GCE), "
            "class-specific Grad-CAM localization, and an interactive Streamlit triage dashboard, the system establishes a robust, explainable, "
            "and clinically aligned engineering foundation suitable for formal college evaluation.",
            ParagraphStyle('Summary', fontName='Helvetica', fontSize=8, leading=11.5, textColor=C_PRIMARY)
        )
    ]]
    summary_box = Table(summary_box_data, colWidths=[487])
    summary_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EFF6FF')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#3B82F6')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 9),
        ('RIGHTPADDING', (0,0), (-1,-1), 9),
    ]))
    story.append(summary_box)

    doc.build(story, canvasmaker=CollegeAssignmentCanvas)
    print(f"System design PDF successfully compiled at: {filename}")

if __name__ == "__main__":
    build_pdf()
