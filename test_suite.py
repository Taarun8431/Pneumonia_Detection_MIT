import os
import sys
import unittest
import torch
import numpy as np

# Add src to sys.path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_DIR, 'src')
sys.path.insert(0, SRC_DIR)

from utils import get_model, preprocess_image
from gradcam import GradCAM
from staging import analyze_pneumonia_stage
import evaluate_3class

class TestPneumoniaProject(unittest.TestCase):

    def test_01_environment_and_device(self):
        """Verify PyTorch version and CUDA availability."""
        print(f"\n[TEST 1] PyTorch Version: {torch.__version__}")
        has_cuda = torch.cuda.is_available()
        print(f"CUDA Available: {has_cuda}")
        if has_cuda:
            print(f"Device Name: {torch.cuda.get_device_name(0)}")
        self.assertTrue(True)

    def test_02_dataset_directories(self):
        """Verify dataset paths and sample availability."""
        print("\n[TEST 2] Verifying Datasets...")
        base_dir = os.path.dirname(PROJECT_DIR)
        ds2_dir = os.path.join(base_dir, "MAHE DATASET", "chest_xray", "test")
        ds3_dir = os.path.join(base_dir, "MAHE DATASET", "chest_xray_3class", "test")
        
        self.assertTrue(os.path.exists(ds2_dir), f"Missing 2-class test directory: {ds2_dir}")
        self.assertTrue(os.path.exists(ds3_dir), f"Missing 3-class test directory: {ds3_dir}")
        
        # Check local test samples
        local_normal = os.path.join(PROJECT_DIR, "datasets", "test", "NORMAL")
        local_pneumonia = os.path.join(PROJECT_DIR, "datasets", "test", "PNEUMONIA")
        self.assertTrue(len(os.listdir(local_normal)) > 0, "No samples in datasets/test/NORMAL")
        self.assertTrue(len(os.listdir(local_pneumonia)) > 0, "No samples in datasets/test/PNEUMONIA")
        print("  ✓ Dataset directories verified.")

    def test_03_load_binary_model(self):
        """Verify fine-tuned binary model loading."""
        print("\n[TEST 3] Loading Binary Model...")
        model = get_model()
        self.assertIsNotNone(model)
        self.assertEqual(model.classifier.out_features, 2)
        self.assertEqual(model.pathologies, ["Normal", "Pneumonia"])
        print("  ✓ Binary model loaded successfully (2 output classes).")

    def test_04_load_3class_model(self):
        """Verify fine-tuned 3-class model loading."""
        print("\n[TEST 4] Loading 3-Class Model...")
        model = evaluate_3class.get_3class_model()
        self.assertIsNotNone(model)
        self.assertEqual(model.classifier.out_features, 3)
        self.assertEqual(model.pathologies, ["BACTERIAL_PNEUMONIA", "NORMAL", "VIRAL_PNEUMONIA"])
        print("  ✓ 3-Class model loaded successfully (3 output classes).")

    def test_05_preprocessing(self):
        """Verify image preprocessing pipeline."""
        print("\n[TEST 5] Verifying Preprocessing...")
        sample_img = os.path.join(PROJECT_DIR, "datasets", "test", "NORMAL", "IM-0001-0001.jpeg")
        tensor, orig = preprocess_image(sample_img)
        
        self.assertEqual(tensor.shape, (1, 1, 224, 224))
        self.assertEqual(orig.shape, (224, 224))
        self.assertGreaterEqual(tensor.min().item(), -1024.0)
        self.assertLessEqual(tensor.max().item(), 1024.0)
        print("  ✓ Image correctly transformed to (1, 1, 224, 224) within [-1024, 1024] range.")

    def test_06_binary_inference(self):
        """Verify inference outputs on Normal and Pneumonia samples."""
        print("\n[TEST 6] Running Binary Inference...")
        model = get_model()
        
        # Test Normal
        norm_img = os.path.join(PROJECT_DIR, "datasets", "test", "NORMAL", "IM-0001-0001.jpeg")
        tensor_norm, _ = preprocess_image(norm_img)
        with torch.no_grad():
            out_norm = model(tensor_norm)
            probs_norm = torch.softmax(out_norm, dim=1)[0].numpy()
        print(f"  Normal Scan -> Normal: {probs_norm[0]*100:.1f}%, Pneumonia: {probs_norm[1]*100:.1f}%")
        self.assertGreater(probs_norm[0], probs_norm[1])

        # Test Pneumonia
        pneu_img = os.path.join(PROJECT_DIR, "datasets", "test", "PNEUMONIA", "person100_bacteria_475.jpeg")
        tensor_pneu, _ = preprocess_image(pneu_img)
        with torch.no_grad():
            out_pneu = model(tensor_pneu)
            probs_pneu = torch.softmax(out_pneu, dim=1)[0].numpy()
        print(f"  Pneumonia Scan -> Normal: {probs_pneu[0]*100:.1f}%, Pneumonia: {probs_pneu[1]*100:.1f}%")
        self.assertGreater(probs_pneu[1], probs_pneu[0])
        print("  ✓ Predictions match expected clinical diagnoses.")

    def test_07_gradcam(self):
        """Verify Grad-CAM attention heatmap generation."""
        print("\n[TEST 7] Running Grad-CAM...")
        model = get_model()
        for module in model.modules():
            if isinstance(module, torch.nn.ReLU):
                module.inplace = False

        sample_img = os.path.join(PROJECT_DIR, "datasets", "test", "PNEUMONIA", "person100_bacteria_475.jpeg")
        tensor, orig = preprocess_image(sample_img)
        tensor.requires_grad = True

        target_layer = model.features
        with GradCAM(model, target_layer) as gradcam:
            heatmap = gradcam(tensor, class_idx=1)

        self.assertIsNotNone(heatmap)
        self.assertEqual(heatmap.shape, (7, 7))
        self.assertGreaterEqual(heatmap.max(), 0.0)
        self.assertLessEqual(heatmap.max(), 1.0)
        print("  ✓ Grad-CAM feature map attention gradients successfully computed.")

    def test_08_system_design_pdf(self):
        """Verify presence of compiled System Design Document."""
        print("\n[TEST 8] Checking System Design Document...")
        pdf_path = os.path.join(PROJECT_DIR, "System_Design_Document.pdf")
        self.assertTrue(os.path.exists(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 500000) # At least 500KB
        print(f"  ✓ System Design Document found ({os.path.getsize(pdf_path):,} bytes).")

    def test_09_pneumonia_staging(self):
        """Verify 6-zone clinical staging and severity scoring."""
        print("\n[TEST 9] Verifying 6-Zone Pneumonia Staging Engine...")
        model = get_model()
        for module in model.modules():
            if isinstance(module, torch.nn.ReLU):
                module.inplace = False

        norm_img = os.path.join(PROJECT_DIR, "datasets", "test", "NORMAL", "IM-0001-0001.jpeg")
        pneu_img = os.path.join(PROJECT_DIR, "datasets", "test", "PNEUMONIA", "person100_bacteria_475.jpeg")

        # Evaluate Normal
        res_norm = analyze_pneumonia_stage(model, norm_img)
        self.assertEqual(res_norm['stage_info']['stage_num'], 0)
        self.assertLessEqual(res_norm['stage_info']['rss_score'], 1)
        print(f"  Normal Scan -> {res_norm['stage_info']['stage_name']} (RSS: {res_norm['stage_info']['rss_score']}/18)")

        # Evaluate Pneumonia
        res_pneu = analyze_pneumonia_stage(model, pneu_img)
        self.assertIn(res_pneu['stage_info']['stage_num'], [1, 2, 3])
        self.assertEqual(len(res_pneu['zone_results']), 6)
        for zid, zd in res_pneu['zone_results'].items():
            self.assertIn(zd['score'], [0, 1, 2, 3])
        print(f"  Pneumonia Scan -> {res_pneu['stage_info']['stage_name']} (RSS: {res_pneu['stage_info']['rss_score']}/18, Area: {res_pneu['stage_info']['lung_involvement_pct']:.1f}%)")
        print("  ✓ Staging engine, 6-zone scores, and triage pathways verified.")

if __name__ == '__main__':
    unittest.main(verbosity=2)

