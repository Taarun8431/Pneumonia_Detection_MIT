import torch
import torchxrayvision as xrv
import os
import sys
from utils import get_model, preprocess_image
from staging import analyze_pneumonia_stage

def run_inference(image_path_arg=None):
    # Define functionality to find an image
    test_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', 'test')
    
    if image_path_arg and os.path.exists(image_path_arg):
        image_path = image_path_arg
    else:
        # Try to find an image in NORMAL or PNEUMONIA folders
        image_path = None
        for root, dirs, files in os.walk(test_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(root, file)
                    break
            if image_path:
                break
            
    if not image_path:
        print("No images found in datasets/test/. Please add images to run inference.")
        print(f"Searched in: {test_dir}")
        print(f"Usage: python src/inference.py [optional_path_to_image]")
        return

    print(f"Running inference on: {image_path}")
    
    # Load model
    print("Loading model...")
    model = get_model()
    
    # Preprocess image
    img_tensor, original_img = preprocess_image(image_path)
    
    # Run inference
    with torch.no_grad():
        outputs = model(img_tensor)
    
    # Process results
    if outputs.shape[1] == 2:
        probs = torch.softmax(outputs, dim=1)[0].detach().numpy()
        p_normal = float(probs[0])
        p_pneumonia = float(probs[1])
        print(f"\n" + "="*45)
        print("       DIAGNOSTIC PREDICTION RESULTS")
        print("="*45)
        print(f"Normal Probability:    {p_normal * 100:.2f}%")
        print(f"Pneumonia Probability: {p_pneumonia * 100:.2f}%")
        if p_pneumonia > 0.5:
            print("Clinical Verdict:      ⚠️  PNEUMONIA DETECTED")
        else:
            print("Clinical Verdict:      ✅  NORMAL")
            
        # Execute Staging & Radiographic Severity Analysis
        print("\n" + "="*45)
        print("  PNEUMONIA STAGING & SEVERITY ASSESSMENT")
        print("  (Brixia & RALE Clinical Protocol)")
        print("="*45)
        staging_res = analyze_pneumonia_stage(model, image_path, p_pneumonia=p_pneumonia)
        stg = staging_res['stage_info']
        print(f"Severity Stage:        {stg['stage_name']}")
        print(f"Severity Index (RSS):  {stg['rss_score']}/18 points")
        print(f"Lung Area Involved:    {stg['lung_involvement_pct']:.1f}% of lung field")
        print(f"Pathology Summary:     {stg['clinical_summary']}")
        print(f"Care Setting:          {stg['care_setting']}")
        print(f"Triage Pathway:        {stg['triage_recommendation']}")
        
        print("\nAnatomical 6-Zone Score Grid:")
        for zid, zd in staging_res['zone_results'].items():
            print(f"  [{zid}] {zd['name']:<18}: {zd['score']}/3 ({zd['severity']:<8}) - Area: {zd['active_ratio']*100:.1f}%")
        print("="*45)
    else:
        probs = torch.sigmoid(outputs)[0].detach().numpy()
        results = dict(zip(model.pathologies, probs))
        if "Pneumonia" in results:
            p_score = results["Pneumonia"]
            print(f"\n--- Multi-label Results ---")
            print(f"Pneumonia Probability: {p_score * 100:.2f}%")
            print("\nTop detected pathologies:")
            sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
            for name, score in sorted_results[:5]:
                print(f"{name}: {score:.4f}")
        else:
            print("Pneumonia class not found in model pathologies.")
            print("Available pathologies:", model.pathologies)

if __name__ == "__main__":
    img_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_inference(img_arg)
