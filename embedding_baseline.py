import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torchvision.models as models
from torchvision.models import ResNet18_Weights
from pathlib import Path

def main():
    # 1. Device Configuration (Ubuntu GPU acceleration)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # 2. Data Transformations (The ImageNet Standard)
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Load the Training Dataset (Good Bottles Only)
    data_path = Path("./data/bottle")
    if not data_path.exists():
        print("[ERROR] Dataset not found. Run 'python3 download_data.py' first!")
        return

    train_dataset = ImageFolder(root=str(data_path / "train"), transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    print(f"[DATA] Loaded {len(train_dataset)} normal images for training.")

    # 4. Initialize the Pre-trained Feature Extractor
    print("[MODEL] Loading pre-trained ResNet-18...")
    resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    
    # Strip off the final classification layer (fc)
    resnet.fc = nn.Identity() 
    resnet = resnet.to(device)
    resnet.eval() # freeze weights?

    # 5. Build the "Master Template" Memory Bank
    print("[PROCESS] Extracting features to create the perfection baseline...")
    all_embeddings = []
    
    with torch.no_grad():
        for images, _ in train_loader:
            images = images.to(device)
            embeddings = resnet(images) # Shape: [batch_size, 512]
            all_embeddings.append(embeddings)
            
    # Combine batches into a single matrix of shape [N, 512]
    all_embeddings = torch.cat(all_embeddings, dim=0)
    
    # Calculate the mathematical average vector (The Master Template)
    master_template = torch.mean(all_embeddings, dim=0)
    print(f"[STATUS] Master Template established. Shape: {master_template.shape}")

    # 6. Inference: Testing our Distance Method
    print("\n[TEST] Running validation tests on unseen bottles...")
    test_dataset = ImageFolder(root=str(data_path / "test"), transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    class_names = test_dataset.classes
    good_scores = []
    anomaly_scores = []

    with torch.no_grad():
        for image, class_id in test_loader:
            image = image.to(device)
            actual_label = class_names[class_id[0].item()]
            
            # Extract the barcode for this specific test bottle
            test_embedding = resnet(image).squeeze(0) # Shape -> [512]
            
            # Calculate Euclidean Distance (L2 Norm)
            distance = torch.norm(test_embedding - master_template, p=2).item()
            
            if actual_label == "good":
                good_scores.append(distance)
            else:
                anomaly_scores.append(distance)

    # 7. Print the Verdict
    avg_good_score = sum(good_scores) / len(good_scores) if good_scores else 0
    avg_anomaly_score = sum(anomaly_scores) / len(anomaly_scores) if anomaly_scores else 0

    print("\n=== ANALYSIS VERDICT ===")
    print(f"OK - Average Distance for PERFECT bottles: {avg_good_score:.4f}")
    print(f"FAIL - Average Distance for BROKEN bottles:  {avg_anomaly_score:.4f}")
    
    gap = avg_anomaly_score / avg_good_score if avg_good_score > 0 else 0
    print(f"METRIC - Defect Signal Multiplier: {gap:.2f}x higher distance for anomalies.")

if __name__ == "__main__":
    main()