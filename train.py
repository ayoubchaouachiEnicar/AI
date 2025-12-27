import os
import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm

# ============================================================================
# Configuration
# ============================================================================
ALIGNED_DIR = "aligned"
LABELS_CSV = "labels.csv"
MODEL_SAVE_PATH = "resnet18_rafce.pth"

NUM_CLASSES = 11
BATCH_SIZE = 32
NUM_EPOCHS = 15  # Increased for better convergence
LEARNING_RATE = 3e-4  # Slightly higher initial LR
WARMUP_EPOCHS = 2  # Gradual warmup
IMAGE_SIZE = 256  # Larger images capture more facial details

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================================================
# Load labels.csv and verify dataset
# ============================================================================
print("\n📂 Loading labels.csv...")
df = pd.read_csv(LABELS_CSV)

print(f"Total samples: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")

# Split into train and test
train_df = df[df['split'] == 'train'].reset_index(drop=True)
test_df = df[df['split'] == 'test'].reset_index(drop=True)

print(f"\n📊 Dataset Statistics:")
print(f"  Train samples: {len(train_df)}")
print(f"  Test samples: {len(test_df)}")
print(f"  Unique labels: {sorted(df['label'].unique())}")

# Verify label range
assert df['label'].min() >= 1 and df['label'].max() <= 11, "Labels should be in range 1..11"
print(f"  Label range: {df['label'].min()} to {df['label'].max()}")

# Check if all images exist
print("\n🔍 Verifying image files...")
missing_count = 0
for _, row in df.iterrows():
    img_path = os.path.join(ALIGNED_DIR, row['image'])
    if not os.path.exists(img_path):
        print(f"⚠️  Missing: {img_path}")
        missing_count += 1

if missing_count == 0:
    print(f"✓ All {len(df)} images found in {ALIGNED_DIR}/")
else:
    print(f"⚠️  Warning: {missing_count} images are missing!")

# ============================================================================
# Compute class weights (handles imbalance -> improves Macro F1)
# ============================================================================
print("\n⚖️  Computing class weights from training set...")

# Convert labels 1..11 -> 0..10
train_labels_0based = (train_df["label"].values - 1)

counts = np.bincount(train_labels_0based, minlength=NUM_CLASSES).astype(np.float32)
print("  Train class counts (0..10):", counts.tolist())

# Inverse-frequency weights (normalized)
weights = 1.0 / (counts + 1e-6)
weights = weights / weights.mean()  # average weight ~ 1
class_weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

print("  Class weights (0..10):", weights.round(3).tolist())

# ============================================================================
# Dataset class
# ============================================================================
class RAFCEDataset(Dataset):
    def __init__(self, dataframe, aligned_dir, transform=None):
        """
        Args:
            dataframe: DataFrame with columns ['split', 'image', 'label'] where label is 1..11
            aligned_dir: directory containing aligned images
            transform: torchvision transforms
        """
        self.df = dataframe.reset_index(drop=True)
        self.aligned_dir = aligned_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image']
        label = int(row['label'])
        
        img_path = os.path.join(self.aligned_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Convert label from 1..11 to 0..10
        label = label - 1
        
        return image, label

# ============================================================================
# Data transforms
# ============================================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),  # Increased rotation
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # More augmentation
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),  # Stronger jitter
    transforms.RandomGrayscale(p=0.1),  # Occasional grayscale for robustness
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),  # Cutout/erasing augmentation
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ============================================================================
# Create datasets and dataloaders
# ============================================================================
print("\n📦 Creating datasets and dataloaders...")
train_dataset = RAFCEDataset(train_df, ALIGNED_DIR, transform=train_transform)
test_dataset = RAFCEDataset(test_df, ALIGNED_DIR, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"  Train batches: {len(train_loader)}")
print(f"  Test batches: {len(test_loader)}")

# ============================================================================
# Build model
# ============================================================================
print("\n🏗️  Building ResNet-18 model...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Replace final layer with dropout for better generalization
in_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(in_features, NUM_CLASSES)
)

model = model.to(DEVICE)
print(f"  Model loaded on {DEVICE}")
print(f"  Final layer: Dropout(0.5) -> Linear({in_features}, {NUM_CLASSES})")

# ============================================================================
# Loss, optimizer, scheduler
# ============================================================================
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

# Warmup + Cosine annealing for stable training
def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    return 1.0

warmup_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS)

print(f"  Loss: CrossEntropyLoss with class weights + label smoothing (0.1)")
print(f"  Optimizer: AdamW (lr={LEARNING_RATE}, weight_decay=1e-4)")
print(f"  Scheduler: {WARMUP_EPOCHS} epoch warmup + Cosine annealing")

# ============================================================================
# Training loop
# ============================================================================
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    return running_loss / len(dataloader.dataset)

def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    
    return accuracy, macro_f1, all_labels, all_preds

# ============================================================================
# Main training
# ============================================================================
print("\n" + "="*70)
print("🚀 Starting training...")
print("="*70)

best_f1 = 0.0
best_acc = 0.0

for epoch in range(NUM_EPOCHS):
    print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]  (LR={optimizer.param_groups[0]['lr']:.6f})")
    
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    test_acc, test_f1, test_labels, test_preds = evaluate(model, test_loader, DEVICE)
    
    print(f"  Train Loss: {train_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f} (best: {best_acc:.4f})")
    print(f"  Test Macro F1: {test_f1:.4f} (best: {best_f1:.4f})")
    
    # Save best model based on F1 score
    if test_f1 > best_f1:
        best_f1 = test_f1
        best_acc = test_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✓ Model saved!")
    
    # Learning rate scheduling with warmup
    if epoch < WARMUP_EPOCHS:
        warmup_scheduler.step()
    else:
        scheduler.step()

print("\n" + "="*70)
print("✅ Training complete!")
print("="*70)

# ============================================================================
# Final evaluation with confusion matrix
# ============================================================================
print("\n📊 Final Evaluation on Test Set:")
print("Loading best model...")
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))

test_acc, test_f1, test_labels, test_preds = evaluate(model, test_loader, DEVICE)

print(f"\n  Final Test Accuracy: {test_acc:.4f}")
print(f"  Final Test Macro F1: {test_f1:.4f}")

print("\n📈 Confusion Matrix (rows=true, cols=predicted):")
cm = confusion_matrix(test_labels, test_preds)

print("\nLabel indices (0-10 represent original labels 1-11):")
print("    ", "  ".join([f"{i:3d}" for i in range(NUM_CLASSES)]))
for i, row in enumerate(cm):
    print(f"{i:3d} ", "  ".join([f"{val:3d}" for val in row]))

print(f"\n✓ Model weights saved to: {MODEL_SAVE_PATH}")
print("\nDone! 🎉")
