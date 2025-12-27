import os
import json
import random
import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from transformers import BlipProcessor, BlipForConditionalGeneration

# ============================================================================
# Configuration
# ============================================================================
ALIGNED_DIR = "aligned"
LABELS_CSV = "labels.csv"
MODEL_PATH = "resnet18_rafce.pth"

OUTPUT_JSON = "explanations.json"
OUTPUT_CSV = "explanations.csv"

GRADCAM_OUTPUT_DIR = "gradcam_outputs"
GRADCAM_SUMMARY_CSV = "gradcam_summary.csv"

NUM_CLASSES = 11
NUM_SAMPLES = 10
IMAGE_SIZE = 224  # match training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Use BLIP base model (CPU-friendly, already downloaded)
VLM_NAME = "Salesforce/blip-image-captioning-base"

# We used BLIP for image captioning to extract a textual description of the input.
# Because captioning BLIP is not instruction-tuned for facial-cue justification,
# we generate the final explanation using a rule-based cue template conditioned
# on the predicted emotion.

DEBUG_BAD_CAPTIONS_DIR = "debug_bad_captions"

print(f"Using device: {DEVICE}")

# ============================================================================
# RAF-CE Label Mapping (indices 0-10 to emotion names)
# ============================================================================
EMOTION_LABELS = {
    0: "Happily Surprised",
    1: "Happily Disgusted",
    2: "Sadly Fearful",
    3: "Sadly Angry",
    4: "Sadly Surprised",
    5: "Sadly Disgusted",
    6: "Fearfully Angry",
    7: "Fearfully Surprised",
    8: "Angrily Surprised",
    9: "Angrily Disgusted",
    10: "Disgustedly Surprised"
}

print("\n📋 RAF-CE Emotion Labels:")
for idx, name in EMOTION_LABELS.items():
    print(f"  {idx} → {name}")

# ============================================================================
# Load ResNet-18 model (same head style you used in training)
# ============================================================================
print("\n🔧 Loading trained ResNet-18 model...")
resnet = models.resnet18(weights=None)
in_features = resnet.fc.in_features
resnet.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(in_features, NUM_CLASSES)
)
resnet.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
resnet = resnet.to(DEVICE)
resnet.eval()
print(f"✓ Model loaded from {MODEL_PATH}")

# Preprocessing for ResNet (same as training)
resnet_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_emotion(image_path):
    image = Image.open(image_path).convert("RGB")
    x = resnet_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = resnet(x)
        pred = torch.argmax(logits, dim=1).item()
    return pred


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._hook_handle = None

        def _forward_hook(module, inp, out):
            self.activations = out

            def _tensor_grad_hook(grad):
                self.gradients = grad

            out.register_hook(_tensor_grad_hook)

        self._hook_handle = self.target_layer.register_forward_hook(_forward_hook)

    def remove_hooks(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def compute_cam(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """Returns (cam_01, class_idx). cam_01 is in [0,1] with shape (H, W) at target layer resolution."""
        self.model.zero_grad(set_to_none=True)
        self.gradients = None
        self.activations = None

        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM hooks did not capture activations/gradients.")

        # activations/gradients: [1, C, H, W]
        grads = self.gradients
        acts = self.activations

        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * acts).sum(dim=1, keepdim=False)  # [1, H, W]
        cam = torch.relu(cam)

        cam_np = cam.detach().cpu().numpy()[0]
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min < 1e-8:
            return np.zeros_like(cam_np, dtype=np.float32), class_idx
        cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        return cam_np.astype(np.float32), class_idx


def overlay_cam_on_image(pil_img: Image.Image, cam_01: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlay a red heatmap derived from cam_01 onto pil_img."""
    base = pil_img.convert("RGB")
    w, h = base.size

    cam_uint8 = np.uint8(np.clip(cam_01 * 255.0, 0, 255))
    heat = Image.fromarray(cam_uint8, mode="L").resize((w, h), resample=Image.BILINEAR)

    zeros = Image.new("L", (w, h), 0)
    heat_rgb = Image.merge("RGB", (heat, zeros, zeros))

    return Image.blend(base, heat_rgb, alpha=alpha)

# ============================================================================
# Load Vision-Language Model (BLIP)
# ============================================================================
print("\n🤖 Loading Vision-Language model (BLIP)...")
print(f"   Model: {VLM_NAME} (CPU-friendly)")
processor = BlipProcessor.from_pretrained(VLM_NAME)
vlm = BlipForConditionalGeneration.from_pretrained(VLM_NAME)
vlm = vlm.to(DEVICE)
vlm.eval()
print("✓ BLIP model loaded.")

def clean_text(text: str) -> str:
    if not text:
        return ""
    t = text.strip()

    # Remove common prefixes
    for prefix in ["Answer:", "answer:", "Response:", "response:"]:
        if t.startswith(prefix):
            t = t[len(prefix):].strip()

    # Sometimes the model echoes "Question: ..."
    if "Question:" in t and "Answer:" in t:
        t = t.split("Answer:", 1)[-1].strip()

    # Final cleanup
    t = " ".join(t.split())
    return t

def caption_face(pil_img: Image.Image) -> str:
    """Generate a plain visual caption of the face (no emotion reasoning)."""
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        out = vlm.generate(
            **inputs,
            max_new_tokens=30,
            num_beams=3,
            do_sample=False
        )

    caption = processor.decode(out[0], skip_special_tokens=True)
    return clean_text(caption)


RULE_BASED_CUES = {
    "Happily Surprised": (
        "Eyebrows are typically raised and the eyes look widened (surprise), while the mouth may open slightly or form a small smile (happiness)."
    ),
    "Happily Disgusted": (
        "You often see a hint of a smile or lifted mouth corners (happiness) mixed with a wrinkled nose or raised upper lip (disgust)."
    ),
    "Sadly Fearful": (
        "The brows can pull up toward the center and the gaze may look tense or widened (fear), while the mouth corners tend to droop or press together (sadness)."
    ),
    "Sadly Angry": (
        "Anger commonly shows as lowered, drawn-together eyebrows and tightened lips, while sadness can add drooping mouth corners and a heavier, downcast look."
    ),
    "Sadly Surprised": (
        "Surprise often appears with raised brows and widened eyes, but sadness can show through as softened eyelids and downturned mouth corners."
    ),
    "Sadly Disgusted": (
        "Disgust may show as a raised upper lip or nose wrinkle, while sadness may appear as reduced energy in the eyes and downturned mouth corners."
    ),
    "Fearfully Angry": (
        "Fear can widen the eyes and create visible tension, while anger is often marked by lowered, furrowed brows and a tight jaw or pressed lips."
    ),
    "Fearfully Surprised": (
        "Both fear and surprise can widen the eyes and raise the eyebrows; fear usually adds stronger muscle tension around the eyes and mouth."
    ),
    "Angrily Surprised": (
        "Surprise can lift the eyebrows and open the eyes, while anger typically adds a brow furrow and a tightened mouth or jaw tension."
    ),
    "Angrily Disgusted": (
        "Anger often appears as lowered, knitted brows and a tight jaw, while disgust commonly adds a wrinkled nose and raised upper lip."
    ),
    "Disgustedly Surprised": (
        "Surprise may show as raised brows and widened eyes, while disgust can add a nose wrinkle, raised upper lip, or a pulling-back of the mouth."
    ),
}


def rule_based_explanation(emotion_name: str) -> str:
    """Return a 1–2 sentence, generic facial-cue template for the predicted emotion."""
    return RULE_BASED_CUES.get(
        emotion_name,
        "Typical facial cues can include changes in eyebrow position, eye openness, mouth shape, and overall muscle tension consistent with the predicted emotion."
    )


def generate_explanation(image_path: str, img_name: str, emotion_name: str) -> tuple[str, str]:
    """Option B: caption the face (BLIP) + attach a rule-based emotion cue template."""
    abs_path = os.path.abspath(image_path)
    print(f"  BLIP img abs path: {abs_path}")
    assert os.path.exists(abs_path), f"Image path does not exist: {abs_path}"

    # Load image for BLIP separately (no torchvision transforms)
    pil_img = Image.open(abs_path).convert("RGB")
    print("  BLIP image size:", pil_img.size, "mode:", pil_img.mode)

    # Resize before passing to BLIP
    pil_for_blip = pil_img.resize((384, 384), Image.BICUBIC)

    caption = caption_face(pil_for_blip)

    caption_lc = caption.lower()
    if "dog" in caption_lc or "baby" in caption_lc:
        os.makedirs(DEBUG_BAD_CAPTIONS_DIR, exist_ok=True)
        debug_path = os.path.join(DEBUG_BAD_CAPTIONS_DIR, img_name)
        pil_img.save(debug_path)
        print(f"  ⚠ Saved debug image due to suspicious caption → {debug_path}")

    cues = rule_based_explanation(emotion_name)
    return caption, cues

# ============================================================================
# Load test set and sample images
# ============================================================================
print("\n📂 Loading test set from labels.csv...")
df = pd.read_csv(LABELS_CSV)
test_df = df[df["split"] == "test"].reset_index(drop=True)
print(f"Total test samples: {len(test_df)}")

sample_indices = random.sample(range(len(test_df)), min(NUM_SAMPLES, len(test_df)))
sampled = test_df.iloc[sample_indices].reset_index(drop=True)
print(f"Selected {len(sampled)} random test samples for explanation generation")

# ============================================================================
# Process images
# ============================================================================
print("\n" + "="*70)
print("🔍 Generating explanations for test images...")
print("="*70)

results = []

for i, row in sampled.iterrows():
    img_name = row["image"]
    img_path = os.path.join(ALIGNED_DIR, img_name)

    true_label = int(row["label"]) - 1
    true_emotion = EMOTION_LABELS[true_label]

    print(f"\n[{i+1}/{len(sampled)}] {img_name}")

    pred_label = predict_emotion(img_path)
    pred_emotion = EMOTION_LABELS[pred_label]

    print(f"  True: {true_emotion} ({true_label})")
    print(f"  Pred: {pred_emotion} ({pred_label})  {'✓' if pred_label == true_label else '✗'}")

    caption, cues = generate_explanation(img_path, img_name, pred_emotion)
    print(f"  Caption: {caption if caption else '[EMPTY]'}")
    print(f"  Rule-based cues: {cues}")

    results.append({
        "image": img_name,
        "true_label": true_label,
        "true_emotion": true_emotion,
        "predicted_label": pred_label,
        "predicted_emotion": pred_emotion,
        "correct": bool(pred_label == true_label),
        "caption": caption,
        "rule_based_cues": cues,
        "explanation": f"Caption: {caption}. Typical cues for {pred_emotion}: {cues}".strip()
    })

# ============================================================================
# Grad-CAM generation for the SAME sampled images
# ============================================================================
print("\n" + "="*70)
print("🔥 Generating Grad-CAM overlays...")
print("="*70)

os.makedirs(GRADCAM_OUTPUT_DIR, exist_ok=True)

target_layer = resnet.layer4[-1].conv2
gradcam = GradCAM(model=resnet, target_layer=target_layer)

gradcam_rows = []
for r in results:
    img_name = r["image"]
    img_path = os.path.join(ALIGNED_DIR, img_name)
    abs_path = os.path.abspath(img_path)
    assert os.path.exists(abs_path), f"Image path does not exist: {abs_path}"

    # Original aligned image for overlay (no transforms)
    pil_orig = Image.open(abs_path).convert("RGB")

    # ResNet input tensor (this is ONLY for ResNet/Grad-CAM)
    x = resnet_transform(pil_orig).unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)

    cam_01, pred_label = gradcam.compute_cam(x, class_idx=None)
    overlay = overlay_cam_on_image(pil_orig, cam_01, alpha=0.45)

    true_label = int(r["true_label"])
    out_name = f"{img_name}_true{true_label}_pred{pred_label}.png"
    out_path = os.path.join(GRADCAM_OUTPUT_DIR, out_name)
    overlay.save(out_path)

    # Update stored prediction fields to match recomputed pred_label (if any drift)
    r["predicted_label"] = pred_label
    r["predicted_emotion"] = EMOTION_LABELS[pred_label]
    r["correct"] = bool(pred_label == true_label)

    gradcam_rows.append({
        "image": img_name,
        "true_label": true_label,
        "pred_label": pred_label,
        "predicted_emotion": r["predicted_emotion"],
        "caption": r.get("caption", ""),
        "rule_based_cues": r.get("rule_based_cues", ""),
        "gradcam_path": out_path,
    })

gradcam.remove_hooks()

# ============================================================================
# Save results
# ============================================================================
print("\n" + "="*70)
print("💾 Saving results...")
print("="*70)

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"✓ Saved to {OUTPUT_JSON}")

pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
print(f"✓ Saved to {OUTPUT_CSV}")

pd.DataFrame(gradcam_rows).to_csv(GRADCAM_SUMMARY_CSV, index=False, encoding="utf-8")
print(f"✓ Saved Grad-CAM summary to {GRADCAM_SUMMARY_CSV}")

correct = sum(r["correct"] for r in results)
print("\n📊 Summary:")
print(f"  Samples: {len(results)}")
print(f"  Correct: {correct}/{len(results)} ({100*correct/len(results):.1f}%)")
print("\n✅ Done! Vision-LLM explanation module complete.")
