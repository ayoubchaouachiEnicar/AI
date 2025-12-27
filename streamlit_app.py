import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

import streamlit as st

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


# ============================================================================
# Config
# ============================================================================
ALIGNED_DIR = "aligned"
LABELS_CSV = "labels.csv"
EXPLANATIONS_CSV = "explanations.csv"
MODEL_PATH = "resnet18_rafce.pth"

NUM_CLASSES = 11
IMAGE_SIZE = 224  # must match training/test transform
DEVICE = torch.device("cpu")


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
    10: "Disgustedly Surprised",
}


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
    return RULE_BASED_CUES.get(
        emotion_name,
        "Typical facial cues can include changes in eyebrow position, eye openness, mouth shape, and overall muscle tension consistent with the predicted emotion.",
    )


# Same preprocessing used in your scripts (Resize 224 + ImageNet normalization)
RESNET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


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

    def compute_cam(self, input_tensor: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad(set_to_none=True)
        self.gradients = None
        self.activations = None

        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        grads = self.gradients
        acts = self.activations
        if grads is None or acts is None:
            raise RuntimeError("GradCAM hooks did not capture activations/gradients.")

        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * acts).sum(dim=1, keepdim=False)  # [1, H, W]
        cam = torch.relu(cam)

        cam_np = cam.detach().cpu().numpy()[0]
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min < 1e-8:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        else:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            cam_np = cam_np.astype(np.float32)

        return cam_np, class_idx


def overlay_cam_on_image(pil_img: Image.Image, cam_01: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = pil_img.convert("RGB")
    w, h = base.size

    cam_uint8 = np.uint8(np.clip(cam_01 * 255.0, 0, 255))
    heat = Image.fromarray(cam_uint8, mode="L").resize((w, h), resample=Image.BILINEAR)

    zeros = Image.new("L", (w, h), 0)
    heat_rgb = Image.merge("RGB", (heat, zeros, zeros))

    return Image.blend(base, heat_rgb, alpha=alpha)


@st.cache_resource
def load_resnet() -> nn.Module:
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(in_features, NUM_CLASSES))
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    model.to(DEVICE)
    return model


@st.cache_data
def load_test_df() -> pd.DataFrame:
    df = pd.read_csv(LABELS_CSV)
    return df[df["split"] == "test"].reset_index(drop=True)


@st.cache_data
def load_explanations_df() -> pd.DataFrame | None:
    if not os.path.exists(EXPLANATIONS_CSV):
        return None
    try:
        return pd.read_csv(EXPLANATIONS_CSV)
    except Exception:
        return None


@dataclass
class PickedImage:
    pil: Image.Image
    image_name: str  # filename for RAF images, or a synthetic name for uploads


def pick_random_test_image(test_df: pd.DataFrame) -> PickedImage:
    row = test_df.sample(1).iloc[0]
    img_name = str(row["image"])
    img_path = os.path.join(ALIGNED_DIR, img_name)
    pil = Image.open(img_path).convert("RGB")
    return PickedImage(pil=pil, image_name=img_name)


def load_uploaded_image(upload) -> PickedImage:
    pil = Image.open(upload).convert("RGB")
    # stable-ish name for lookup/logging
    name = getattr(upload, "name", "uploaded_image.jpg")
    return PickedImage(pil=pil, image_name=name)


def get_caption_and_cues_from_csv(expl_df: pd.DataFrame | None, image_name: str, emotion_name: str):
    if expl_df is None:
        return "", rule_based_explanation(emotion_name)

    if "image" not in expl_df.columns:
        return "", rule_based_explanation(emotion_name)

    match = expl_df[expl_df["image"] == image_name]
    if len(match) == 0:
        return "", rule_based_explanation(emotion_name)

    row = match.iloc[0]
    caption = str(row.get("caption", "") or "")
    cues = str(row.get("rule_based_cues", "") or "")
    if not cues.strip():
        cues = rule_based_explanation(emotion_name)
    return caption, cues


def predict_with_confidence(model: nn.Module, pil_img: Image.Image):
    x = RESNET_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        conf = float(probs[pred_idx].item())
    return pred_idx, conf


def gradcam_overlay(model: nn.Module, pil_img: Image.Image, pred_idx: int):
    # Need gradients -> no torch.no_grad
    x = RESNET_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)

    cam_engine = GradCAM(model=model, target_layer=model.layer4[-1].conv2)
    cam_01, _ = cam_engine.compute_cam(x, class_idx=pred_idx)
    cam_engine.remove_hooks()

    return overlay_cam_on_image(pil_img, cam_01, alpha=0.45)


# ============================================================================
# UI
# ============================================================================
st.set_page_config(page_title="RAF-CE Emotion Demo", layout="wide")

st.title("RAF-CE Emotion Prediction (ResNet-18 + Grad-CAM)")
st.caption("CPU-only demo. No retraining, no large model downloads.")

model = load_resnet()

# Controls
left, right = st.columns([1, 2])

with left:
    source = st.radio("Image source", ["Upload image", "Random RAF test image"], index=1)

    picked: PickedImage | None = None

    if source == "Upload image":
        upload = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
        if upload is not None:
            picked = load_uploaded_image(upload)
    else:
        test_df = load_test_df()
        if "picked_test_img" not in st.session_state:
            st.session_state["picked_test_img"] = None

        if st.button("Pick random test image") or st.session_state["picked_test_img"] is None:
            st.session_state["picked_test_img"] = pick_random_test_image(test_df)

        picked = st.session_state["picked_test_img"]
        st.write(f"Selected: {picked.image_name}")

with right:
    if picked is None:
        st.info("Select an image to run inference.")
        st.stop()

    # Prediction
    pred_idx, conf = predict_with_confidence(model, picked.pil)
    pred_emotion = EMOTION_LABELS[pred_idx]

    # Explanations lookup
    expl_df = load_explanations_df()
    caption, cues = get_caption_and_cues_from_csv(expl_df, picked.image_name, pred_emotion)

    # Grad-CAM
    overlay = gradcam_overlay(model, picked.pil, pred_idx)

    # Layout: image | prediction | grad-cam | explanation
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])

    with c1:
        st.subheader("Image")
        st.image(picked.pil, use_container_width=True)

    with c2:
        st.subheader("Prediction")
        st.markdown(f"**Emotion:** {pred_emotion}")
        st.markdown(f"**Confidence:** {conf * 100:.1f}%")

    with c3:
        st.subheader("Grad-CAM")
        st.image(overlay, use_container_width=True)

    with c4:
        st.subheader("Explanation")
        if caption.strip():
            st.markdown(f"**Caption (from explanations.csv):** {caption}")
        else:
            st.markdown("**Caption:** (not available)")
        st.markdown(f"**Rule-based cues:** {cues}")
