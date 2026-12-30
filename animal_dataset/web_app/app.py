import json
import os

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "pet_breed_model.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PET_THRESHOLD = 0.30   # checks if the image actually contains a cat or dog
CONF_THRESHOLD = 0.50  # checks if the breed prediction is clear enough

# -----------------------------
# PAGE HEADER
# -----------------------------
st.set_page_config(page_title="Pet Breed Identifier", layout="centered")

# Hide Streamlit's built-in Deploy button, triple-dot menu, and footer
st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        .stDeployButton {display: none;}
        [data-testid="stAppDeployButton"] {display: none;}
        [data-testid="stMainMenu"] {display: none;}
        [data-testid="stToolbar"] {display: none;}
        footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🐾 Cat & Dog Breed Identifier")
st.write(
    "Upload a photo or use your webcam to identify any of 37 cat and dog breeds."
)

# -----------------------------
# LOAD CLASS NAMES & TRAINED MODEL
# -----------------------------
if not os.path.isfile(CLASS_NAMES_PATH) or not os.path.isfile(MODEL_PATH):
    st.error("Trained model not found. Please run `python animal_dataset/train.py` first.")
    st.stop()

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    classes = json.load(f)


@st.cache_resource
def load_models(num_classes):
    # General pretrained ResNet18 used only to check if a cat or dog is in the photo
    pet_checker = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    pet_checker = pet_checker.to(DEVICE)
    pet_checker.eval()

    # Our trained ResNet18 model for the 37 cat and dog breeds
    breed_model = models.resnet18(weights=None)
    breed_model.fc = nn.Linear(breed_model.fc.in_features, num_classes)
    breed_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    breed_model = breed_model.to(DEVICE)
    breed_model.eval()

    return pet_checker, breed_model


pet_checker, model = load_models(len(classes))

# Same image preparation used during testing in train.py
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def format_breed(raw_name):
    # In the Oxford-IIIT Pet dataset, cat breeds start with a capital letter
    species = "Cat" if raw_name[0].isupper() else "Dog"
    pretty = raw_name.replace("_", " ").title()
    return f"{pretty} ({species})"


def is_cat_or_dog(img_tensor):
    # In ImageNet, indices 151-268 are dogs and indices 281-285 are cats
    with torch.no_grad():
        probs = torch.softmax(pet_checker(img_tensor), dim=1)[0]
    pet_prob = float(probs[151:269].sum() + probs[281:286].sum())
    return pet_prob >= PET_THRESHOLD


def predict_breed(img_pil):
    img_rgb = img_pil.convert("RGB")
    img_tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)

    # Step 1: Make sure the photo actually contains a cat or dog
    if not is_cat_or_dog(img_tensor):
        return None

    # Step 2: Predict the breed from our trained 37-breed model
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    top_probs, top_idxs = torch.topk(probs, k=3)
    return [
        (format_breed(classes[int(idx)]), float(prob))
        for prob, idx in zip(top_probs, top_idxs)
    ]


def show_prediction(img_pil):
    with st.spinner("Analyzing image..."):
        top3 = predict_breed(img_pil)

    if top3 is None:
        st.warning(
            "No cat or dog detected in this photo. "
            "Please click or upload a clearer picture of a cat or dog."
        )
        return

    best_breed, best_conf = top3[0]
    if best_conf < CONF_THRESHOLD:
        st.warning(
            "Could not clearly identify the breed. "
            "Please click or upload a clearer picture of a cat or dog."
        )
        return

    st.success(f"Predicted Breed: **{best_breed}** ({best_conf:.0%} confidence)")
    st.write("**Top 3 guesses:**")
    for rank, (breed, conf) in enumerate(top3, start=1):
        st.write(f"{rank}. {breed} — {conf:.0%}")


def decode_camera_image(camera_file):
    """Read webcam bytes using OpenCV and convert BGR -> RGB."""
    file_bytes = np.frombuffer(camera_file.getvalue(), dtype=np.uint8)
    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return None
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


# -----------------------------
# INPUT MODE SELECTION
# -----------------------------
st.write("---")
mode = st.radio(
    "Select input mode:",
    ["Upload Image", "Use Webcam"],
    index=0,
)
st.write("---")

if mode == "Upload Image":
    st.subheader("1️⃣ Upload an image of a cat or dog")
    uploaded_file = st.file_uploader(
        "Choose an image file", type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        if st.button("Predict Breed"):
            show_prediction(image)

elif mode == "Use Webcam":
    st.subheader("2️⃣ Capture from webcam")
    st.caption("Your browser will ask for camera permission when you open this mode.")
    camera_photo = st.camera_input("Take a picture of a cat or dog")
    if camera_photo is not None:
        image = decode_camera_image(camera_photo)
        if image is None:
            st.error("Could not read the captured image. Please try again.")
        else:
            show_prediction(image)
