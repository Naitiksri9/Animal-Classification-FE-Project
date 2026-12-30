# 🐾 Cat & Dog Breed Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Decoding-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)

A web application that identifies **37 cat and dog breeds** (12 cat breeds and 25 dog breeds) from an uploaded photo or a live webcam snapshot. Built with **PyTorch (ResNet18)**, **OpenCV**, and **Streamlit** using the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (**7,390 images**).

---

## ✨ Features

- **37-Breed Classification:** Recognizes 12 cat breeds and 25 dog breeds, showing whether the pet is a **Cat** or **Dog**.
- **2-Step Pet Detection Check:** Uses a pretrained ImageNet ResNet18 gate before breed prediction so non-pet photos (such as human faces or everyday objects) are politely rejected instead of misclassified as a breed.
- **Upload & Live Webcam Modes:**
  - **Upload Image** — supports `JPG`, `JPEG`, and `PNG` files.
  - **Use Webcam** — prompts browser camera permission (works locally and on deployed public links) and decodes frames with **OpenCV** (`cv2.imdecode` + `BGR → RGB`).
- **Top-3 Predictions with Confidence Scores:** Displays the best prediction along with the top 3 closest breed guesses (with a clarity warning for low-confidence photos).
- **Clean UI:** Minimal viewer toolbar with developer menus hidden.

---

## 📊 Performance

Evaluated on **1,478 unseen test images** (80/20 stratified split from 7,390 total images):

| Metric | Score |
|---|---|
| **Top-1 Accuracy** (exact #1 guess) | **85.2%** |
| **Top-3 Accuracy** (right breed in top 3 guesses) | **97.0%** |
| **Pet Gate Recall** (real cat/dog photos passed) | **97.0%** (194/200 sample) |

*Training setup:* Fine-tuned `ResNet18` (ImageNet weights) for **6 epochs** with `Adam` (`lr=0.0003`), `CrossEntropyLoss`, batch size `32`, `RandomCrop(224)`, and `RandomHorizontalFlip()`.

---

## 📁 Project Structure

```text
animal-classification-fe-project/
├── .streamlit/
│   └── config.toml                 # Minimal toolbar configuration
├── animal_dataset/
│   ├── train.py                    # Fine-tunes ResNet18 on all 37 breeds
│   ├── model/
│   │   ├── pet_breed_model.pth     # Saved trained model weights (~42.8 MB)
│   │   └── class_names.json        # Ordered list of all 37 breed names
│   └── web_app/
│       └── app.py                  # Streamlit web app (Upload + Webcam)
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Naitiksri9/Animal-Classification-FE-Project.git
   cd Animal-Classification-FE-Project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the web app:**
   *(The trained model is already included, so you can run the app right away.)*
   ```bash
   streamlit run animal_dataset/web_app/app.py
   ```

4. *(Optional)* **Retrain the model yourself:**
   Place the extracted Oxford-IIIT Pet images inside `animal_dataset/animal_dataset_raw/images/` and run:
   ```bash
   python animal_dataset/train.py
   ```

---

## ☁️ Deploy on Streamlit Community Cloud (Free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** and select `Naitiksri9/Animal-Classification-FE-Project` (`main` branch).
3. Set **Main file path** to `animal_dataset/web_app/app.py`.
4. Click **Deploy**. Both **Upload Image** and **Use Webcam** (via browser camera permission) work on the live link.

---

## 🐶🐱 Supported Breeds (37)

**Cats (12):**
Abyssinian, Bengal, Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian, Ragdoll, Russian Blue, Siamese, Sphynx

**Dogs (25):**
American Bulldog, American Pit Bull Terrier, Basset Hound, Beagle, Boxer, Chihuahua, English Cocker Spaniel, English Setter, German Shorthaired, Great Pyrenees, Havanese, Japanese Chin, Keeshond, Leonberger, Miniature Pinscher, Newfoundland, Pomeranian, Pug, Saint Bernard, Samoyed, Scottish Terrier, Shiba Inu, Staffordshire Bull Terrier, Wheaten Terrier, Yorkshire Terrier

---

## 🛠 Tech Stack

- **Deep Learning:** PyTorch, torchvision (ResNet18)
- **Image Processing:** OpenCV, Pillow, NumPy
- **Data Splitting:** scikit-learn
- **Web Interface:** Streamlit

---

## 📝 License & Dataset Credit

Dataset: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi et al., 2012).
