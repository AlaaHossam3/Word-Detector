# ⚡ Word Detector — YOLO11 OCR

An interactive Optical Character Recognition (OCR) application powered by YOLO11s and Streamlit. The application detects individual characters in images and reconstructs them into editable, machine-readable text.

## ✨ Features

- Character-level object detection across 75 classes.
- Recognition of uppercase letters, lowercase letters, digits and punctuation.
- Bounding box visualization for detected characters.
- Multiline text reconstruction and automatic word spacing.
- Editable OCR output and text file export.
- Character confidence scores and inference timing.
- Interactive, user-friendly Streamlit interface.

## 🧠 Model and methodology

The application uses a custom-trained YOLO11s object detection model trained on the [WordDetectAlpha1 dataset](https://universe.roboflow.com/wordalpha03/worddetectalpha1), version 4, from Roboflow.

The training configuration uses 30 epochs, an image size of 640 pixels, a batch size of 16 and pretrained YOLO11s weights. Horizontal and vertical flipping are disabled to preserve character orientation.

The OCR pipeline follows these steps:

1. Upload a text image.
2. Detect individual characters using YOLO11s.
3. Convert predicted class labels into their corresponding characters.
4. Group characters into lines and sort them from left to right.
5. Estimate word spacing from bounding box gaps.
6. Display and export the reconstructed text.

## 📁 Repository structure

```text
YOLO11-Word-Detector/
├── app.py             # Streamlit application
├── best.pt            # Trained YOLO11s model weights
├── requirements.txt   # Python dependencies
├── packages.txt       # Linux system dependencies
├── .gitignore         # Git exclusion rules
└── README.md          # Project documentation
```

## 🚀 Run locally

Clone or download the repository, open a terminal in the project folder, and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure `best.pt` is in the same directory as `app.py`, and that the model path in `app.py` points to that file.

Launch the application:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## ☁️ Streamlit deployment

Deploy using [Streamlit Community Cloud](https://share.streamlit.io/). Connect your GitHub repository, select the appropriate branch, and set the main file path to `app.py`. Grant access to the repository if it is private.

## 📷 Recommended input

For best results, upload a JPG, JPEG, PNG or WEBP image containing **1–3 words on a white background**. Use clear, dark, horizontal printed English text and crop unnecessary margins.

Examples: `Hello`, `Good Morning`, `AI is fun`.

## ⚠️ Limitations

- Recognition may be affected by low resolution, unusual fonts or visually similar characters.
- Word spacing and line grouping are estimated using geometric heuristics.
- Handwriting, complex backgrounds and full-page documents are outside the intended scope.
- The application preserves the model's predictions without automatic spelling or capitalization correction.
- Detection confidence is not equivalent to OCR accuracy. Final OCR error-rate metrics are not reported here.

## 🛠️ Technologies

Python · Ultralytics YOLO11 · PyTorch · Streamlit · NumPy · Pandas · Pillow · OpenCV · Roboflow

---

Developed as a computer vision project demonstrating character-level object detection and OCR text reconstruction.
