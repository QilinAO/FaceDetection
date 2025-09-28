# FaceDetection Web Tester

Simple Flask web app to test a face detection + recognition pipeline using facenet-pytorch embeddings and a scikit-learn classifier (`.pkl`).

## Features
- Upload an image, detect faces (MTCNN), compute FaceNet embeddings, classify with your model
- Shows annotated image and per-face predictions
- Uses CPU by default; auto-switches to CUDA if available

## Requirements
Install Python 3.9+ and the dependencies:

```
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- facenet-pytorch will download pretrained weights for InceptionResnetV1 (first run requires internet).
- If you want to force CPU: `export CUDA_VISIBLE_DEVICES=""` before running.

## Model file
Set path to your classifier (default below):
- Default: `/home/anming/Dropbox/V89Tech/face_classifier.pkl`
- Override via env var:

```
export FACE_CLASSIFIER_PATH=/absolute/path/to/face_classifier.pkl
```

Classifier expectations:
- A scikit-learn compatible estimator saved with joblib/pickle
- Ideally exposes `classes_` so labels render nicely

## Run
```
# Development server
python -m app.main  # listens on http://0.0.0.0:8000
```

Then open the URL in your browser, upload an image, and view results.

## Project layout
- `app/main.py` — Flask app and routes
- `app/face_infer.py` — Detection/embedding/classification pipeline
- `app/templates/` — HTML templates
- `app/static/` — CSS

## Troubleshooting
- Model not found: check `FACE_CLASSIFIER_PATH`
- First run slow: downloading FaceNet weights; ensure internet is available
- No faces detected: try a larger/clearer image or good lighting
- CUDA errors: ensure PyTorch with CUDA is correctly installed or force CPU
