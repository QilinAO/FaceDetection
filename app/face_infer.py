import io
import os
import base64
from typing import List, Tuple, Dict, Any

import cv2
import joblib
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1


class FaceRecognizer:
    """
    Face detection + embedding + classification pipeline.

    - Detect faces using MTCNN
    - Compute embeddings using InceptionResnetV1 (FaceNet)
    - Classify embeddings using a scikit-learn classifier loaded from .pkl
    """

    def __init__(self, classifier_path: str | None = None, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier_path = classifier_path or os.environ.get(
            "FACE_CLASSIFIER_PATH",
            "/home/anming/Dropbox/V89Tech/face_classifier.pkl",
        )

        # Initialize detectors and embedding model
        self.mtcnn = MTCNN(keep_all=True, device=self.device)
        # Pretrained weights will be downloaded on first run if not cached
        self.embedder = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        # Load classifier (scikit-learn or compatible)
        self.classifier: Any | None = None
        self.class_names: List[str] | None = None
        self.load_classifier()

    def load_classifier(self) -> None:
        try:
            self.classifier = joblib.load(self.classifier_path)
            # Try to get class names from classifier if available
            if hasattr(self.classifier, "classes_"):
                # Convert to list of str for rendering
                self.class_names = [str(c) for c in list(self.classifier.classes_)]
            else:
                self.class_names = None
        except Exception as e:
            # Keep classifier None; errors will be surfaced on predict
            self.classifier = None
            self.class_names = None
            self._last_error = f"Failed to load classifier: {e}"

    def _image_from_bytes(self, data: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return img

    def _detect_faces(self, image: Image.Image):
        """
        Returns: faces (torch.Tensor Nx3x160x160 or list of tensors), boxes (Nx4), probs (N)
        """
        faces, probs = self.mtcnn(image, return_prob=True)
        boxes = None
        # Get boxes for drawing
        if faces is not None:
            boxes, _ = self.mtcnn.detect(image)
        return faces, boxes, probs

    def _compute_embeddings(self, faces) -> np.ndarray:
        if faces is None:
            return np.zeros((0, 512), dtype=np.float32)
        with torch.no_grad():
            if isinstance(faces, torch.Tensor):
                batch = faces.to(self.device)
            else:
                # assume iterable of tensors
                if len(faces) == 0:
                    return np.zeros((0, 512), dtype=np.float32)
                batch = torch.stack(faces).to(self.device)
            embeddings = self.embedder(batch).cpu().numpy()
        return embeddings

    def _classify(self, embeddings: np.ndarray) -> Tuple[List[str], List[float]]:
        if self.classifier is None:
            raise RuntimeError(
                getattr(self, "_last_error", None)
                or f"Classifier not loaded from path: {self.classifier_path}"
            )
        if embeddings.shape[0] == 0:
            return [], []

        # Predict probabilities if available, else fall back
        labels: List[str] = []
        scores: List[float] = []
        if hasattr(self.classifier, "predict_proba"):
            proba = self.classifier.predict_proba(embeddings)
            idx = np.argmax(proba, axis=1)
            scores = proba[np.arange(len(idx)), idx].tolist()
            if self.class_names is not None:
                labels = [self.class_names[i] for i in idx]
            else:
                labels = [str(i) for i in idx]
        else:
            # Try decision_function or predict
            if hasattr(self.classifier, "decision_function"):
                dec = self.classifier.decision_function(embeddings)
                if dec.ndim == 1:
                    idx = (dec > 0).astype(int)
                    scores = np.abs(dec).tolist()
                else:
                    idx = np.argmax(dec, axis=1)
                    scores = np.max(dec, axis=1).tolist()
            else:
                idx = self.classifier.predict(embeddings)
                scores = [1.0] * len(idx)

            if self.class_names is not None:
                labels = [self.class_names[int(i)] for i in idx]
            else:
                labels = [str(int(i)) for i in idx]

        return labels, scores

    def _annotate(self, image_rgb: Image.Image, boxes: np.ndarray | None, labels: List[str], scores: List[float]) -> bytes:
        # Convert PIL RGB to BGR for OpenCV drawing
        frame = cv2.cvtColor(np.array(image_rgb), cv2.COLOR_RGB2BGR)
        if boxes is not None and len(labels) > 0:
            for i, box in enumerate(boxes):
                if box is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box]
                label = labels[i] if i < len(labels) else "?"
                score = scores[i] if i < len(scores) else 0.0
                caption = f"{label} {score:.2f}"
                color = (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    caption,
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("Failed to encode annotated image")
        return buf.tobytes()

    def _to_data_url(self, png_bytes: bytes) -> str:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def predict_from_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        image = self._image_from_bytes(image_bytes)
        faces, boxes, probs = self._detect_faces(image)
        embeddings = self._compute_embeddings(faces)
        labels, scores = self._classify(embeddings)

        annotated_png = self._annotate(image, boxes, labels, scores)
        data_url = self._to_data_url(annotated_png)

        # Structure output for UI
        predictions: List[Dict[str, Any]] = []
        if boxes is not None:
            for i, box in enumerate(boxes):
                predictions.append(
                    {
                        "box": [float(x) for x in box],
                        "label": labels[i] if i < len(labels) else "?",
                        "score": float(scores[i]) if i < len(scores) else 0.0,
                        "prob": float(probs[i]) if probs is not None and i < len(probs) else None,
                    }
                )

        return {
            "count": len(predictions),
            "image_data_url": data_url,
            "predictions": predictions,
        }

    def predict_from_bytes_simple(self, image_bytes: bytes) -> Dict[str, Any]:
        """Return predictions only (no annotated image), for realtime use."""
        image = self._image_from_bytes(image_bytes)
        faces, boxes, probs = self._detect_faces(image)
        embeddings = self._compute_embeddings(faces)
        labels, scores = self._classify(embeddings)

        predictions: List[Dict[str, Any]] = []
        if boxes is not None:
            for i, box in enumerate(boxes):
                predictions.append(
                    {
                        "box": [float(x) for x in box],
                        "label": labels[i] if i < len(labels) else "?",
                        "score": float(scores[i]) if i < len(scores) else 0.0,
                        "prob": float(probs[i]) if probs is not None and i < len(probs) else None,
                    }
                )

        return {
            "count": len(predictions),
            "predictions": predictions,
            "width": image.width,
            "height": image.height,
        }
