import os
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify

from .face_infer import FaceRecognizer


def create_app() -> Flask:
    app = Flask(__name__)
    # Simple secret key for flash messages; override in production
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")

    classifier_path = os.environ.get(
        "FACE_CLASSIFIER_PATH", "/home/anming/Dropbox/V89Tech/face_classifier.pkl"
    )

    # Initialize recognizer once
    recognizer = FaceRecognizer(classifier_path=classifier_path)

    @app.get("/")
    def index():
        status = {
            "device": recognizer.device,
            "classifier_path": recognizer.classifier_path,
            "classifier_loaded": recognizer.classifier is not None,
        }
        return render_template("index.html", status=status)

    @app.post("/predict")
    def predict():
        if "file" not in request.files:
            flash("กรุณาเลือกไฟล์รูปภาพ (Please choose an image file)")
            return redirect(url_for("index"))
        file = request.files["file"]
        if not file or file.filename == "":
            flash("ไม่พบไฟล์ (No file selected)")
            return redirect(url_for("index"))

        try:
            img_bytes = file.read()
            result = recognizer.predict_from_bytes(img_bytes)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return render_template(
                "result.html",
                result=result,
                timestamp=timestamp,
                classifier_path=recognizer.classifier_path,
                device=recognizer.device,
            )
        except Exception as e:
            flash(f"เกิดข้อผิดพลาด: {e}")
            return redirect(url_for("index"))

    # Realtime endpoint for webcam frames (base64 data URLs)
    @app.post("/predict_frame")
    def predict_frame():
        try:
            data = request.get_json(force=True, silent=False)
            data_url = data.get("image") if isinstance(data, dict) else None
            if not data_url or not isinstance(data_url, str):
                return jsonify({"ok": False, "error": "Missing image data"}), 400

            # Expect format: data:image/jpeg;base64,XXXXX
            if "," in data_url:
                base64_str = data_url.split(",", 1)[1]
            else:
                base64_str = data_url
            import base64

            img_bytes = base64.b64decode(base64_str)
            result = recognizer.predict_from_bytes_simple(img_bytes)
            return jsonify({"ok": True, **result})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500

    return app


if __name__ == "__main__":
    # For local debug: python -m app.main
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=True)
