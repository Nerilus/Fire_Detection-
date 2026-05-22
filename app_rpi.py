"""
Serveur Flask pour Raspberry Pi 3 - Detection d'incendie (TFLite).
Le Grad-CAM n'est pas disponible avec tflite-runtime.

Usage:
    python app_rpi.py
"""
import io
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image

# tflite-runtime est beaucoup plus leger que tensorflow complet (~5 MB vs ~500 MB)
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    # Fallback si tensorflow complet est installe
    import tensorflow.lite as tflite

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 Mo max

MODEL_PATH = "fire_model_quantized.tflite"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "gif"}

print("Chargement du modele TFLite...")
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("Modele charge. Serveur pret.")


def preprocess_image(image_bytes):
    """Charge, redimensionne et normalise une image (224x224, [0,1])."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    return np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier fourni."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "Aucun fichier selectionne."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Format non supporte : .{ext}"}), 400

    image_bytes = file.read()

    try:
        img_array = preprocess_image(image_bytes)
    except Exception as e:
        return jsonify({"error": f"Impossible de lire l'image : {str(e)}"}), 400

    # --- Inference TFLite ---
    interpreter.set_tensor(input_details[0]["index"], img_array)
    interpreter.invoke()
    raw_score = float(interpreter.get_tensor(output_details[0]["index"])[0][0])

    # sigmoid ~ P(non_fire) : < 0.5 = feu detecte
    is_fire = raw_score < 0.5
    confidence = round((1.0 - raw_score if is_fire else raw_score) * 100, 1)

    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    return jsonify({
        "is_fire": is_fire,
        "label": "Feu detecte" if is_fire else "Aucun feu",
        "confidence": confidence,
        "raw_score": round(raw_score * 100, 1),
        "image_data": f"data:{mime};base64," + base64.b64encode(image_bytes).decode("utf-8"),
        "gradcam_data": None,  # Non disponible avec tflite-runtime
    })


if __name__ == "__main__":
    # debug=False obligatoire sur RPi (moins de RAM utilisee)
    app.run(debug=False, host="0.0.0.0", port=5000)
