from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
import os
import tempfile

app = Flask(__name__)
CORS(app)

# Load model once at startup
MODEL_PATH = os.environ.get("MODEL_PATH", "bee_model.pkl")
model = pickle.load(open(MODEL_PATH, "rb"))

# =============================================================
#  THRESHOLDS  (tune these for your hardware / recordings)
# =============================================================
#
#  3-TIER SYSTEM:
#
#  TIER 1 — STRESS  (RMS dB threshold)
#    Loud YouTube demo sounds / external disturbances are MUCH louder
#    than a real ESP32 hive recording.  Anything above STRESS_DB_THRESHOLD
#    is flagged as "Stress" before the ML model even runs.
#    Typical hive audio: -40 dB to -20 dB
#    YouTube demo / stress audio: -15 dB to 0 dB
#    Default threshold: -12 dB  ← change via STRESS_DB_THRESHOLD env var
#
#  TIER 2 — QUEENLESS  (ML model, MFCC[0] > -498.98)
#    Trained DecisionTree says Alert → shown as Queenless
#
#  TIER 3 — HEALTHY   (ML model, MFCC[0] <= -498.98)
#    Queen present, normal hum
# =============================================================

STRESS_DB_THRESHOLD = float(os.environ.get("STRESS_DB_THRESHOLD", "-12.0"))


def extract_features(file_path):
    """MFCC features — identical to train_model.py"""
    import librosa  # lazy import to reduce startup memory
    audio, sr = librosa.load(
        file_path,
        duration=3,
        sr=16000,           # lower sample rate = less memory
        res_type='kaiser_fast',
        mono=True           # force mono = less memory
    )
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=5)
    return np.mean(mfcc.T, axis=0), audio, sr


def compute_acoustics(audio, sr):
    import librosa  # lazy import
    rms    = np.sqrt(np.mean(audio ** 2))
    rms_db = float(librosa.amplitude_to_db(np.array([rms]))[0])
    zcr    = float(np.mean(librosa.feature.zero_crossing_rate(audio)))
    spec   = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
    return {"rms_db": round(rms_db, 2), "zcr": round(zcr, 6), "spectral_centroid": round(spec, 2)}


def classify(features, acoustics):
    rms_db = acoustics["rms_db"]

    # TIER 1 — STRESS
    if rms_db >= STRESS_DB_THRESHOLD:
        return {
            "prediction":   "Stress",
            "status_class": "stress",
            "tier":         "threshold",
            "confidence":   {},
            "message": (
                f"🚨 High-intensity sound detected! "
                f"Audio level {rms_db} dB exceeds stress threshold ({STRESS_DB_THRESHOLD} dB). "
                "Possible causes: external disturbance, predator attack, or colony in acute distress. "
                "Inspect the hive immediately."
            ),
        }

    # TIER 2 & 3 — ML MODEL
    feat_2d    = features.reshape(1, -1)
    prediction = model.predict(feat_2d)[0]

    try:
        proba      = model.predict_proba(feat_2d)[0]
        confidence = {cls: round(float(p) * 100, 1) for cls, p in zip(model.classes_, proba)}
    except Exception:
        confidence = {}

    if prediction == "Healthy":
        return {
            "prediction":   "Healthy",
            "status_class": "healthy",
            "tier":         "model",
            "confidence":   confidence,
            "message":      "🐝 Hive sounds normal. Queen presence detected. Colony is active and healthy.",
        }
    else:
        return {
            "prediction":   "Queenless",
            "status_class": "alert",
            "tier":         "model",
            "confidence":   confidence,
            "message": (
                "⚠️ Abnormal sound pattern detected! Possible queenlessness. "
                "The hive may have lost its queen. "
                "Inspect for eggs or brood immediately."
            ),
        }


# =============================================================
#  ROUTES
# =============================================================

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "Bee Hive ML API running ✅",
        "thresholds": {"stress_db": STRESS_DB_THRESHOLD}
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["file"]
    allowed    = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    ext        = os.path.splitext(audio_file.filename)[1].lower()

    if ext not in allowed:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 400

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        features, audio, sr = extract_features(tmp_path)
        acoustics            = compute_acoustics(audio, sr)
        result               = classify(features, acoustics)
        return jsonify({**result, "acoustics": acoustics, "filename": audio_file.filename})
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500
    finally:
        os.unlink(tmp_path)


@app.route("/debug", methods=["POST"])
def debug():
    """
    Upload any audio file to see its raw acoustic measurements.
    Use this to calibrate STRESS_DB_THRESHOLD for your recordings.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    audio_file = request.files["file"]
    ext        = os.path.splitext(audio_file.filename)[1].lower()

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        features, audio, sr = extract_features(tmp_path)
        acoustics            = compute_acoustics(audio, sr)
        return jsonify({
            "filename":         audio_file.filename,
            "acoustics":        acoustics,
            "mfcc_0":           round(float(features[0]), 4),
            "stress_threshold": STRESS_DB_THRESHOLD,
            "would_be_stress":  acoustics["rms_db"] >= STRESS_DB_THRESHOLD,
            "model_prediction": model.predict(features.reshape(1, -1))[0],
            "hint": (
                "Normal hive rms_db: roughly -40 to -20. "
                "Loud demo/stress audio rms_db: roughly -15 to 0. "
                "Set STRESS_DB_THRESHOLD between those two ranges."
            )
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
