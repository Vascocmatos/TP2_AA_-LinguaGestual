from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request

MODEL_PATH = Path(__file__).resolve().parent / "modelo_svm_rbf.pkl"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Não encontrei o modelo: {MODEL_PATH}")

modelo = joblib.load(MODEL_PATH)
if not getattr(modelo, "probability", False):
    raise RuntimeError("O modelo tem de ser treinado com probability=True.")

app = Flask(__name__)


def preparar_landmarks(landmarks, hand):
    # Reproduz a normalização utilizada no treino.
    pontos = np.asarray(landmarks, dtype=np.float64).reshape(1, 21, 3).copy()

    # Coloca o pulso na origem.
    pontos -= pontos[:, :1, :].copy()

    # Reflete a mão esquerda para a mesma orientação da direita.
    if hand == "Left":
        pontos[:, :, 0] *= -1

    # Normaliza o tamanho da mão.
    escala = np.linalg.norm(pontos, axis=2).max()
    if escala <= np.finfo(float).eps:
        raise ValueError("Os landmarks não têm uma escala válida.")

    pontos /= escala
    return pontos.reshape(1, 63)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    dados = request.get_json(silent=True)

    if not isinstance(dados, dict):
        return jsonify({"error": "O pedido tem de conter JSON válido."}), 400

    hand = dados.get("hand")
    if hand not in ("Left", "Right"):
        return jsonify({"error": "'hand' tem de ser 'Left' ou 'Right'."}), 400

    if "landmarks" not in dados:
        return jsonify({"error": "Falta o campo 'landmarks'."}), 400

    try:
        landmarks = np.asarray(dados["landmarks"], dtype=np.float64)
    except (TypeError, ValueError):
        return jsonify({"error": "'landmarks' tem de conter números."}), 400

    if landmarks.shape != (21, 3):
        return jsonify({"error": "'landmarks' tem de ter 21 pontos com 3 coordenadas."}), 400

    if not np.isfinite(landmarks).all():
        return jsonify({"error": "'landmarks' não pode conter NaN ou infinito."}), 400

    try:
        features = preparar_landmarks(landmarks, hand)
    except ValueError as erro:
        return jsonify({"error": str(erro)}), 400

    letra = str(modelo.predict(features)[0])
    probabilidades = modelo.predict_proba(features)[0]
    indice = np.flatnonzero(modelo.classes_ == letra)[0]
    confianca = float(probabilidades[indice])

    return jsonify({
        "letter": letra,
        "confidence": confianca
    })


@app.errorhandler(500)
def erro_interno(_erro):
    return jsonify({"error": "Erro interno ao classificar o gesto."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)