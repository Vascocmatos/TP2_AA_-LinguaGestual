"""Extração de landmarks das mãos com o MediaPipe Hand Landmarker."""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_URL = ("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
             "resolve/main/hand_landmarker.task")
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")


class HandLandmarkExtractor:
    def __init__(self, model_path=MODEL_PATH, num_hands=1, min_confidence=0.5):
        model_path = Path(model_path)
        if not model_path.exists():  # descarrega o modelo só na primeira vez
            temp = model_path.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, temp)
            temp.rename(model_path)

        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            # ler os bytes em Python evita problemas com acentos no caminho
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def extract(self, image):
        """Recebe uma imagem BGR (OpenCV) e devolve uma lista com as mãos encontradas.

        Cada mão: {"hand": "Left"/"Right", "score": float, "landmarks": array (21, 3)}.
        As coordenadas vêm em píxeis (z na mesma escala que x), para que o formato
        da imagem (quadrada ou 16:9) não deforme a mão. Lista vazia = sem mão.
        """
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        hands = []
        for points, handedness in zip(result.hand_landmarks, result.handedness):
            coords = np.array([[p.x * width, p.y * height, p.z * width] for p in points])
            hands.append({"hand": handedness[0].category_name,
                          "score": handedness[0].score,
                          "landmarks": coords})
        return hands

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()