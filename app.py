import json
from math import isfinite
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics.texture import Texture
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label

from scripts_auxiliares.hand_landmark_extractor import HandLandmarkExtractor


API_URL = "http://127.0.0.1:5000/predict"
CAMERA_INDEX = 0
PREDICTION_INTERVAL = 0.5
REQUEST_TIMEOUT = 2


def predict_gesture(hand):
    payload = {
        "hand": hand["hand"],
        "landmarks": hand["landmarks"].tolist(),
    }
    request = Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        try:
            error_data = json.loads(error.read().decode("utf-8"))
            detail = error_data.get("error") if isinstance(error_data, dict) else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = None
        return f"Erro na API: {detail or error}"
    except (URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return f"Erro na API: {error}"

    if not isinstance(result, dict):
        return "Erro na API: resposta inválida."

    letter = result.get("letter")
    confidence = result.get("confidence")
    if not isinstance(letter, str) or not letter:
        return "Erro na API: a resposta não contém um gesto válido."
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return "Erro na API: a resposta não contém uma confiança válida."

    confidence = float(confidence)
    if not isfinite(confidence) or not 0 <= confidence <= 1:
        return "Erro na API: a confiança está fora do intervalo [0, 1]."

    return f"Gesto: {letter} | Confiança: {confidence:.1%}"


class CameraWorker(Thread):
    def __init__(self, updates):
        super().__init__(daemon=True)
        self.updates = updates
        self.stop_event = Event()

    def publish(self, frame, status):
        update = (frame, status)
        try:
            self.updates.put_nowait(update)
        except Full:
            try:
                self.updates.get_nowait()
            except Empty:
                pass
            self.updates.put_nowait(update)

    def run(self):
        camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            self.publish(None, "Erro: não foi possível abrir a câmara.")
            camera.release()
            return

        last_request_at = 0.0
        status = "A iniciar a deteção..."
        try:
            with HandLandmarkExtractor() as extractor:
                while not self.stop_event.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        self.publish(None, "Erro: não foi possível ler a câmara.")
                        break

                    hands = extractor.extract(frame)
                    now = monotonic()

                    if not hands:
                        status = "Sem mão detetada"
                    elif now - last_request_at >= PREDICTION_INTERVAL:
                        status = predict_gesture(hands[0])
                        last_request_at = now

                    self.publish(cv2.flip(frame, 1), status)
        except (OSError, RuntimeError, URLError, ValueError, cv2.error) as error:
            self.publish(None, f"Erro na captura ou deteção: {error}")
        finally:
            camera.release()


class GestureClientApp(App):
    title = "Classificador de Língua Gestual"

    def build(self):
        Window.size = (900, 700)
        self.updates = Queue(maxsize=1)
        self.worker = None
        self.stopping = False

        layout = BoxLayout(orientation="vertical", padding=12, spacing=10)
        self.preview = Image(allow_stretch=True, keep_ratio=True)
        self.status_label = Label(
            text="Câmara parada",
            size_hint_y=None,
            height=48,
            font_size="20sp",
        )
        self.camera_button = Button(
            text="Iniciar câmara",
            size_hint_y=None,
            height=52,
        )
        self.camera_button.bind(on_press=self.toggle_camera)

        layout.add_widget(self.preview)
        layout.add_widget(self.status_label)
        layout.add_widget(self.camera_button)

        Clock.schedule_interval(self.update_ui, 1 / 30)
        return layout

    def toggle_camera(self, _button):
        if self.worker is not None and self.worker.is_alive():
            self.stopping = True
            self.status_label.text = "A parar a câmara..."
            self.camera_button.disabled = True
            self.worker.stop_event.set()
            return

        self.stopping = False
        self.status_label.text = "A abrir a câmara..."
        self.camera_button.text = "Parar câmara"
        self.worker = CameraWorker(self.updates)
        self.worker.start()

    def update_ui(self, _delta):
        latest_update = None
        while True:
            try:
                latest_update = self.updates.get_nowait()
            except Empty:
                break

        if latest_update is not None:
            frame, status = latest_update
            self.status_label.text = status
            if frame is not None:
                height, width = frame.shape[:2]
                texture = Texture.create(size=(width, height), colorfmt="rgb")
                texture.blit_buffer(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes(),
                    colorfmt="rgb",
                    bufferfmt="ubyte",
                )
                texture.flip_vertical()
                self.preview.texture = texture

        if self.worker is not None and not self.worker.is_alive():
            self.worker = None
            self.camera_button.text = "Iniciar câmara"
            self.camera_button.disabled = False
            if self.stopping:
                self.status_label.text = "Câmara parada"
                self.stopping = False

    def on_stop(self):
        if self.worker is not None and self.worker.is_alive():
            self.worker.stop_event.set()
            self.worker.join(timeout=REQUEST_TIMEOUT + 2)


if __name__ == "__main__":
    GestureClientApp().run()
