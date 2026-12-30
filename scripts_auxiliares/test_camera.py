"""Testa o HandLandmarkExtractor com a câmara. Sair: tecla q."""
import cv2

from scripts_auxiliares.hand_landmark_extractor import HandLandmarkExtractor


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Não foi possível abrir a câmara.")

    try:
        with HandLandmarkExtractor() as extractor:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break

                hands = extractor.extract(frame)  # imagem original, sem espelhar
                for hand in hands:
                    for x, y, _ in hand["landmarks"]:
                        cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)

                view = cv2.flip(frame, 1)  # espelhar só o que se mostra
                text = f'{hands[0]["hand"]} ({hands[0]["score"]:.2f})' if hands else "Sem mao"
                cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Teste (q para sair)", view)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()