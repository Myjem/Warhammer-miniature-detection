
import cv2
import os
from datetime import datetime

CAMERA_INDEX = 0
SAVE_FOLDER = "dataset_zdjecia"


# ======================================

def main():
    if not os.path.exists(SAVE_FOLDER):
        os.makedirs(SAVE_FOLDER)
        print(f"Utworzono folder: {SAVE_FOLDER}")

    existing = len([f for f in os.listdir(SAVE_FOLDER) if f.endswith('.jpg')])
    photo_count = existing

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("BŁĄD: Nie można otworzyć kamery")
        return

    print("\n" + "=" * 50)
    print("TRYB ROBIENIA ZDJĘĆ DO DATASETU")
    print("=" * 50)
    print(f"Zdjęcia zapisują się do: {SAVE_FOLDER}/")
    print(f"Już masz: {existing} zdjęć")
    print("\nSterowanie:")
    print("  SPACJA = zapisz zdjęcie")
    print("  Q      = zakończ")
    print("=" * 50 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        cv2.putText(display, f"Zdjec: {photo_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display, "SPACJA = zdjecie | Q = wyjscie", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Dataset Creator - SPACJA = zdjecie", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            photo_count += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"img_{photo_count:04d}_{timestamp}.jpg"
            filepath = os.path.join(SAVE_FOLDER, filename)

            cv2.imwrite(filepath, frame)
            print(f"Zapisano: {filename} (łącznie: {photo_count})")

            feedback = frame.copy()
            cv2.putText(feedback, "ZAPISANO!", (500, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
            cv2.imshow("Dataset Creator - SPACJA = zdjecie", feedback)
            cv2.waitKey(200)

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 50)
    print(f" Zrobiono łącznie {photo_count} zdjęć")
    print(f"Folder: {SAVE_FOLDER}/")
    print("=" * 50)


if __name__ == "__main__":
    main()