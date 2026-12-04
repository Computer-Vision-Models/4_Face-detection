import sys
import cv2
from face_engine import FaceEngine

COLORS = {
    "known": (0, 255, 0),      # Green
    "blacklist": (0, 0, 255),  # Red
    "unknown": (0, 255, 255),  # Yellow
}

def main():
    # Pass a video path or RTSP URL as an argument, or default to webcam (0)
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    engine = FaceEngine()
    engine.load_gallery()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    print("[INFO] Running... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        for (x, y, w, h), emb in engine.detect_and_embed(frame):
            name, category, score = engine.identify(emb)
            color = COLORS[category]
            label = f"{name} ({score:.2f})" if category != "unknown" else "Unknown"

            if category == "blacklist":
                label = f"ALERT: {label}"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame, label, (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        cv2.imshow("Trinetra - Face Recognition Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()