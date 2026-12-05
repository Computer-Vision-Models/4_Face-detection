import sys
import cv2
from face_engine import FaceEngine
from person_tracker import PersonTracker
from event_logger import EventLogger

COLORS = {
    "known": (0, 255, 0),      # Green
    "blacklist": (0, 0, 255),  # Red
    "unknown": (255, 200, 0),  # Cyan/Yellow
}


def face_belongs_to_body(face_bbox, body_xyxy) -> bool:
    """Checks if the face center lies inside the upper 60% of a tracked body box."""
    fx, fy, fw, fh = face_bbox
    fcx, fcy = fx + fw / 2, fy + fh / 2
    bx1, by1, bx2, by2 = body_xyxy
    upper_body_y2 = by1 + (by2 - by1) * 0.6
    return (bx1 <= fcx <= bx2) and (by1 <= fcy <= upper_body_y2)


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    camera_id = sys.argv[2] if len(sys.argv) > 2 else "GATE_1"
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    face_engine = FaceEngine()
    face_engine.load_gallery()
    tracker = PersonTracker()
    logger = EventLogger(cooldown_seconds=10.0)

    # Maps track_id -> {"name": str, "category": str, "score": float}
    track_identities: dict[int, dict] = {}

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    print(f"[INFO] Full pipeline active on {camera_id}... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Track all full bodies
        tracked_bodies = tracker.update(frame)

        # 2. Detect & recognize faces
        face_detections = face_engine.detect_and_embed(frame)
        for face_bbox, emb in face_detections:
            name, category, score = face_engine.identify(emb)
            if category == "unknown":
                continue

            # Bind recognized face to its enclosing body track
            for track_id, body_box, _ in tracked_bodies:
                if face_belongs_to_body(face_bbox, body_box):
                    prev = track_identities.get(track_id)
                    # Update if unassigned, or if new match has higher confidence
                    if prev is None or score > prev["score"]:
                        track_identities[track_id] = {
                            "name": name,
                            "category": category,
                            "score": score,
                        }
                    break

        # 3. Draw tracked bodies and log identified people
        to_log = []
        for track_id, (x1, y1, x2, y2), _ in tracked_bodies:
            identity = track_identities.get(track_id)
            if identity:
                name = identity["name"]
                category = identity["category"]
                score = identity["score"]
                label = f"ID:{track_id} | {name} ({score:.2f})"
                if category == "blacklist":
                    label = f"ALERT {label}"
                to_log.append((name, category, score))
            else:
                category = "unknown"
                label = f"ID:{track_id} | Unknown"

            color = COLORS[category]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label, (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        for name, category, score in to_log:
            logger.log_detection(frame, name, category, camera_id, score)

        cv2.imshow(f"Trinetra Pipeline - {camera_id}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()