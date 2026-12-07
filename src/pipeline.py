import sys
import time
import cv2
from face_engine import FaceEngine
from person_tracker import PersonTracker
from event_logger import EventLogger

COLORS = {
    "known": (0, 255, 0),
    "blacklist": (0, 0, 255),
    "unknown": (255, 200, 0),
}

FACE_CHECK_INTERVAL = 5       # Run the face recognition at most once every 5 frames
CONFIDENT_LOCK_SCORE = 0.45   # Stop re-checking a track once score hits this             # Changeable based on requirement
TRACK_STALE_FRAMES = 300      # Drop inactive track IDs after ~15-20 seconds
PRUNE_INTERVAL = 100          # Run memory cleanup every 100 frames                       # Storage optimisation


def find_best_body_for_face(face_bbox, tracked_bodies) -> int|None:

    """ Finds the best matching body track for a detected face.
    Filters for bodies whose upper 60% contains the face center, then
    picks the body whose horizontal center is closest to the face center."""

    fx, fy, fw, fh = face_bbox
    fcx, fcy = fx+fw/2.0, fy+fh/2.0

    best_track_id = None
    best_dx = float("inf")

    for track_id, (bx1, by1, bx2, by2), _ in tracked_bodies:
        upper_body_y2 = by1 + (by2 - by1) * 0.6
        if (bx1 <= fcx <= bx2) and (by1 <= fcy <= upper_body_y2):
            body_cx = (bx1 + bx2) / 2.0
            dx = abs(fcx - body_cx)
            if dx < best_dx:
                best_dx = dx
                best_track_id = track_id

    return best_track_id





def main():

    source = sys.argv[1] if len(sys.argv) > 1 else 0
    camera_id = sys.argv[2] if len(sys.argv) > 2 else "Main Gate"      # Individual check at each camera distinguished by camera_id   

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    face_engine = FaceEngine()
    face_engine.load_gallery()
    tracker = PersonTracker()
    logger = EventLogger(cooldown_seconds=10.0)

    track_identities: dict[int, dict] = {}
    track_last_seen: dict[int, int] = {}
    frame_count = 0
    prev_time = time.perf_counter()
    fps = 0.0

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    print(f"[INFO] Pipeline active on {camera_id}... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Track all full bodies and record last-seen frame
        tracked_bodies = tracker.update(frame)
        for tid, _, _ in tracked_bodies:
            track_last_seen[tid] = frame_count

        # Periodically prune stale track IDs for prevention of memory leaks
        if frame_count % PRUNE_INTERVAL == 0:
            stale_ids = [tid for tid, last_frame in track_last_seen.items() if (frame_count-last_frame) > TRACK_STALE_FRAMES]
            for tid in stale_ids:
                track_last_seen.pop(tid, None)
                track_identities.pop(tid, None)

        # Run YuNet + SFace if & only if someone in frame still needs identification
        needs_face_check = any(
            track_identities.get(tid, {}).get("score", 0.0) < CONFIDENT_LOCK_SCORE
            for tid, _, _ in tracked_bodies
        )

        if needs_face_check and (frame_count % FACE_CHECK_INTERVAL == 0):
            for face_bbox, emb in face_engine.detect_and_embed(frame):
                name, category, score = face_engine.identify(emb)

                if category == "unknown":
                    continue

                best_tid = find_best_body_for_face(face_bbox, tracked_bodies)

                if best_tid is not None:
                    prev = track_identities.get(best_tid)
                    if prev is None or score > prev["score"]:
                        track_identities[best_tid] = {
                            "name": name,
                            "category": category,
                            "score": score,
                        }

        to_log = []
        for track_id, (x1, y1, x2, y2), _ in tracked_bodies:
            identity = track_identities.get(track_id)

            if identity:
                name, category, score = identity["name"], identity["category"], identity["score"]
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


        curr_time = time.perf_counter()
        inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
        fps = 0.9 * fps + 0.1 * inst_fps if fps > 0 else inst_fps
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(f"Pipeline - {camera_id}", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()