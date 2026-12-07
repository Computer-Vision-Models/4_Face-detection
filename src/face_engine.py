from pathlib import Path
import cv2
import numpy as np

class FaceEngine:
    def __init__(
        self,
        yunet_path: str = "models/face_detection_yunet_2023mar.onnx",
        sface_path: str = "models/face_recognition_sface_2021dec.onnx",

        det_score_threshold: float = 0.6,

        match_threshold: float = 0.363,  # OpenCV SFace cosine threshold         # Changeable based on use case(0.4-strict security vs 0.3-distant CCTV vision )
    ):
        
        self.match_threshold = match_threshold
        self.detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (320, 320), det_score_threshold, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(sface_path, "")



        # Gallery storage: parallel lists + normalized embedding matrix

        self.names: list[str] = []
        self.categories: list[str] = []          # "known" or "blacklist" categories
        self.embeddings: np.ndarray | None = None





    def detect_and_embed(self, frame: np.ndarray):

        """Detects all the faces in a frame and returns a list of [bbox, embedding]."""
        
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)

        results = []
        if faces is None:
            return results

        for face in faces:
            bbox = face[:4].astype(int)      # [x, y, w, h]
            aligned = self.recognizer.alignCrop(frame, face)
            feat = self.recognizer.feature(aligned).flatten()
            norm = np.linalg.norm(feat)

            if norm > 0:
                feat = feat / norm
            results.append((bbox, feat))

        return results



    

    def load_gallery(self, known_dir: str = "data/known_faces", blacklist_dir: str = "data/blacklist"):

        """Loads reference images into memory for  e.g., data/blacklist/.jpg """

        self.names.clear()
        self.categories.clear()
        embs = []

        for category, folder in [("known", known_dir), ("blacklist", blacklist_dir)]:
            folder_path = Path(folder)

            if not folder_path.exists():
                continue

            for img_path in folder_path.glob("*.*"):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue

                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                detections = self.detect_and_embed(img)
                if not detections:
                    print(f"[WARNING] No face found in {img_path.name}, skipping ahead.")
                    continue

                # Using the first detected face in the reference photo
                _, feat = detections[0]
                self.names.append(img_path.stem)
                self.categories.append(category)
                embs.append(feat)

        self.embeddings = np.vstack(embs) if embs else None
        print(f"[INFO] Loaded {len(self.names)} reference faces.")





    def identify(self, embedding: np.ndarray) -> tuple[str, str, float]:

        """Returns the tuple (name, category, score) using vectorized NumPy cosine similarity."""

        if self.embeddings is None:
            return "Unknown", "unknown", 0.0

        scores = self.embeddings @ embedding      # Cosine similarity (dot product of unit vectors)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= self.match_threshold:
            return self.names[best_idx], self.categories[best_idx], best_score
        
        return "Unknown", "unknown", best_score