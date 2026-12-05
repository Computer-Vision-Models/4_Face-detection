import cv2
import os
import numpy as np
import onnxruntime as ort
import supervision as sv
from trackers import ByteTrackTracker


class PersonTracker:
    def __init__(
        self,
        model_path: str = "models/object_detection_yolox_2022nov.onnx",
        conf_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
    ):
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        sess_options.enable_mem_pattern = False

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name
        self.tracker = ByteTrackTracker(
            lost_track_buffer=60,
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
        )

        # Precompute YOLOX anchor-free grids for strides 8, 16, 32
        self.grids, self.expanded_strides = self._make_grids(input_size)

    def _make_grids(self, img_size: tuple[int, int], strides=(8, 16, 32)):
        grids, expanded_strides = [], []
        for stride in strides:
            h, w = img_size[0] // stride, img_size[1] // stride
            yv, xv = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((*grid.shape[:2], 1), stride))
        return np.concatenate(grids, axis=1), np.concatenate(expanded_strides, axis=1)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        in_h, in_w = self.input_size
        ratio = min(in_h / h, in_w / w)
        resized = cv2.resize(frame, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)

        padded = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized

        # YOLOX expects raw [0, 255] float32 in NCHW format
        blob = np.transpose(padded.astype(np.float32), (2, 0, 1))[None, ...]
        return blob, ratio

    def update(self, frame: np.ndarray) -> list[tuple[int, np.ndarray, float]]:
        """Detects people and returns list of (track_id, [x1, y1, x2, y2], confidence)."""
        blob, ratio = self._preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})[0]

        # Decode center/size predictions
        outputs[..., :2] = (outputs[..., :2] + self.grids) * self.expanded_strides
        outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * self.expanded_strides
        preds = outputs[0]

        # Filter strictly for COCO class 0 (person)
        person_scores = preds[:, 4] * preds[:, 5]
        mask = person_scores >= self.conf_threshold
        preds = preds[mask]
        scores = person_scores[mask]

        if len(preds) == 0:
            self.tracker.update(sv.Detections.empty())
            return []

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - bw / 2) / ratio
        y1 = (cy - bh / 2) / ratio
        x2 = (cx + bw / 2) / ratio
        y2 = (cy + bh / 2) / ratio

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), self.conf_threshold, self.nms_threshold)

        if len(indices) == 0:
            self.tracker.update(sv.Detections.empty())
            return []

        idx = np.array(indices).flatten()
        xyxy = np.stack([x1[idx], y1[idx], x2[idx], y2[idx]], axis=1)
        conf = scores[idx]
        class_id = np.zeros(len(idx), dtype=int)

        detections = sv.Detections(xyxy=xyxy, confidence=conf, class_id=class_id)

        tracked = self.tracker.update(detections)

        results = []
        if tracked.tracker_id is None:
            return results

        for box, score, track_id in zip(tracked.xyxy, tracked.confidence, tracked.tracker_id):
            if track_id is not None:
                results.append((int(track_id), box.astype(int), float(score)))
        return results