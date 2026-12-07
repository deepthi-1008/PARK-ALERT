import os
import json
import cv2
import numpy as np
from ultralytics import YOLO


class ZoneTracker:
    def __init__(
        self,
        model_path="yolov8n.pt",
        config_path=os.path.join("config", "zone_config.json"),
        on_dwell_trigger=None,
        ocr_trigger_seconds=20.0,
        on_dwell_tick=None,
        inference_size=None,
    ):
        try:
            self.model = YOLO(model_path)
        except Exception:
            self.model = YOLO("yolov8n.pt")

        self.config_path = config_path
        self.vehicle_classes = [2, 3, 5, 7]
        self.confidence_threshold = 0.25
        self.min_box_px = 65
        self.min_box_aspect = 0.35
        self.duplicate_iou = 0.78
        self.duplicate_recent_frames = 5

        self.tracker_config = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "config", "park_bytetrack.yaml"
        )
        # YOLO input size. 1280 (default) matches the tuned thresholds. Lower values (e.g. 640) run
        # faster on CPU but may miss small plates and distant bikes. Set PARK_INFERENCE_SIZE or pass
        # inference_size to change it without editing this file.
        self.inference_size = int(inference_size or os.getenv("PARK_INFERENCE_SIZE") or 1280)

        self.dwell_start_frames = {}
        self.bbox_history = {}
        self.last_seen_frames = {}
        self.max_lost_frames = 150
        self._parking_spots = []

        self.on_dwell_trigger = on_dwell_trigger
        self.on_dwell_tick = on_dwell_tick
        self._last_tick_second = {}
        self.ocr_trigger_seconds = ocr_trigger_seconds
        self._ocr_triggered = []
        self._ocr_last_dispatch_sec = {}
        self._native_frame = None
        self._scale_x = 1.0
        self._scale_y = 1.0

    def set_frame_context(self, native_frame, scale_x=1.0, scale_y=1.0):
        self._native_frame = native_frame
        self._scale_x = scale_x
        self._scale_y = scale_y

    def _find_matching_spot(self, cx, cy, box):
        best_spot = None
        best_score = 0.0
        for spot in self._parking_spots:
            dist = np.hypot(cx - spot["cx"], cy - spot["cy"])
            iou = self.compute_iou(box, spot["box"])
            if iou > 0.28 or dist < 85:
                score = iou + (1.0 / (dist + 1.0))
                if score > best_score:
                    best_score = score
                    best_spot = spot
        return best_spot

    def load_roi_polygon(self, frame_w, frame_h):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r") as f:
                    data = json.load(f)
                if "roi_polygon_normalized" in data:
                    norm_pts = data["roi_polygon_normalized"]
                    pixel_pts = [[int(pt[0] * frame_w), int(pt[1] * frame_h)] for pt in norm_pts]
                    return np.array(pixel_pts, np.int32).reshape((-1, 1, 2))
                elif "roi_polygon" in data:
                    pts = data["roi_polygon"]
                    return np.array(pts, np.int32).reshape((-1, 1, 2))
            except Exception:
                pass
        default_pts = [[0.1, 0.2], [0.9, 0.2], [0.9, 0.9], [0.1, 0.9]]
        pixel_pts = [[int(x * frame_w), int(y * frame_h)] for x, y in default_pts]
        return np.array(pixel_pts, np.int32).reshape((-1, 1, 2))

    def compute_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea)

    def _already_dispatched(self, start_frame, box) -> bool:
        for sf, old_box in self._ocr_triggered:
            if sf == start_frame and self.compute_iou(box, old_box) > 0.45:
                return True
        return False

    @staticmethod
    def _oversized_cluster_indices(boxes, frame_w) -> set:
        try:
            items = []
            for i, b in enumerate(boxes):
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                c = int(b.cls[0]) if b.cls is not None else -1
                items.append((i, c, x1, y1, x2, y2))
            drop = set()
            for i, c, x1, y1, x2, y2 in items:
                width = x2 - x1
                height = y2 - y1
                area = width * height

                # Drop spurious small Truck / Bus detections (e.g. scooter handlebars misdetected as Truck)
                if c in (5, 7) and (height < 320 or width < 320):
                    drop.add(i)
                    continue

                # Handlebar / upper-fragment suppression:
                # If box i has heavy horizontal overlap with box j, but box i's bottom (y2)
                # stops in the upper portion of box j, box i is merely the handlebars/mirrors of vehicle j
                for j, cj, ax1, ay1, ax2, ay2 in items:
                    if j == i or j in drop:
                        continue
                    a_width = ax2 - ax1
                    a_height = ay2 - ay1
                    x_overlap = max(0.0, min(x2, ax2) - max(x1, ax1))
                    min_w = min(width, a_width)
                    if x_overlap > 0.60 * min_w:
                        # Box i bottom is significantly higher than box j bottom (upper half only)
                        if (ay2 - y2) > 0.22 * a_height and y1 >= ay1 - 40:
                            drop.add(i)
                            break

                inner_classes = []
                for j, cj, ax1, ay1, ax2, ay2 in items:
                    if j == i:
                        continue
                    acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
                    if x1 <= acx <= x2 and y1 <= acy <= y2 and (ax2 - ax1) * (ay2 - ay1) < area:
                        inner_classes.append(cj)
                if c in (5, 7) and width > frame_w * 0.45 and any(cj in (2, 3) for cj in inner_classes):
                    drop.add(i)
                elif c == 3 and width > frame_w * 0.28:
                    overlapping = 0
                    for j, cj, ax1, ay1, ax2, ay2 in items:
                        if j == i or cj != 3 or (ax2 - ax1) * (ay2 - ay1) >= area:
                            continue
                        if min(x2, ax2) > max(x1, ax1) and min(y2, ay2) > max(y1, ay1):
                            overlapping += 1
                    if overlapping >= 2:
                        drop.add(i)
            return drop
        except Exception:
            return set()

    def _maybe_dispatch_anpr(self, track_id, cls_id, vehicle_type, x1, y1, x2, y2, elapsed_seconds, start_frame):
        if self.on_dwell_trigger is None or self._native_frame is None:
            return
        if elapsed_seconds < self.ocr_trigger_seconds:
            return

        key = (start_frame, track_id)
        last_sec = self._ocr_last_dispatch_sec.get(key)
        if last_sec is not None:
            # Allow OCR retry between 20s and 30s (every 3.5s) if plate was unresolved
            if elapsed_seconds - last_sec < 3.5 or elapsed_seconds >= 30:
                return

        self._ocr_last_dispatch_sec[key] = elapsed_seconds
        self._ocr_triggered.append((start_frame, [x1, y1, x2, y2]))
        if len(self._ocr_triggered) > 200:
            self._ocr_triggered = self._ocr_triggered[-200:]

        try:
            nh, nw = self._native_frame.shape[:2]
            nx1 = max(0, int(x1 * self._scale_x) - int((x2 - x1) * self._scale_x * 0.08))
            ny1 = max(0, int(y1 * self._scale_y) - int((y2 - y1) * self._scale_y * 0.08))
            nx2 = min(nw, int(x2 * self._scale_x) + int((x2 - x1) * self._scale_x * 0.08))
            ny2 = min(nh, int(y2 * self._scale_y) + int((y2 - y1) * self._scale_y * 0.08))
            if nx2 <= nx1 or ny2 <= ny1:
                return
            native_crop = self._native_frame[ny1:ny2, nx1:nx2].copy()
        except Exception:
            return

        try:
            self.on_dwell_trigger(track_id, cls_id, vehicle_type, native_crop, elapsed_seconds, start_frame, box=[x1, y1, x2, y2])
        except Exception:
            pass

    def _maybe_dwell_tick(self, track_id, cls_id, vehicle_type, elapsed_seconds, start_frame):
        if self.on_dwell_tick is None or elapsed_seconds < 30:
            return
        key = (track_id, start_frame)
        if self._last_tick_second.get(key) == elapsed_seconds:
            return
        self._last_tick_second[key] = elapsed_seconds
        try:
            self.on_dwell_tick(track_id, cls_id, vehicle_type, elapsed_seconds, start_frame)
        except Exception:
            pass

    def track_zone_dwell(self, frame, frame_count=0, fps=30.0):
        if frame is None:
            return frame

        h, w, _ = frame.shape
        annotated_frame = frame.copy()
        roi_polygon = self.load_roi_polygon(w, h)
        if roi_polygon is not None:
            cv2.polylines(annotated_frame, [roi_polygon], isClosed=True, color=(0, 0, 0), thickness=3)

        effective_fps = max(1.0, float(fps))
        used_label_rects = []

        try:
            results = self.model.track(
                frame,
                persist=True,
                tracker=self.tracker_config,
                imgsz=self.inference_size,
                classes=self.vehicle_classes,
                conf=self.confidence_threshold,
                iou=0.70,
                verbose=False
            )

            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                cluster_skip = self._oversized_cluster_indices(boxes, w)
                for idx, box in enumerate(boxes):
                    if idx in cluster_skip:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0]) if box.id is not None else 1
                    cls_id = int(box.cls[0]) if box.cls is not None else 2

                    bw, bh = x2 - x1, y2 - y1
                    if bw < self.min_box_px or bh < self.min_box_px or bw / float(max(bh, 1)) < self.min_box_aspect:
                        continue
                    if cls_id in (5, 7) and (bh < 140 or bw / float(max(bh, 1)) > 2.0):
                        continue
                    if cls_id == 3 and (bh < 120 or bw / float(max(bh, 1)) > 1.75):
                        continue

                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    probes = [(cx, cy), (cx, y2), (x1 + int(bw * 0.25), y2), (x1 + int(bw * 0.75), y2)]
                    is_inside = roi_polygon is not None and any(
                        cv2.pointPolygonTest(roi_polygon, (int(px), int(py)), False) >= 0 for px, py in probes
                    )
                    if not is_inside:
                        continue

                    if track_id not in self.dwell_start_frames and self._overlaps_live_track(track_id, [x1, y1, x2, y2], frame_count):
                        continue

                    if track_id not in self.dwell_start_frames:
                        matched_spot = self._find_matching_spot(cx, cy, [x1, y1, x2, y2])
                        if matched_spot:
                            self.dwell_start_frames[track_id] = matched_spot["start_frame"]
                            matched_spot["cx"] = cx
                            matched_spot["cy"] = cy
                            matched_spot["box"] = [x1, y1, x2, y2]
                            matched_spot["last_seen"] = frame_count
                        elif frame_count <= int(effective_fps * 15.0):
                            # Already parked at the opening scene of video surveillance -> synchronize to frame 1
                            self.dwell_start_frames[track_id] = 1
                            self._parking_spots.append({
                                "cx": cx, "cy": cy, "box": [x1, y1, x2, y2],
                                "start_frame": 1, "last_seen": frame_count
                            })
                        else:
                            self.dwell_start_frames[track_id] = frame_count
                            self._parking_spots.append({
                                "cx": cx, "cy": cy, "box": [x1, y1, x2, y2],
                                "start_frame": frame_count, "last_seen": frame_count
                            })
                    else:
                        matched_spot = self._find_matching_spot(cx, cy, [x1, y1, x2, y2])
                        if matched_spot:
                            matched_spot["cx"] = cx
                            matched_spot["cy"] = cy
                            matched_spot["box"] = [x1, y1, x2, y2]
                            matched_spot["last_seen"] = frame_count

                    self.bbox_history[track_id] = [x1, y1, x2, y2]
                    self.last_seen_frames[track_id] = frame_count
                    start_frame = self.dwell_start_frames[track_id]

                    elapsed_frames = frame_count - start_frame
                    elapsed_seconds = int(elapsed_frames / effective_fps)
                    vehicle_type = {2: "Car", 3: "Scooter/Bike", 5: "Bus", 7: "Truck"}.get(cls_id, "Scooter/Bike")

                    box_color = (0, 0, 255) if elapsed_seconds >= 30 else (0, 255, 255)
                    status_str = f"Time: {elapsed_seconds}s | PARKING VIOLATION!" if elapsed_seconds >= 30 else f"Time: {elapsed_seconds}s / 30s"

                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
                    self._maybe_dispatch_anpr(track_id, cls_id, vehicle_type, x1, y1, x2, y2, elapsed_seconds, start_frame)
                    self._maybe_dwell_tick(track_id, cls_id, vehicle_type, elapsed_seconds, start_frame)
        except Exception:
            pass

        self._prune_history(frame_count)
        return annotated_frame

    @staticmethod
    def _rects_overlap(a, b):
        return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])

    def _draw_label(self, img, text, x, baseline_y, color, used_rects):
        pass

    def _overlaps_live_track(self, track_id, box, frame_count):
        for other_id, other_box in self.bbox_history.items():
            if other_id == track_id:
                continue
            if frame_count - self.last_seen_frames.get(other_id, -10**9) > self.duplicate_recent_frames:
                continue
            if self.compute_iou(box, other_box) > self.duplicate_iou:
                return True
        return False

    def _prune_history(self, frame_count):
        horizon = 2 * self.max_lost_frames
        stale = [tid for tid, seen in self.last_seen_frames.items() if frame_count - seen > horizon]
        for tid in stale:
            self.last_seen_frames.pop(tid, None)
            self.bbox_history.pop(tid, None)