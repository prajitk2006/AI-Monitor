"""
cctv.py
-------
Core AI processing module for Vision Monitor.
- YOLOv8n-pose for person detection + 17-keypoint skeleton
- GradientBoosting classifier for Normal / Abnormal activity
- RiskPredictor: sliding-window trend analysis → risk score + next-state forecast
- Snapshot capture on abnormal events
- Database event logging
"""

import cv2
import numpy as np
import random
import math
import os
from collections import deque
from datetime import datetime
from ultralytics import YOLO
import joblib

import database


# ── Risk levels ────────────────────────────────────────────────────────────────
RISK_LOW    = "LOW"
RISK_MEDIUM = "MEDIUM"
RISK_HIGH   = "HIGH"

# ── Precaution messages by predicted next state ────────────────────────────────
PRECAUTIONS = {
    "Fall Imminent":   "PRECAUTION: Patient losing balance. Alert nursing staff immediately.",
    "Collapse Risk":   "PRECAUTION: Patient may collapse. Ensure bed rails are up. Call staff.",
    "Distress":        "PRECAUTION: Patient showing signs of distress. Check vital signs.",
    "Violence Risk":   "PRECAUTION: Erratic movement detected. Secure the area.",
    "Instability":     "PRECAUTION: Unsteady gait detected. Assist patient movement.",
    "Stable":          "Patient activity is within normal parameters.",
}


class RiskPredictor:
    """
    Analyses sliding windows of states, features and heart rate to compute
    a risk score (0-100) and predict the next patient state.
    """

    WINDOW = 30   # frames to look back for trend analysis

    @staticmethod
    def _trend(values: list) -> float:
        """Linear regression slope over a list of scalar values. Positive = rising."""
        if len(values) < 2:
            return 0.0
        n = len(values)
        xs = list(range(n))
        x_mean = sum(xs) / n
        y_mean = sum(values) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values))
        den = sum((x - x_mean) ** 2 for x in xs) or 1e-9
        return num / den

    def compute_risk(self,
                     state_hist: list,
                     feat_hist: list,
                     hr_hist: list) -> tuple:
        """
        Returns (risk_score: int 0-100, risk_level: str, predicted_next: str, precaution: str)

        Feature vector indices:
          0  aspect_ratio
          3  speed
          8  head_hip_dist   (↓ = falling)
          14 torso_lean      (↑ = leaning/falling)
          4  accel
        """
        score = 0
        details = []

        # ── Head-hip distance trend (falling indicator) ────────────────────────
        if len(feat_hist) >= 5:
            hh_vals = [f[8] for f in feat_hist[-self.WINDOW:]]
            hh_trend = self._trend(hh_vals)
            if hh_trend < -0.005:           # dropping fast
                pts = min(30, int(abs(hh_trend) * 5000))
                score += pts
                details.append(f"head dropping ({hh_trend:.4f})")

        # ── Torso lean trend (forward/sideways lean = fall risk) ───────────────
        if len(feat_hist) >= 5:
            lean_vals = [f[14] for f in feat_hist[-self.WINDOW:]]
            lean_trend = self._trend(lean_vals)
            if lean_trend > 0.003:          # leaning more each frame
                pts = min(25, int(lean_trend * 7000))
                score += pts
                details.append(f"torso lean rising ({lean_trend:.4f})")

        # ── Aspect ratio: widening (person going horizontal = lying down) ──────
        if len(feat_hist) >= 5:
            ar_vals = [f[0] for f in feat_hist[-self.WINDOW:]]
            ar_mean = sum(ar_vals[-5:]) / 5
            if ar_mean > 1.1:              # wide bounding box = likely horizontal
                pts = min(20, int((ar_mean - 1.0) * 40))
                score += pts
                details.append(f"wide bounding box ({ar_mean:.2f})")

        # ── Heart rate trend ───────────────────────────────────────────────────
        if len(hr_hist) >= 10:
            hr_trend = self._trend(list(hr_hist)[-10:])
            if hr_trend > 0.5:             # HR rising > ~0.5 bpm/frame
                pts = min(20, int(hr_trend * 10))
                score += pts
                details.append(f"HR rising ({hr_trend:.2f} bpm/frame)")

        # ── Speed variance (erratic movement) ─────────────────────────────────
        if len(feat_hist) >= 10:
            speeds = [f[3] for f in feat_hist[-10:]]
            speed_var = float(np.var(speeds))
            if speed_var > 20:
                pts = min(15, int(speed_var / 5))
                score += pts
                details.append(f"erratic speed (var={speed_var:.1f})")

        # ── Recent abnormal state count ────────────────────────────────────────
        if len(state_hist) >= 5:
            recent_ab = sum(1 for s in state_hist[-5:] if s == "Abnormal")
            if recent_ab >= 2:
                score += recent_ab * 5
                details.append(f"{recent_ab}/5 recent frames abnormal")

        score = min(100, max(0, score))

        # ── Determine risk level ───────────────────────────────────────────────
        if score >= 60:
            risk_level = RISK_HIGH
        elif score >= 35:
            risk_level = RISK_MEDIUM
        else:
            risk_level = RISK_LOW

        # ── Predict next state ─────────────────────────────────────────────────
        predicted_next = self._predict_next(score, state_hist, feat_hist)
        precaution = PRECAUTIONS.get(predicted_next, PRECAUTIONS["Stable"])

        return score, risk_level, predicted_next, precaution

    def _predict_next(self, risk_score: int,
                      state_hist: list,
                      feat_hist: list) -> str:
        """Rule-based next-state prediction from current risk pattern."""
        if not feat_hist:
            return "Stable"

        latest = feat_hist[-1]
        aspect = latest[0]
        hh = latest[8]
        lean = latest[14]
        speed = latest[3]
        accel = latest[4]

        # High-speed + high-accel → violence or imminent fall
        if speed > 15 and accel > 5:
            return "Violence Risk"

        # Horizontal + low head-hip → collapse
        if aspect > 1.3 and hh < 0.3:
            return "Collapse Risk"

        # Dropping head + rising lean at HIGH risk
        if risk_score >= 60:
            if lean > 0.4:
                return "Fall Imminent"
            return "Distress"

        # Medium risk
        if risk_score >= 35:
            if len(state_hist) >= 3 and state_hist[-1] == "Abnormal":
                return "Instability"
            return "Distress"

        return "Stable"


class CCTVMonitor:
    """
    Processes video frames for one camera channel.
    Instantiate one per camera stream.
    """

    HISTORY_LEN = 60   # frames to keep per tracked person

    def __init__(self, model_path: str = None,
                 camera_id: str = "CAM-01"):
        self.camera_id = camera_id

        if model_path is None:
            model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "activity_model.pkl"))

        # YOLOv8 pose model
        yolo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "yolov8n-pose.pt"))
        self.yolo_model = YOLO(yolo_path)

        # Activity classifier
        if os.path.exists(model_path):
            self.activity_model = joblib.load(model_path)
            print(f"[{camera_id}] Activity model loaded from {model_path}")
        else:
            self.activity_model = None
            print(f"[{camera_id}] Warning: {model_path} not found. "
                  "Falling back to rule-based detection.")

        # Per-track state
        self.track_history: dict[int, list]  = {}  # (x, y, area) tuples
        self.state_history:  dict[int, deque] = {}  # "Normal"/"Abnormal" strings
        self.feat_history:   dict[int, deque] = {}  # raw 17-feature vectors
        self.hr_history:     dict[int, deque] = {}  # int heart rates
        self.person_heart_rates: dict[int, dict]  = {}  # EMA state

        self._risk_predictor = RiskPredictor()

    # ── Heart rate simulation (EMA) ────────────────────────────────────────────

    def _get_heart_rate(self, track_id: int, status: str) -> int:
        if track_id not in self.person_heart_rates or \
                not isinstance(self.person_heart_rates[track_id], dict):
            base_hr = float(random.randint(68, 78))
            self.person_heart_rates[track_id] = {
                "current": base_hr,
                "target": base_hr
            }

        state = self.person_heart_rates[track_id]

        if status == "Abnormal":
            state["target"] = 125.0 + random.uniform(-5.0, 5.0)
        else:
            state["target"] = 72.0 + random.uniform(-3.0, 3.0)

        # Smooth EMA transition
        state["current"] = 0.97 * state["current"] + 0.03 * state["target"]
        return int(round(state["current"]))

    # ── Feature extraction ─────────────────────────────────────────────────────

    @staticmethod
    def _angle(a, b, c) -> float:
        """Angle at vertex b formed by points a-b-c (degrees)."""
        try:
            ba = np.array(a) - np.array(b)
            bc = np.array(c) - np.array(b)
            cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            return math.degrees(math.acos(np.clip(cos, -1, 1)))
        except Exception:
            return 0.0

    def _extract_features(self, track_id: int, box, keypoints=None) -> np.ndarray:
        """
        Build a 17-element feature vector from bounding box + pose keypoints.

        Features:
          0  aspect_ratio
          1  vel_x
          2  vel_y
          3  speed
          4  accel
          5  speed_5
          6  speed_30
          7  bbox_area_change
          8  head_hip_dist
          9  shoulder_angle
          10 left_elbow_angle
          11 right_elbow_angle
          12 left_knee_angle
          13 right_knee_angle
          14 torso_lean
          15 kp_visibility
          16 symmetry
        """
        x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        area = w * h

        hist = self.track_history.setdefault(track_id, [])

        if len(hist) >= 1:
            px, py, pa = hist[-1]
            vel_x, vel_y = x - px, y - py
            area_change = (area - pa) / (pa + 1e-6)
        else:
            vel_x, vel_y, area_change = 0.0, 0.0, 0.0

        speed = math.sqrt(vel_x**2 + vel_y**2)

        if len(hist) >= 2:
            p2x, p2y, _ = hist[-2]
            p1x, p1y, _ = hist[-1]
            prev_speed = math.sqrt((p1x - p2x)**2 + (p1y - p2y)**2)
            accel = speed - prev_speed
        else:
            accel = 0.0

        speeds = []
        for i in range(1, len(hist)):
            dx = hist[i][0] - hist[i - 1][0]
            dy = hist[i][1] - hist[i - 1][1]
            speeds.append(math.sqrt(dx**2 + dy**2))
        speed_5  = float(np.mean(speeds[-5:]))  if speeds else 0.0
        speed_30 = float(np.mean(speeds[-30:])) if speeds else 0.0

        hist.append((x, y, area))
        if len(hist) > self.HISTORY_LEN:
            hist.pop(0)

        # Pose keypoints (COCO 17)
        kp = None
        if keypoints is not None and len(keypoints) >= 17:
            kp = keypoints

        def kpt(idx):
            if kp is not None and kp[idx][2] > 0.3:
                return (float(kp[idx][0]), float(kp[idx][1]))
            return None

        head = kpt(0)
        l_sh = kpt(5);  r_sh = kpt(6)
        l_el = kpt(7);  r_el = kpt(8)
        l_wr = kpt(9);  r_wr = kpt(10)
        l_hp = kpt(11); r_hp = kpt(12)
        l_kn = kpt(13); r_kn = kpt(14)
        l_an = kpt(15); r_an = kpt(16)

        if l_hp and r_hp:
            mid_hip = ((l_hp[0] + r_hp[0]) / 2, (l_hp[1] + r_hp[1]) / 2)
        else:
            mid_hip = None

        head_hip_dist = abs(head[1] - mid_hip[1]) / (h + 1e-6) if head and mid_hip else 1.0
        shoulder_angle = abs(l_sh[1] - r_sh[1]) / (w + 1e-6) if l_sh and r_sh else 0.0

        def safe_angle(a, b, c):
            if a and b and c:
                return self._angle(a, b, c) / 180.0
            return 0.5

        l_elbow_angle = safe_angle(l_sh, l_el, l_wr)
        r_elbow_angle = safe_angle(r_sh, r_el, r_wr)
        l_knee_angle  = safe_angle(l_hp, l_kn, l_an)
        r_knee_angle  = safe_angle(r_hp, r_kn, r_an)

        torso_lean = abs(head[0] - mid_hip[0]) / (h + 1e-6) if head and mid_hip else 0.0
        kp_vis     = float(np.mean(kp[:, 2])) if kp is not None else 0.0
        symmetry   = abs(l_sh[1] - r_sh[1]) / (h + 1e-6) if l_sh and r_sh else 0.0
        aspect_ratio = w / (h + 1e-6)

        return np.array([
            aspect_ratio, vel_x, vel_y, speed, accel,
            speed_5, speed_30, area_change,
            head_hip_dist, shoulder_angle,
            l_elbow_angle, r_elbow_angle,
            l_knee_angle,  r_knee_angle,
            torso_lean, kp_vis, symmetry
        ], dtype=np.float32)

    # ── Rule-based fallback ────────────────────────────────────────────────────

    @staticmethod
    def _rule_based(features: np.ndarray) -> tuple:
        aspect_ratio  = features[0]
        speed         = features[3]
        head_hip_dist = features[8]
        torso_lean    = features[14]

        score = 0.0
        if aspect_ratio > 1.4:   score += 0.4
        if head_hip_dist < 0.35: score += 0.35
        if torso_lean > 0.5:     score += 0.15
        if speed > 25:           score += 0.1

        status = "Abnormal" if score >= 0.5 else "Normal"
        return status, min(score, 1.0)

    # ── Main processing ────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Run YOLO pose detection + activity classification + risk prediction on one frame.
        Returns (annotated_frame, list_of_detections).
        Each detection dict includes:
          id, status, hr, confidence, event_id, snapshot,
          risk_score, risk_level, predicted_next, precaution
        """
        results = self.yolo_model.track(
            frame, persist=True, classes=[0], verbose=False
        )

        detected = []

        if not (results and results[0].boxes and results[0].boxes.id is not None):
            return frame, detected

        boxes       = results[0].boxes.xywh.cpu().numpy()
        track_ids   = results[0].boxes.id.int().cpu().tolist()
        confidences = results[0].boxes.conf.cpu().numpy()

        kps_list = None
        if results[0].keypoints is not None:
            kps_list = results[0].keypoints.data.cpu().numpy()

        for i, (box, track_id) in enumerate(zip(boxes, track_ids)):
            conf = float(confidences[i])
            kps  = kps_list[i] if (kps_list is not None and i < len(kps_list)) else None

            features = self._extract_features(track_id, box, kps)

            # ── Classify current state ─────────────────────────────────────────
            if self.activity_model is not None:
                try:
                    pred   = self.activity_model.predict(features.reshape(1, -1))[0]
                    prob   = self.activity_model.predict_proba(features.reshape(1, -1))[0]
                    status = "Abnormal" if pred == 1 else "Normal"
                    confidence = float(max(prob))
                except Exception:
                    status, confidence = self._rule_based(features)
            else:
                status, confidence = self._rule_based(features)

            hr = self._get_heart_rate(track_id, status)

            # ── Update sliding-window histories ────────────────────────────────
            if track_id not in self.state_history:
                self.state_history[track_id] = deque(maxlen=self.HISTORY_LEN)
                self.feat_history[track_id]  = deque(maxlen=self.HISTORY_LEN)
                self.hr_history[track_id]    = deque(maxlen=self.HISTORY_LEN)

            self.state_history[track_id].append(status)
            self.feat_history[track_id].append(features)
            self.hr_history[track_id].append(hr)

            # ── Risk prediction ────────────────────────────────────────────────
            risk_score, risk_level, predicted_next, precaution = \
                self._risk_predictor.compute_risk(
                    list(self.state_history[track_id]),
                    list(self.feat_history[track_id]),
                    list(self.hr_history[track_id])
                )

            # ── Save snapshot + log event ──────────────────────────────────────
            snapshot_path = None
            if status == "Abnormal" or risk_level == RISK_HIGH:
                x, y, w, h = box
                x1, y1 = max(0, int(x - w / 2)), max(0, int(y - h / 2))
                x2, y2 = min(frame.shape[1], int(x + w / 2)), min(frame.shape[0], int(y + h / 2))
                crop = frame[y1:y2, x1:x2]

                date_str  = datetime.now().strftime("%Y-%m-%d")
                snap_path = database.get_snapshot_path(date_str, self.camera_id, track_id)
                if crop.size > 0:
                    cv2.imwrite(snap_path, crop)
                    snapshot_path = snap_path

                event_id = database.log_event(
                    camera_id     = self.camera_id,
                    subject_id    = track_id,
                    status        = f"{status} (Risk: {risk_level})",
                    heart_rate    = hr,
                    snapshot_path = snapshot_path
                )
            else:
                event_id = None

            # ── Draw annotation ────────────────────────────────────────────────
            x, y, w, h = box
            x1, y1 = int(x - w / 2), int(y - h / 2)
            x2, y2 = int(x + w / 2), int(y + h / 2)

            # Box color: red if abnormal/high, amber if medium, green if normal/low
            if status == "Abnormal" or risk_level == RISK_HIGH:
                color = (0, 60, 220)
            elif risk_level == RISK_MEDIUM:
                color = (0, 165, 255)
            else:
                color = (30, 200, 30)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label line 1: status + HR
            label1 = f"#{track_id} {status} | HR:{hr}bpm"
            (tw, th), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 20)), (x1 + max(tw + 4, 160), y1), color, -1)
            cv2.putText(frame, label1, (x1 + 2, max(th, y1 - 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

            # Label line 2: risk + predicted next
            label2 = f"Risk:{risk_score} {risk_level} -> {predicted_next}"
            cv2.putText(frame, label2, (x1 + 2, max(th + 14, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 180), 1)

            detected.append({
                "id":             track_id,
                "status":         status,
                "hr":             hr,
                "confidence":     round(confidence, 2),
                "event_id":       event_id,
                "snapshot":       snapshot_path or "",
                "risk_score":     risk_score,
                "risk_level":     risk_level,
                "predicted_next": predicted_next,
                "precaution":     precaution,
            })

        return frame, detected
