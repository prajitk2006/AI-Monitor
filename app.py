import os
import sys
from flask import Flask, render_template, Response, jsonify, send_from_directory, request
import cv2
import json
import time
import webbrowser
from datetime import datetime

# Inject core folder into python search path
sys.path.append(os.path.join(os.path.dirname(__file__), "core"))

import database
import notifier
from camera_manager import CameraManager
from cctv import CCTVMonitor


def print_banner():
    """Print a startup banner to the console."""
    banner = """
============================================================
   VISION MONITOR  —  AI Patient Surveillance System
============================================================
   YOLOv8n-pose  |  GradientBoosting Classifier
   Multi-Camera  |  SQLite Logging  |  Real-time Alerts
============================================================

   Dashboard  :  http://127.0.0.1:5000
   Event Logs :  http://127.0.0.1:5000/logs

   Press Ctrl+C to stop the server.
============================================================
"""
    print(banner)

app = Flask(__name__)

# Global dictionary to hold latest activities per camera
latest_activities = {}
last_alert_time = {}

# Initialize database
database.init_db()

# Load cameras config
CAMERAS_JSON_PATH = os.path.join(os.path.dirname(__file__), "config", "cameras.json")
try:
    with open(CAMERAS_JSON_PATH, "r") as f:
        camera_configs = json.load(f)
except Exception as e:
    print(f"Error loading cameras.json: {e}")
    camera_configs = []

# Instantiate camera manager
camera_manager = CameraManager(camera_configs)
camera_manager.start_all()

# Instantiate CCTVMonitor for each enabled camera
monitors = {}
for cam in camera_configs:
    if cam.get("enabled", False):
        cam_id = cam["id"]
        monitors[cam_id] = CCTVMonitor(camera_id=cam_id)

def generate_frames(cam_id):
    global latest_activities, last_alert_time
    
    while True:
        online, frame = camera_manager.get_frame(cam_id)
        if not online or frame is None:
            # Generate a blank frame if offline
            import numpy as np
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank_frame, f"{cam_id} - Signal Lost", (150, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', blank_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.5)
            continue

        monitor = monitors.get(cam_id)
        if monitor:
            annotated_frame, activities = monitor.process_frame(frame)
            latest_activities[cam_id] = activities

            # Alert dispatcher with cooldown
            # Triggers on Abnormal status OR on HIGH predictive risk
            for act in activities:
                track_id   = act["id"]
                risk_level = act.get("risk_level", "LOW")
                is_abnormal   = act["status"] == "Abnormal"
                is_high_risk  = risk_level == "HIGH"

                if is_abnormal or is_high_risk:
                    now = time.time()
                    # Separate cooldown keys for reactive vs predictive alerts
                    alert_key = (cam_id, track_id, "ABNORMAL" if is_abnormal else "RISK")
                    last_alert = last_alert_time.get(alert_key, 0)
                    cooldown = 60 if is_abnormal else 120  # predictive alerts less frequent

                    if now - last_alert > cooldown:
                        last_alert_time[alert_key] = now

                        cam_cfg = next((c for c in camera_configs if c["id"] == cam_id), {})
                        label = cam_cfg.get("label", cam_id)
                        loc   = cam_cfg.get("location", "Unknown Location")

                        alert_type = "Abnormal" if is_abnormal else "Predictive Risk"
                        precaution = act.get("precaution", "")
                        predicted  = act.get("predicted_next", "Unknown")

                        event = {
                            "camera_id":     cam_id,
                            "camera_label":  label,
                            "location":      loc,
                            "subject_id":    track_id,
                            "status":        alert_type,
                            "heart_rate":    act["hr"],
                            "snapshot":      act.get("snapshot", ""),
                            "risk_score":    act.get("risk_score", 0),
                            "risk_level":    risk_level,
                            "predicted_next": predicted,
                            "precaution":    precaution,
                            "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        notifier.send_alert(event)
        else:
            annotated_frame = frame
            latest_activities[cam_id] = []

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Control streaming speed
        time.sleep(0.03)

@app.route('/')
def index():
    """Video streaming dashboard home page."""
    return render_template('index.html')

@app.route('/logs')
def logs_page():
    """Event log list page."""
    return render_template('logs.html')

@app.route('/video_feed/<cam_id>')
def video_feed(cam_id):
    """Video streaming route for specific camera."""
    return Response(generate_frames(cam_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/activity_data')
def activity_data():
    """API endpoint to get active activities from all enabled cameras."""
    all_activities = []
    for cam_id, activities in latest_activities.items():
        cam_cfg = next((c for c in camera_configs if c["id"] == cam_id), {})
        for act in activities:
            a = act.copy()
            a["camera_id"]    = cam_id
            a["camera_label"] = cam_cfg.get("label", cam_id)
            a["location"]     = cam_cfg.get("location", "Unknown")
            # Ensure risk fields are always present (defaults for old-format dicts)
            a.setdefault("risk_score",     0)
            a.setdefault("risk_level",     "LOW")
            a.setdefault("predicted_next", "Stable")
            a.setdefault("precaution",     "Patient activity is within normal parameters.")
            all_activities.append(a)
    return jsonify(all_activities)

@app.route('/cameras')
def get_cameras():
    """API endpoint for camera status info."""
    return jsonify(camera_manager.status())

@app.route('/stream/alerts')
def stream_alerts():
    """Server-Sent Events (SSE) route for real-time notification pushes."""
    def event_stream():
        q = notifier.register_sse_client()
        try:
            while True:
                data = q.get()
                yield f"data: {data}\n\n"
        except GeneratorExit:
            notifier.unregister_sse_client(q)
    return Response(event_stream(), mimetype="text/event-stream")

@app.route('/api/logs')
def get_api_logs():
    """API endpoint for paginated event logs with filtering."""
    try:
        page = int(request.args.get('page', 1))
    except (ValueError, TypeError):
        page = 1
        
    try:
        limit = int(request.args.get('limit', 20))
    except (ValueError, TypeError):
        limit = 20
        
    camera_id = request.args.get('camera_id')
    status = request.args.get('status')
    
    offset = (page - 1) * limit
    query = "SELECT * FROM events WHERE 1=1"
    params = []
    if camera_id:
        query += " AND camera_id = ?"
        params.append(camera_id)
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit + 1, offset])

    with database._lock:
        with database._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()

    logs_list = [dict(r) for r in rows]
    has_more = len(logs_list) > limit
    if has_more:
        logs_list = logs_list[:limit]
        
    return jsonify({
        "logs": logs_list,
        "page": page,
        "has_more": has_more
    })

@app.route('/snapshots/<path:filename>')
def serve_snapshot(filename):
    """Serve cropped event snapshots by recursive search in snapshot folder."""
    for root, dirs, files in os.walk(database.SNAPSHOT_DIR):
        if filename in files:
            return send_from_directory(root, filename)
    return "Snapshot not found", 404

if __name__ == '__main__':
    print_banner()

    # Auto-open the browser after a short delay
    import threading
    def _open_browser():
        time.sleep(2.0)
        webbrowser.open('http://127.0.0.1:5000')
    threading.Thread(target=_open_browser, daemon=True).start()

    # Ensure cleanup on shutdown
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\n[Vision Monitor] Shutting down...")
    finally:
        camera_manager.stop_all()
        print("[Vision Monitor] All camera threads stopped. Goodbye!")
