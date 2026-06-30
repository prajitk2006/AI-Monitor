"""
camera_manager.py
-----------------
Thread-safe multi-camera manager.
Each camera runs in its own background thread.
Supports USB index, RTSP URL, and local video files.
"""

import cv2
import threading
import time
import logging

logger = logging.getLogger(__name__)


class CameraThread:
    """
    Manages a single camera stream in a background thread.
    Provides the latest frame via get_frame() at any time.
    Auto-reconnects on stream loss (every RECONNECT_DELAY seconds).
    """

    RECONNECT_DELAY = 5  # seconds before retrying a lost stream

    def __init__(self, cam_config: dict):
        self.cam_id     = cam_config["id"]
        self.label      = cam_config.get("label", self.cam_id)
        self.source     = cam_config["source"]
        self.location   = cam_config.get("location", "")

        self._cap       = None
        self._lock      = threading.Lock()
        self._frame     = None          # latest raw BGR frame
        self._running   = False
        self._online    = False
        self._last_ts   = 0.0           # epoch of last successful read

        self._thread    = threading.Thread(target=self._capture_loop,
                                           daemon=True, name=f"cam-{self.cam_id}")

    # ── Public API ───────────────────────────────────────────────────────
    def start(self):
        self._running = True
        self._thread.start()
        logger.info(f"[{self.cam_id}] Thread started — source: {self.source}")

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()

    def get_frame(self):
        """Return (online: bool, frame: ndarray | None)."""
        with self._lock:
            return self._online, (self._frame.copy() if self._frame is not None else None)

    @property
    def is_online(self) -> bool:
        return self._online

    @property
    def last_seen(self) -> float:
        return self._last_ts

    # ── Internal capture loop ─────────────────────────────────────────────
    def _open_capture(self):
        """Open cv2.VideoCapture for either int index, file path, or RTSP URL."""
        src = self.source
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)  # CAP_DSHOW faster on Windows
        else:
            cap = cv2.VideoCapture(str(src))
        return cap if cap.isOpened() else None

    def _capture_loop(self):
        while self._running:
            self._cap = self._open_capture()

            if self._cap is None:
                logger.warning(f"[{self.cam_id}] Could not open source '{self.source}'. "
                               f"Retrying in {self.RECONNECT_DELAY}s…")
                with self._lock:
                    self._online = False
                time.sleep(self.RECONNECT_DELAY)
                continue

            logger.info(f"[{self.cam_id}] Stream opened.")
            with self._lock:
                self._online = True

            while self._running:
                ret, frame = self._cap.read()
                if not ret:
                    logger.warning(f"[{self.cam_id}] Frame read failed — reconnecting…")
                    with self._lock:
                        self._online = False
                    break

                with self._lock:
                    self._frame   = frame
                    self._online  = True
                    self._last_ts = time.time()

            self._cap.release()
            if self._running:
                time.sleep(self.RECONNECT_DELAY)

        logger.info(f"[{self.cam_id}] Thread stopped.")


class CameraManager:
    """
    Loads cameras from a list of config dicts and manages their threads.
    """

    def __init__(self, configs: list):
        self._cameras: dict[str, CameraThread] = {}
        for cfg in configs:
            if cfg.get("enabled", False):
                ct = CameraThread(cfg)
                self._cameras[cfg["id"]] = ct

    def start_all(self):
        for ct in self._cameras.values():
            ct.start()

    def stop_all(self):
        for ct in self._cameras.values():
            ct.stop()

    def get_frame(self, cam_id: str):
        ct = self._cameras.get(cam_id)
        if ct is None:
            return False, None
        return ct.get_frame()

    def camera_ids(self) -> list:
        return list(self._cameras.keys())

    def status(self) -> list:
        """Return list of dicts with camera status info for the API."""
        result = []
        for cid, ct in self._cameras.items():
            result.append({
                "id":       cid,
                "label":    ct.label,
                "location": ct.location,
                "online":   ct.is_online,
                "last_seen": ct.last_seen,
            })
        return result
