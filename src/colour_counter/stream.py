"""Frame source that always hands out the newest frame (webcam index, video file or network URL)."""

import threading
import time

import cv2


class LatestFrameStream:
    """
    Reads frames in a background thread and keeps only the latest one.
    For network cameras (e.g. a phone running an IP-camera app) this stops lag from piling up
    in OpenCV's buffer. For video files, set `realtime=False` to process every frame instead.
    """

    def __init__(self, source, realtime=True):
        self.source = int(source) if str(source).isdigit() else source
        self.realtime = realtime
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise ConnectionError(f"Could not open video source {source!r}")
        self.ok, self.frame = self.cap.read()
        self._first_pending = True  # the frame read above hasn't been handed out yet
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        if self.realtime:
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, frame if ok else self.frame
            if not ok:
                self.stopped = True

    def read(self):
        """Returns (ok, frame_copy). ok is False once the source has ended."""
        if not self.realtime:
            if self._first_pending:
                self._first_pending = False
                return self.ok, self.frame
            self.ok, self.frame = self.cap.read()
            return self.ok, self.frame
        with self.lock:
            if self.frame is None or (self.stopped and not self.ok):
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        time.sleep(0.05)
        self.cap.release()
