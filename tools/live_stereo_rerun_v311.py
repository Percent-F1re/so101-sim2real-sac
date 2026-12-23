"""Single owner of both camera streams; preview is independent of capture approval.
Host timestamps are not hardware exposure synchronization. Never accesses robot.
"""
import threading
import time
from urllib.parse import urlencode
import cv2
import numpy as np


class StereoStream:
    def __init__(self, cams, publish):
        self.cams = cams
        self.publish = publish
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.latest = None
        self.seq = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, name='stereo-camera-owner', daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                t0 = time.monotonic()
                ok = [cap.grab() for cap in self.cams]
                t1 = time.monotonic()
                retr = [cap.retrieve() if grabbed else (False, None) for cap, grabbed in zip(self.cams, ok)]
                t2 = time.monotonic()
                # Own arrays: do not let future camera buffers overwrite captured frames.
                retr = [(bool(g and img is not None and img.size), img.copy() if g and img is not None and img.size else None) for g, img in retr]
                with self.cv:
                    self.seq += 1
                    self.latest = (self.seq, t0, t1, t2, ok, retr)
                    self.cv.notify_all()
                self.publish(retr)
                if not all(x[0] for x in retr):
                    self.stop.wait(.05)
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()
        finally:
            # Only the camera thread releases the handles once it owns them.
            for cap in self.cams:
                cap.release()
            with self.cv:
                self.cv.notify_all()

    def next_pair(self, after_seq, not_before, timeout=3.):
        """Require a distinct host grab beginning after the requested timestamp."""
        deadline = time.monotonic() + timeout
        with self.cv:
            while True:
                if self.error is not None:
                    raise RuntimeError('camera/preview worker failed: ' + str(self.error)) from self.error
                if self.stop.is_set():
                    raise RuntimeError('camera stream closed')
                now = time.monotonic()
                if self.latest is not None:
                    seq, t0, t1, t2, ok, retr = self.latest
                    if seq > after_seq and t0 >= not_before and now - t2 <= .25:
                        return self.latest
                if now >= deadline:
                    raise ValueError('no fresh camera pair before timeout')
                self.cv.wait(deadline - now)

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
        self.thread.join(timeout=5.)
        if self.thread.is_alive():
            print('WARNING: camera driver still blocked; exiting without concurrent release.', flush=True)


class RerunPreview:
    def __init__(self, web_port, grpc_port, preview_fps, detector):
        try:
            import rerun as rr
            import rerun.blueprint as rrb
        except ImportError as exc:
            raise RuntimeError('Rerun missing; install compatible rerun-sdk in lerobot-real') from exc
        self.rr = rr
        self.detector = detector
        self.interval = 1. / preview_fps
        self.last = -float('inf')
        self.recording = rr.RecordingStream('SO101_V311_live_stereo')
        blueprint = rrb.Blueprint(rrb.Horizontal(
            rrb.Spatial2DView(name='Fixed camera', origin='/fixed'),
            rrb.Spatial2DView(name='Wrist camera', origin='/wrist')))
        uri = self.recording.serve_grpc(grpc_port=grpc_port, default_blueprint=blueprint, server_memory_limit='128MB')
        rr.serve_web_viewer(web_port=web_port, open_browser=False)
        # The browser is on Windows; both localhost ports must be reachable from it.
        browser_uri = f'rerun+http://localhost:{grpc_port}/proxy'
        self.url = f'http://localhost:{web_port}/?' + urlencode({'url': browser_uri})
        print('Rerun browser URL:', self.url, flush=True)
        print('Rerun server:', uri, flush=True)
        print('Preview updates while waiting for Enter. In viewer select live/follow latest.', flush=True)

    def __call__(self, retr):
        now = time.monotonic()
        if now - self.last < self.interval:
            return
        self.last = now
        for name, (ok, img) in zip(('fixed', 'wrist'), retr):
            if not ok:
                overlay = np.zeros((480,640,3), dtype=np.uint8)
                status = 'camera_read failed'
            else:
                overlay = img.copy()
                try:
                    uv, status, _ = self.detector(img)
                    if uv is not None:
                        cv2.circle(overlay, tuple(np.rint(uv).astype(int)), 5, (0,255,255), 2)
                except ValueError as exc:
                    status = 'detector_error: ' + str(exc)
            cv2.putText(overlay, f'{name}: {status}'[:75], (8,25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,255), 1, cv2.LINE_AA)
            success, jpeg = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not success:
                raise RuntimeError('preview JPEG encode failed')
            self.recording.log('/'+name+'/image', self.rr.EncodedImage(contents=jpeg.tobytes(), media_type='image/jpeg'))
