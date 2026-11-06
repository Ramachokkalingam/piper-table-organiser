"""USB webcam capture on a background thread (always hands out the newest frame).

Made for an ordinary mono webcam (one lens, one image). Extras that cost no hardware:
- index "auto": probes the camera indices and picks the external webcam (settings.yaml camera.index)
- lens undistortion from config/lens.yaml (organiser.tools.lens_calibrate); cheap webcams bend straight lines
- optional manual exposure, so auto-exposure does not flicker the colours while the arm moves
- health(): brightness, glare, blur and frame rate, shown on the web page and used to warn
"""
import contextlib
import platform
import threading
import time

import cv2

PROBE_MAX_INDEX = 6


@contextlib.contextmanager
def _quiet_opencv():
    """OpenCV 5 prints a warning for every backend it tries; hide that noise while opening cameras."""
    logging = getattr(getattr(cv2, "utils", None), "logging", None)
    if logging is None:
        yield
        return
    old = logging.getLogLevel()
    logging.setLogLevel(getattr(logging, "LOG_LEVEL_SILENT", logging.LOG_LEVEL_ERROR))
    try:
        yield
    finally:
        logging.setLogLevel(old)


def _backends(fast=False):
    """Windows: DirectShow opens (or fails) in ~0.1 s; Media Foundation is the fallback but slow to fail.
    CAP_ANY is not used on Windows: it also tries FFmpeg / Orbbec backends that only add delays and noise."""
    if platform.system() == "Windows":
        return (("DSHOW", cv2.CAP_DSHOW),) if fast else (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF))
    return (("ANY", cv2.CAP_ANY),)


def _open(index, fast=False):
    """(VideoCapture, backend name) for the first backend that opens the index, else (None, None)."""
    with _quiet_opencv():
        for name, backend in _backends(fast):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                return cap, name
            cap.release()
    return None, None


def probe_cameras(max_index=PROBE_MAX_INDEX, grab=True, give_up_after=2):
    """What each camera index gives: [{index, backend, width, height, ok}] for indices that open.
    Stops after give_up_after missing indices in a row (cameras are numbered without gaps)."""
    found = []
    missing = 0
    for index in range(max_index):
        cap, backend = _open(index, fast=True)
        if cap is None:
            missing += 1
            if missing >= give_up_after:
                break
            continue
        missing = 0
        try:
            ok = True
            if grab:
                ok, _frame = cap.read()
            found.append({
                "index": index, "backend": backend, "ok": bool(ok),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            })
        finally:
            cap.release()
    return found


def choose_camera(probes, prefer="external"):
    """Pick an index from probe_cameras() output, or None.

    prefer: "external" = the highest working index (a USB webcam enumerates after the laptop's own camera),
            "builtin"  = the lowest, "largest" = the biggest native frame.
    """
    working = [p for p in probes if p.get("ok")]
    if not working:
        return None
    if prefer == "builtin":
        return min(working, key=lambda p: p["index"])["index"]
    if prefer == "largest":
        return max(working, key=lambda p: (p["width"] * p["height"], p["index"]))["index"]
    return max(working, key=lambda p: p["index"])["index"]


class Camera:
    def __init__(self, index="auto", width=1920, height=1080, eye="full", lens=None, manual_exposure=None,
                 prefer="external", log=print):
        """eye: "full" = the whole frame (any ordinary webcam); "left" / "right" = one half of a side-by-side
        stereo camera. lens: a Lens (or None) whose undistortion is applied to every frame.
        manual_exposure: None = leave the camera on auto exposure; else the driver's exposure value to lock."""
        if eye not in ("full", "left", "right"):
            raise ValueError(f"camera.eye must be full, left or right, not {eye!r}")
        self.eye = eye
        self.log = log
        if index in (None, "auto", "", -1):
            probes = probe_cameras()
            index = choose_camera(probes, prefer)
            if index is None:
                raise RuntimeError("No camera found. Plug in the webcam and check it works in the Windows Camera app.")
            others = ", ".join(f"{p['index']}: {p['width']}x{p['height']}" for p in probes)
            log(f"camera: auto-selected index {index} ({prefer}); cameras seen -> {others}")
        self.index = int(index)
        self.cap, self.backend = _open(self.index)
        if self.cap is None:
            raise RuntimeError(f"Could not open camera {self.index}. Check settings.yaml camera.index "
                               "(or set it to auto) and run: python -m organiser.tools.camera_probe")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 1080p30 needs MJPG on most webcams
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width * (1 if eye == "full" else 2))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        raw_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if eye != "full" and raw_w != 2 * width:
            raise RuntimeError(f"Camera {self.index} gave {raw_w}x{raw_h}, not a side-by-side {2 * width}x{height} "
                               "stereo frame. For an ordinary webcam set camera.eye: full in settings.yaml.")
        self.size = (raw_w // (1 if eye == "full" else 2), raw_h)
        if (self.size[0], self.size[1]) != (width, height):
            log(f"camera: asked for {width}x{height}, the camera gives {self.size[0]}x{self.size[1]} "
                f"({self.backend}); using that")
        self.exposure_locked = False
        if manual_exposure is not None:
            self.exposure_locked = self._set_manual_exposure(float(manual_exposure))
            log(f"camera: manual exposure {manual_exposure} "
                f"{'set' if self.exposure_locked else 'NOT accepted by the driver'}")
        try:
            self.lens = lens.for_size(self.size) if lens is not None else None
        except ValueError as exc:
            log(f"camera: NOT using lens.yaml: {exc}")
            self.lens = None
        if self.lens is not None:
            log(f"camera: undistorting with lens.yaml (rms {self.lens.rms:.2f} px)")
        self._frame = None
        self._stamp = 0.0
        self._lock = threading.Lock()
        self._running = True
        self._times = []
        self._health = {"verdict": "starting", "fps": 0.0}
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------- settings

    def _set_manual_exposure(self, value):
        """Best effort: DirectShow wants 0.25 for manual, MSMF 0 (and 0.75 / 1 for auto)."""
        for manual_flag in (0.25, 0.0):
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_flag)
            if self.cap.set(cv2.CAP_PROP_EXPOSURE, value):
                return True
        return False

    # ------------------------------------------------------------- capture

    def _loop(self):
        last_health = 0.0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            if self.eye != "full":
                half = frame.shape[1] // 2
                frame = frame[:, :half] if self.eye == "left" else frame[:, half:]
            raw = frame
            if self.lens is not None:
                frame = self.lens.undistort(frame)
            now = time.time()
            with self._lock:
                self._frame, self._stamp = frame, now
                self._times.append(now)
                self._times = [t for t in self._times if now - t <= 2.0]
            if now - last_health > 0.5:
                last_health = now
                # the raw picture: undistortion adds black borders that would fake "dark" / hide "blurry"
                self._health = frame_health(raw, fps=len(self._times) / 2.0)

    def latest(self):
        """(frame copy, timestamp); (None, 0) until the first frame arrives."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._stamp

    def wait_first_frame(self, timeout=5.0):
        deadline = time.time() + timeout
        while self.latest()[0] is None:
            if time.time() > deadline:
                raise RuntimeError("Camera opened but no frames arrived.")
            time.sleep(0.05)

    def health(self):
        """Latest image-quality readings (see frame_health) plus the age of the newest frame."""
        info = dict(self._health)
        info["age_s"] = round(time.time() - self._stamp, 2) if self._stamp else None
        if self._stamp and time.time() - self._stamp > 2.0:
            info["verdict"] = "no frames"
        return info

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def camera_from_config(cfg, index=None, log=print, use_lens=True):
    """Camera built from settings.yaml (camera section) plus config/lens.yaml when it exists."""
    from .lens import Lens
    c = cfg.section("camera")
    lens = Lens.load_if_exists(cfg.config_dir / c.get("lens_file", "lens.yaml")) if use_lens else None
    camera = Camera(c.get("index", "auto") if index is None else index, c.get("width", 1920), c.get("height", 1080),
                    c.get("eye", "full"), lens=lens, manual_exposure=c.get("manual_exposure"),
                    prefer=c.get("prefer", "external"), log=log)
    camera.wait_first_frame()
    return camera


def frame_health(frame, fps=None):
    """Brightness, glare, blur and a one-word verdict for a camera frame (cheap: runs on a 320 px copy)."""
    small = cv2.resize(frame, (320, max(1, int(320 * frame.shape[0] / frame.shape[1]))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    mean = float(gray.mean())
    clipped = float((gray >= 250).mean())
    dark = float((gray <= 12).mean())
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if mean < 45:
        verdict = "too dark"
    elif clipped > 0.08:
        verdict = "glare"
    elif mean > 215:
        verdict = "too bright"
    elif blur < 25:
        verdict = "blurry"
    else:
        verdict = "ok"
    info = {"verdict": verdict, "brightness": round(mean, 1), "clipped": round(clipped, 3), "dark": round(dark, 3),
            "sharpness": round(blur, 1)}
    if fps is not None:
        info["fps"] = round(fps, 1)
    return info
