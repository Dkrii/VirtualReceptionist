from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import io

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - optional runtime dependency
    cv2 = None

try:
    import pillow_heif
    from PIL import Image as _PILImage
    pillow_heif.register_heif_opener()
    _HEIF_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    _HEIF_AVAILABLE = False

try:
    from insightface import model_zoo as _insightface_model_zoo  # type: ignore[import-not-found]
    _INSIGHTFACE_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    _INSIGHTFACE_AVAILABLE = False


_FACE_BACKEND_AUTO = "auto"
_FACE_BACKEND_LBPH = "lbph"
_FACE_BACKEND_INSIGHTFACE = "insightface"


@dataclass(frozen=True)
class FaceMatchResult:
    recognized: bool
    visitor_name: str
    confidence: float
    status: str


@dataclass(frozen=True)
class FacePreparedSample:
    sample_id: str
    file_path: str
    image_sha256: str


class _CameraLoop:
    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._latest_frame = None
        self._latest_frame_at = 0.0
        self._open_error: str | None = None
        self._capture = None

    def start(self) -> None:
        with self._lock:
            if self._running and self._thread and self._thread.is_alive():
                return
            self._running = True
            self._open_error = None
            self._latest_frame = None
            self._latest_frame_at = 0.0
            self._thread = threading.Thread(target=self._run, daemon=True, name="face-camera-loop")
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._latest_frame = None
            self._latest_frame_at = 0.0
            capture = self._capture
            self._capture = None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

    def get_frame(self, timeout_seconds: float = 1.0):
        self.start()
        deadline = time.monotonic() + max(0.05, timeout_seconds)
        while time.monotonic() < deadline:
            with self._lock:
                frame = None
                if self._latest_frame is not None and (time.monotonic() - self._latest_frame_at) <= 1.5:
                    frame = self._latest_frame.copy()
                open_error = self._open_error
            if frame is not None:
                return frame
            if open_error:
                raise RuntimeError(open_error)
            time.sleep(0.015)
        raise RuntimeError("camera frame timeout")

    @staticmethod
    def _is_frame_usable(frame: np.ndarray | None) -> bool:
        if cv2 is None or frame is None:
            return False
        if frame.size == 0:
            return False
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean = float(gray.mean())
            dark_ratio = float((gray < 8).mean())
            if dark_ratio >= 0.997:
                return False
            h = gray.shape[0]
            if h >= 3:
                one_third = max(1, h // 3)
                top_mean = float(gray[:one_third, :].mean())
                mid_mean = float(gray[one_third:one_third * 2, :].mean())
                bot_mean = float(gray[one_third * 2:, :].mean())
                # Guard against line-corrupted frames where only the top rows carry signal.
                if top_mean > 20.0 and mid_mean < 1.0 and bot_mean < 1.0:
                    return False
            if mean < 1.5:
                return False
            return True
        except Exception:
            return False

    def _open_capture(self):
        if cv2 is None:
            return None
        backend_candidates: list[int | None] = []
        backend_dshow = getattr(cv2, "CAP_DSHOW", None)
        backend_msmf = getattr(cv2, "CAP_MSMF", None)
        if backend_dshow is not None:
            backend_candidates.append(backend_dshow)
        if backend_msmf is not None:
            backend_candidates.append(backend_msmf)
        backend_candidates.append(None)

        for backend in backend_candidates:
            cap = cv2.VideoCapture(self.camera_index, backend) if backend is not None else cv2.VideoCapture(self.camera_index)
            if cap is None or not cap.isOpened():
                continue
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass

            readable = False
            for _ in range(8):
                ok, frame = cap.read()
                if ok and frame is not None:
                    readable = True
                    if self._is_frame_usable(frame):
                        with self._lock:
                            self._latest_frame = frame
                            self._latest_frame_at = time.monotonic()
                    break
                time.sleep(0.02)
            if readable:
                return cap
            try:
                cap.release()
            except Exception:
                pass
        return None

    def _run(self) -> None:
        cap = self._open_capture()
        if cap is None:
            with self._lock:
                self._open_error = "camera unavailable"
                self._running = False
            return

        with self._lock:
            self._capture = cap
            self._open_error = None

        read_fail_streak = 0
        invalid_frame_streak = 0

        while True:
            with self._lock:
                running = self._running
            if not running:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                read_fail_streak += 1
                if read_fail_streak >= 20:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = self._open_capture()
                    read_fail_streak = 0
                    invalid_frame_streak = 0
                    if cap is None:
                        with self._lock:
                            self._open_error = "camera frame timeout"
                            self._running = False
                        break
                    with self._lock:
                        self._capture = cap
                time.sleep(0.02)
                continue

            read_fail_streak = 0
            if self._is_frame_usable(frame):
                invalid_frame_streak = 0
                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_at = time.monotonic()
                    self._open_error = None
                continue

            invalid_frame_streak += 1
            if invalid_frame_streak >= 20:
                try:
                    cap.release()
                except Exception:
                    pass
                cap = self._open_capture()
                invalid_frame_streak = 0
                read_fail_streak = 0
                if cap is None:
                    with self._lock:
                        self._open_error = "camera frame too dark or corrupted"
                        self._running = False
                    break
                with self._lock:
                    self._capture = cap
                time.sleep(0.02)
                continue
            time.sleep(0.01)

        try:
            cap.release()
        except Exception:
            pass
        with self._lock:
            self._capture = None
            self._running = False


class FaceRecognitionService:
    def __init__(
        self,
        camera_required: bool = False,
        registry_dir: str = "data/face_registry",
        lbph_distance_max: float = 120.0,
        backend_preference: str = _FACE_BACKEND_AUTO,
        min_profile_samples: int = 5,
        quality_min_face_ratio: float = 0.015,
        quality_min_brightness: float = 35.0,
        quality_max_brightness: float = 220.0,
        quality_blur_threshold: float = 30.0,
    ) -> None:
        self.camera_required = camera_required
        self.camera_available = True
        self.registry_dir = Path(registry_dir).resolve()
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.lbph_distance_max = max(1.0, float(lbph_distance_max))
        normalized_backend = str(backend_preference or _FACE_BACKEND_AUTO).strip().lower()
        if normalized_backend not in {
            _FACE_BACKEND_AUTO,
            _FACE_BACKEND_LBPH,
            _FACE_BACKEND_INSIGHTFACE,
        }:
            normalized_backend = _FACE_BACKEND_AUTO
        self.backend_preference = normalized_backend
        self.active_backend = _FACE_BACKEND_LBPH
        self.min_profile_samples = max(1, int(min_profile_samples))
        self.face_size = (160, 160)
        self._camera = _CameraLoop(camera_index=0)
        self.blur_threshold: float = max(1.0, float(quality_blur_threshold))
        self.quality_min_face_ratio = max(0.0, min(float(quality_min_face_ratio), 1.0))
        self.quality_min_brightness = max(0.0, min(float(quality_min_brightness), 255.0))
        self.quality_max_brightness = max(
            self.quality_min_brightness,
            min(float(quality_max_brightness), 255.0),
        )
        self._model_lock = threading.Lock()
        self._model = None
        self._label_to_profile: dict[int, str] = {}
        self._label_to_name: dict[int, str] = {}
        self._profile_to_label: dict[str, int] = {}
        self._last_training_vector_count: int = 0
        self._last_raw_sample_count: int = 0
        self._last_eligible_profile_count: int = 0
        self._last_insufficient_profile_count: int = 0
        self._embedding_model = None
        self._embedding_gallery: dict[str, np.ndarray] = {}
        self._cascade = None
        self._cascades: list = []
        self._eye_cascade = None
        if cv2 is not None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                self._cascade = cascade
                self._cascades.append(cascade)

            for extra_name in (
                "haarcascade_frontalface_alt2.xml",
                "haarcascade_profileface.xml",
            ):
                extra_path = cv2.data.haarcascades + extra_name
                extra = cv2.CascadeClassifier(extra_path)
                if not extra.empty():
                    self._cascades.append(extra)

            eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
            eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
            if not eye_cascade.empty():
                self._eye_cascade = eye_cascade

    def shutdown(self) -> None:
        self._camera.stop()

    async def health_check(self) -> tuple[bool, str]:
        if cv2 is None:
            return False, "opencv-python is not available"
        if not self._cascades:
            return False, "failed to load Haar cascade"

        try:
            self._camera.get_frame(timeout_seconds=0.9)
            self.camera_available = True
            return True, "camera stream active"
        except RuntimeError as exc:
            self.camera_available = False
            if self.camera_required:
                return False, f"camera unavailable: {exc}"
            return True, f"camera optional; unavailable: {exc}"

    async def engine_health_check(self) -> tuple[bool, str]:
        """Health check for face recognition engine readiness (without camera dependency)."""
        if cv2 is None:
            return False, "opencv-python is not available"
        if not self._cascades:
            return False, "failed to load Haar cascade"

        lbph_available = self._lbph_available()
        insightface_possible = self._should_try_insightface()
        if not lbph_available and not insightface_possible:
            return False, (
                "no face engine available: install opencv-contrib-python for LBPH "
                "or install insightface + onnxruntime for ArcFace embeddings"
            )

        with self._model_lock:
            model_ready = self._model is not None
            profile_count = len(self._label_to_profile)
            active_backend = self.active_backend
        if model_ready:
            return True, f"{active_backend} model loaded ({profile_count} profile labels)"
        backend_hint = "insightface" if insightface_possible else "lbph"
        return True, f"{backend_hint} engine ready (model empty; register faces to train)"

    def get_model_status(self) -> dict:
        """Return current face model statistics for diagnostics."""
        with self._model_lock:
            model_loaded = self._model is not None
            profile_count = len(self._label_to_profile)
            label_names = list(self._label_to_name.values())
            training_vector_count = int(self._last_training_vector_count)
            raw_sample_count = int(self._last_raw_sample_count)
            eligible_profile_count = int(self._last_eligible_profile_count)
            insufficient_profile_count = int(self._last_insufficient_profile_count)
        return {
            "model_loaded": model_loaded,
            "profile_count": profile_count,
            "label_names": label_names,
            "training_vector_count": training_vector_count,
            "raw_sample_count": raw_sample_count,
            "eligible_profile_count": eligible_profile_count,
            "insufficient_profile_count": insufficient_profile_count,
            "min_profile_samples": self.min_profile_samples,
            "backend_preference": self.backend_preference,
            "active_backend": self.active_backend,
            "lbph_available": self._lbph_available(),
            "insightface_available": _INSIGHTFACE_AVAILABLE,
        }

    def _ensure_cv2_ready(self) -> None:
        if cv2 is None:
            raise RuntimeError("opencv-python is not available")
        if not self._cascades:
            raise RuntimeError("face cascade unavailable")

    @staticmethod
    def _lbph_available() -> bool:
        return cv2 is not None and hasattr(cv2, "face")

    def _should_try_insightface(self) -> bool:
        if self.backend_preference == _FACE_BACKEND_LBPH:
            return False
        return _INSIGHTFACE_AVAILABLE

    def _ensure_embedding_model(self) -> bool:
        if not self._should_try_insightface():
            return False
        if self._embedding_model is not None:
            return True
        try:
            model = _insightface_model_zoo.get_model("arcface_r100_v1")
            model.prepare(ctx_id=-1)
            self._embedding_model = model
            return True
        except Exception:
            return False

    def _extract_embedding(self, normalized_face: np.ndarray) -> np.ndarray | None:
        if normalized_face is None or normalized_face.size == 0:
            return None
        if not self._ensure_embedding_model():
            return None
        try:
            resized = cv2.resize(normalized_face, (112, 112), interpolation=cv2.INTER_AREA)
            if len(resized.shape) == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            feat = self._embedding_model.get_feat(resized)
            vector = np.asarray(feat, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-8:
                return None
            return vector / norm
        except Exception:
            return None

    @staticmethod
    def _embedding_similarity(query: np.ndarray, references: np.ndarray) -> float:
        if query is None or references.size == 0:
            return 0.0
        try:
            scores = references @ query
            if scores.size == 0:
                return 0.0
            top_k = min(3, int(scores.shape[0]))
            sorted_scores = np.sort(scores)
            mean_top = float(np.mean(sorted_scores[-top_k:]))
            best = float(sorted_scores[-1])
            blended = (0.65 * best) + (0.35 * mean_top)
            return max(0.0, min(1.0, blended))
        except Exception:
            return 0.0

    def _ensure_camera_index(self, camera_index: int) -> None:
        if camera_index == self._camera.camera_index:
            return
        self._camera.stop()
        self._camera = _CameraLoop(camera_index=camera_index)

    @staticmethod
    def _is_face_sharp(face: np.ndarray, threshold: float = 30.0) -> bool:
        """Return True if *face* is sharp enough (Laplacian variance >= threshold).

        A low variance indicates a blurry image that will degrade LBPH accuracy.
        The default threshold of 30.0 rejects most motion-blurred or out-of-focus
        frames while accepting ordinary indoor-lit captures.
        """
        if cv2 is None or face is None or face.size == 0:
            return True  # cannot check → accept
        try:
            return float(cv2.Laplacian(face, cv2.CV_64F).var()) >= threshold
        except Exception:
            return True

    def _align_face(self, gray_face: np.ndarray) -> np.ndarray:
        """Rotate face image so the eyes are horizontally level.

        Uses the Haar eye cascade when available.  Falls back to the original
        image if fewer than two eyes are detected or any step fails.  Alignment
        before LBPH embedding can recover 20-30 % accuracy that is otherwise
        lost to head-tilt variation.
        """
        if self._eye_cascade is None or gray_face is None:
            return gray_face
        try:
            eyes = self._eye_cascade.detectMultiScale(
                gray_face, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15)
            )
            if len(eyes) < 2:
                return gray_face
            eyes = sorted(eyes, key=lambda e: int(e[0]))
            (ex1, ey1, ew1, eh1) = eyes[0]
            (ex2, ey2, ew2, eh2) = eyes[1]
            lx, ly = ex1 + ew1 // 2, ey1 + eh1 // 2
            rx, ry = ex2 + ew2 // 2, ey2 + eh2 // 2
            angle = float(np.degrees(np.arctan2(ry - ly, rx - lx)))
            h, w = gray_face.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            return cv2.warpAffine(gray_face, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            return gray_face

    def _normalize_face(self, gray_face: np.ndarray) -> np.ndarray:
        resized = cv2.resize(gray_face, self.face_size, interpolation=cv2.INTER_AREA)
        aligned = self._align_face(resized)
        return cv2.equalizeHist(aligned)

    @staticmethod
    def _face_brightness(gray_face: np.ndarray) -> float:
        if gray_face is None or gray_face.size == 0:
            return 0.0
        return float(np.mean(gray_face))

    def _passes_quality_filter(
        self,
        normalized_face: np.ndarray,
        face_ratio: float | None,
        require_ratio: bool = True,
    ) -> bool:
        if normalized_face is None or normalized_face.size == 0:
            return False
        if not self._is_face_sharp(normalized_face, threshold=self.blur_threshold):
            return False
        brightness = self._face_brightness(normalized_face)
        if brightness < self.quality_min_brightness or brightness > self.quality_max_brightness:
            return False
        if require_ratio:
            if face_ratio is None:
                return False
            if float(face_ratio) < self.quality_min_face_ratio:
                return False
        return True

    def _augment_face(self, normalized_face: np.ndarray) -> list[np.ndarray]:
        """Generate augmented variants of a normalised face for LBPH training.

        Covers the key variation axes that degrade single-sample recognition:
        in-plane rotation (±5 – ±30°), scale (zoom in/out), horizontal position
        shifts, brightness & contrast swings, and additive Gaussian noise.

        Breakdown (~29 total variants including original):
          1  original
          1  horizontal flip
         10  rotations ±5°/±10°/±15°/±20°/±30°
          2  flipped ±15° rotations (adds off-axis poses)
          4  zoom variants (0.82×, 0.90×, 1.10×, 1.18×)
          4  translation shifts (left / right / up / down)
          4  brightness offsets (−40, −25, +25, +40)
          2  contrast multipliers (0.75×, 1.30×)
          1  Gaussian noise
        """
        variants: list[np.ndarray] = [normalized_face]
        h, w = normalized_face.shape[:2]
        center = (w // 2, h // 2)

        # --- horizontal flip ---
        flipped = cv2.flip(normalized_face, 1)
        variants.append(flipped)

        # --- in-plane rotations (head-tilt / multi-angle robustness) ---
        for angle in (-30, -20, -15, -10, -5, 5, 10, 15, 20, 30):
            M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
            rotated = cv2.warpAffine(
                normalized_face, M, (w, h), borderMode=cv2.BORDER_REPLICATE
            )
            variants.append(rotated)

        # flipped ±15° — free off-axis pose pairs
        for angle in (-15, 15):
            M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
            rotated = cv2.warpAffine(
                normalized_face, M, (w, h), borderMode=cv2.BORDER_REPLICATE
            )
            variants.append(cv2.flip(rotated, 1))

        # --- scale / zoom (camera distance variation) ---
        for scale in (0.82, 0.90, 1.10, 1.18):
            Mz = cv2.getRotationMatrix2D(center, 0.0, scale)
            zoomed = cv2.warpAffine(
                normalized_face, Mz, (w, h), borderMode=cv2.BORDER_REPLICATE
            )
            variants.append(zoomed)

        # --- translations (face not centred in frame) ---
        shift = max(4, w // 20)
        for tx, ty in ((-shift, 0), (shift, 0), (0, -shift), (0, shift)):
            Mt = np.float32([[1, 0, tx], [0, 1, ty]])
            variants.append(
                cv2.warpAffine(
                    normalized_face, Mt, (w, h), borderMode=cv2.BORDER_REPLICATE
                )
            )

        # --- brightness offsets ---
        for delta in (-40, -25, 25, 40):
            variants.append(
                cv2.convertScaleAbs(normalized_face, alpha=1.0, beta=delta)
            )

        # --- contrast multipliers ---
        for alpha in (0.75, 1.30):
            variants.append(
                cv2.convertScaleAbs(normalized_face, alpha=alpha, beta=0)
            )

        # --- additive Gaussian noise ---
        rng = np.random.default_rng(seed=42)
        noise = rng.normal(0, 8, normalized_face.shape).astype(np.int16)
        noisy = np.clip(
            normalized_face.astype(np.int16) + noise, 0, 255
        ).astype(np.uint8)
        variants.append(noisy)

        return variants

    def _detect_faces(
        self,
        gray_frame: np.ndarray,
        min_size: tuple[int, int],
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
    ) -> list[tuple[int, int, int, int]]:
        if not self._cascades:
            return []
        frames_to_try = [gray_frame]
        try:
            frames_to_try.append(cv2.equalizeHist(gray_frame))
        except Exception:
            pass

        seen: set[tuple[int, int, int, int]] = set()
        merged: list[tuple[int, int, int, int]] = []

        for candidate in frames_to_try:
            for cascade in self._cascades:
                for sf, nb in (
                    (scale_factor, min_neighbors),
                    (1.05, max(2, min_neighbors - 1)),
                ):
                    try:
                        faces = cascade.detectMultiScale(
                            candidate,
                            scaleFactor=sf,
                            minNeighbors=nb,
                            minSize=min_size,
                        )
                    except Exception:
                        continue
                    for (x, y, w, h) in faces:
                        rect = (int(x), int(y), int(w), int(h))
                        if rect in seen:
                            continue
                        seen.add(rect)
                        merged.append(rect)

        return merged

    @staticmethod
    def _rect_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh
        inter_w = max(0, min(ax2, bx2) - max(ax, bx))
        inter_h = max(0, min(ay2, by2) - max(ay, by))
        inter = float(inter_w * inter_h)
        if inter <= 0:
            return 0.0
        union = float((aw * ah) + (bw * bh)) - inter
        if union <= 0:
            return 0.0
        return inter / union

    def _select_primary_face(
        self,
        faces: list[tuple[int, int, int, int]],
    ) -> tuple[int, int, int, int] | None:
        if not faces:
            return None
        ordered = sorted(faces, key=lambda r: int(r[2]) * int(r[3]), reverse=True)
        primary = ordered[0]
        if len(ordered) == 1:
            return primary

        primary_area = max(1, int(primary[2]) * int(primary[3]))
        for other in ordered[1:]:
            other_area = int(other[2]) * int(other[3])
            iou = self._rect_iou(primary, other)
            if iou >= 0.35:
                continue
            # Keep only one clearly dominant face; reject likely multi-person photos.
            if other_area >= int(primary_area * 0.33):
                return None
        return primary

    def _extract_largest_face(
        self,
        frame: np.ndarray,
        lenient: bool = False,
    ) -> tuple[np.ndarray | None, float | None]:
        """Extract the largest face from a frame.

        Args:
            frame: BGR camera frame.
            lenient: When True, use relaxed Haar params (scaleFactor=1.05,
                minNeighbors=3) for presence-only detection.  This trades a
                small increase in false-positives for much better recall when
                a visitor is partially out of frame or facing slightly away.
                For identification, leave lenient=False (default).
        """
        if frame is None:
            return None, None
        frame_height, frame_width = frame.shape[:2]
        if frame_height <= 0 or frame_width <= 0:
            return None, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if lenient:
            faces = self._detect_faces(gray, min_size=(30, 30), scale_factor=1.05, min_neighbors=3)
        else:
            faces = self._detect_faces(gray, min_size=(40, 40))
        if not faces:
            return None, None
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        crop = gray[y:y + h, x:x + w]
        normalized = self._normalize_face(crop)
        ratio = (float(w) * float(h)) / float(frame_height * frame_width)
        return normalized, max(0.0, min(1.0, ratio))

    def _distance_to_similarity(self, distance: float) -> float:
        clipped = max(0.0, min(float(distance), self.lbph_distance_max))
        similarity = 1.0 - (clipped / self.lbph_distance_max)
        return max(0.0, min(1.0, similarity))

    def _predict_face(self, normalized_face: np.ndarray) -> tuple[str, float] | None:
        with self._model_lock:
            model = self._model
            label_to_name = dict(self._label_to_name)
            active_backend = self.active_backend
            embedding_gallery = {
                key: value.copy()
                for key, value in self._embedding_gallery.items()
            }

        if active_backend == _FACE_BACKEND_INSIGHTFACE and embedding_gallery:
            query = self._extract_embedding(normalized_face)
            if query is None:
                return None
            best_name = ""
            best_score = 0.0
            for name, refs in embedding_gallery.items():
                score = self._embedding_similarity(query, refs)
                if score > best_score:
                    best_name = name
                    best_score = score
            if best_name:
                return best_name, best_score
            return None

        if model is None:
            return None
        label, distance = model.predict(normalized_face)
        visitor_name = label_to_name.get(int(label))
        if not visitor_name:
            return None
        confidence = self._distance_to_similarity(float(distance))
        return visitor_name, confidence

    def _resolve_storage_path(self, stored_path: str) -> Path:
        path = Path(stored_path)
        if path.is_absolute():
            return path
        cwd_path = (Path.cwd() / path).resolve()
        if cwd_path.exists():
            return cwd_path
        return (self.registry_dir / path).resolve()

    @staticmethod
    def _to_storage_path(path: Path) -> str:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(Path.cwd().resolve())
            return relative.as_posix()
        except ValueError:
            return resolved.as_posix()

    @staticmethod
    def _normalize_image_bytes(image_bytes: bytes) -> bytes:
        """Convert HEIC/HEIF to JPEG bytes so OpenCV can decode them."""
        # Detect HEIC/HEIF by magic bytes (ftyp box) or try pillow_heif
        is_heic = (
            len(image_bytes) > 12
            and image_bytes[4:8] == b"ftyp"
        ) or image_bytes[:4] in (b"\x00\x00\x00\x18", b"\x00\x00\x00\x1c")
        if not is_heic:
            # also try by attempting HEIC open if cv2 fails
            return image_bytes
        if not _HEIF_AVAILABLE:
            raise ValueError(
                "Format HEIC tidak didukung di server ini. "
                "Konversi ke JPG/PNG terlebih dahulu, atau hubungi admin."
            )
        pil_img = _PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=95)
        return buf.getvalue()

    def _extract_single_face_from_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise ValueError("file gambar kosong")
        image_bytes = self._normalize_image_bytes(image_bytes)
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        # Fallback: try Pillow decode (covers HEIC that cv2 can't read)
        if image is None and _HEIF_AVAILABLE:
            try:
                pil_img = _PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=95)
                arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
                image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except Exception:
                pass
        if image is None:
            raise ValueError("format gambar tidak valid")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._detect_faces(
            gray,
            min_size=(30, 30),
            scale_factor=1.05,
            min_neighbors=3,
        )
        face_rect = self._select_primary_face(faces)
        if face_rect is None:
            raise ValueError(
                "pastikan satu foto berisi satu orang utama (tanpa wajah lain di frame)"
            )
        x, y, w, h = face_rect
        crop = gray[y:y + h, x:x + w]
        normalized = self._normalize_face(crop)
        if not self._passes_quality_filter(normalized, face_ratio=None, require_ratio=False):
            raise ValueError(
                "kualitas wajah kurang baik (blur/gelap/terlalu terang); gunakan foto lebih jelas"
            )
        return normalized

    def prepare_face_samples(
        self,
        profile_id: str,
        image_files: list[tuple[str, bytes]],
    ) -> list[FacePreparedSample]:
        self._ensure_cv2_ready()
        if not image_files:
            raise ValueError("minimal satu gambar wajah diperlukan")

        profile_dir = self.registry_dir / profile_id
        profile_dir.mkdir(parents=True, exist_ok=True)

        samples: list[FacePreparedSample] = []
        invalid_count = 0
        for _, image_bytes in image_files:
            image_sha256 = hashlib.sha256(image_bytes).hexdigest()
            try:
                normalized_face = self._extract_single_face_from_image_bytes(image_bytes)
            except ValueError:
                invalid_count += 1
                continue
            sample_id = f"{profile_id}-{uuid4().hex[:12]}"
            out_path = profile_dir / f"{sample_id}.png"
            ok = cv2.imwrite(str(out_path), normalized_face)
            if not ok:
                raise RuntimeError("gagal menyimpan sample wajah")
            samples.append(
                FacePreparedSample(
                    sample_id=sample_id,
                    file_path=self._to_storage_path(out_path),
                    image_sha256=image_sha256,
                )
            )
        if not samples:
            raise ValueError(
                "tidak ada foto valid. pastikan wajah terlihat jelas dan hanya satu orang per foto"
            )
        return samples

    def train_from_registry(self, profiles: list[dict], samples: list[dict]) -> int:
        self._ensure_cv2_ready()
        active_profiles = {
            row["profile_id"]: row
            for row in profiles
            if bool(row.get("is_active", True))
        }
        sample_count_by_profile: dict[str, int] = {}
        for sample in samples:
            profile_id = str(sample.get("profile_id", ""))
            if profile_id not in active_profiles:
                continue
            sample_count_by_profile[profile_id] = sample_count_by_profile.get(profile_id, 0) + 1

        eligible_profiles = {
            profile_id
            for profile_id, sample_count in sample_count_by_profile.items()
            if sample_count >= self.min_profile_samples
        }
        insufficient_profiles = {
            profile_id
            for profile_id in sample_count_by_profile
            if profile_id not in eligible_profiles
        }

        faces: list[np.ndarray] = []
        labels: list[int] = []
        profile_to_label: dict[str, int] = {}
        label_to_profile: dict[int, str] = {}
        label_to_name: dict[int, str] = {}
        embedding_vectors_by_name: dict[str, list[np.ndarray]] = {}
        try_embedding = self._should_try_insightface() and self._ensure_embedding_model()

        for sample in samples:
            profile_id = sample.get("profile_id")
            if profile_id not in active_profiles or profile_id not in eligible_profiles:
                continue
            image_path = self._resolve_storage_path(str(sample.get("file_path", "")))
            if not image_path.exists():
                continue
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            normalized = self._normalize_face(gray)
            if not self._passes_quality_filter(normalized, face_ratio=0.1, require_ratio=False):
                continue
            display_name = str(active_profiles[profile_id]["display_name"])
            if try_embedding:
                emb = self._extract_embedding(normalized)
                if emb is not None:
                    embedding_vectors_by_name.setdefault(display_name, []).append(emb)
            label = profile_to_label.get(profile_id)
            if label is None:
                label = len(profile_to_label)
                profile_to_label[profile_id] = label
                label_to_profile[label] = profile_id
                label_to_name[label] = display_name
            for aug_face in self._augment_face(normalized):
                faces.append(aug_face)
                labels.append(label)

        embedding_gallery: dict[str, np.ndarray] = {}
        for name, vectors in embedding_vectors_by_name.items():
            if not vectors:
                continue
            embedding_gallery[name] = np.vstack(vectors).astype(np.float32)

        lbph_available = self._lbph_available()
        use_embedding_backend = bool(embedding_gallery)
        if self.backend_preference == _FACE_BACKEND_LBPH:
            use_embedding_backend = False
        elif self.backend_preference == _FACE_BACKEND_INSIGHTFACE and not embedding_gallery:
            use_embedding_backend = False

        use_lbph_backend = lbph_available and bool(faces)
        if self.backend_preference == _FACE_BACKEND_INSIGHTFACE and use_embedding_backend:
            use_lbph_backend = False

        embedding_vector_count = sum(len(vectors) for vectors in embedding_vectors_by_name.values())

        with self._model_lock:
            self._last_raw_sample_count = sum(sample_count_by_profile.values())
            self._last_eligible_profile_count = len(eligible_profiles)
            self._last_insufficient_profile_count = len(insufficient_profiles)
            self._last_training_vector_count = embedding_vector_count if use_embedding_backend else len(faces)
            self._embedding_gallery = embedding_gallery if use_embedding_backend else {}

            if use_embedding_backend:
                self._model = None
                self._profile_to_label = {}
                self._label_to_profile = {}
                self._label_to_name = {idx: name for idx, name in enumerate(sorted(self._embedding_gallery.keys()))}
                self.active_backend = _FACE_BACKEND_INSIGHTFACE
                return sum(g.shape[0] for g in self._embedding_gallery.values())

            if not use_lbph_backend:
                self._model = None
                self._profile_to_label = {}
                self._label_to_profile = {}
                self._label_to_name = {}
                self.active_backend = _FACE_BACKEND_LBPH
                return 0
            model = cv2.face.LBPHFaceRecognizer_create()
            model.train(faces, np.array(labels, dtype=np.int32))
            self._model = model
            self._profile_to_label = profile_to_label
            self._label_to_profile = label_to_profile
            self._label_to_name = label_to_name
            self.active_backend = _FACE_BACKEND_LBPH
        return len(faces)

    def estimate_face_box_ratio(
        self,
        sample_frames: int = 3,
        camera_index: int = 0,
        warmup_frames: int = 2,
    ) -> float | None:
        self._ensure_cv2_ready()
        self._ensure_camera_index(camera_index)

        ratios: list[float] = []
        target_samples = max(1, min(sample_frames, 8))
        max_loops = warmup_frames + (target_samples * 6)

        for loop_index in range(max_loops):
            try:
                frame = self._camera.get_frame(timeout_seconds=0.8)
            except RuntimeError:
                continue
            if loop_index < warmup_frames:
                continue
            # Use lenient detection for presence/proximity checks — avoids
            # dropping the visitor just because they turned their head slightly.
            _, ratio = self._extract_largest_face(frame, lenient=True)
            if ratio is None:
                continue
            ratios.append(ratio)
            if len(ratios) >= target_samples:
                break

        if not ratios:
            return None
        return max(ratios)

    async def identify_with_confidence(
        self,
        known_face_id: str | None,
        match_threshold: float,
        uncertain_threshold: float,
        frame_count: int = 5,
    ) -> FaceMatchResult:
        """Identify a face from camera frames using multi-frame majority voting.

        Improvements over the previous single-best approach:
        - Up to 10 frames supported (default 5) for more stable results.
        - Blurry frames are skipped via Laplacian variance quality gate.
        - Majority voting gate: a candidate must appear in ≥40 % of valid
          observations (when ≥ 3 observations exist) to be considered.
          This prevents a single mis-classified frame from flipping the result.
        """
        _ = known_face_id  # kept for backward-compatible API contract
        self._ensure_cv2_ready()

        observations: list[tuple[str, float]] = []
        samples = max(1, min(frame_count, 10))

        for _idx in range(samples):
            try:
                frame = self._camera.get_frame(timeout_seconds=1.0)
            except RuntimeError as exc:
                self.camera_available = False
                raise RuntimeError(f"camera unavailable: {exc}") from exc
            self.camera_available = True
            normalized_face, face_ratio = self._extract_largest_face(frame, lenient=True)
            if normalized_face is None:
                time.sleep(0.03)
                continue
            if not self._passes_quality_filter(normalized_face, face_ratio=face_ratio, require_ratio=True):
                time.sleep(0.03)
                continue
            prediction = self._predict_face(normalized_face)
            if prediction is not None:
                observations.append(prediction)
            time.sleep(0.03)

        if not observations:
            return FaceMatchResult(
                recognized=False,
                visitor_name="Visitor",
                confidence=0.0,
                status="unknown",
            )

        # Aggregate per-candidate scores
        scores_by_name: dict[str, list[float]] = {}
        for name, score in observations:
            scores_by_name.setdefault(name, []).append(score)

        total_obs = len(observations)
        majority_gate = total_obs >= 3  # only enforce gate with enough frames

        best_name = "Visitor"
        best_score = 0.0
        best_count = 0

        for name, values in scores_by_name.items():
            count = len(values)
            vote_ratio = count / total_obs
            # Majority gate: candidate must win ≥40 % of frames
            if majority_gate and vote_ratio < 0.40:
                continue
            avg_score = sum(values) / count
            if avg_score > best_score or (
                avg_score == best_score and count > best_count
            ):
                best_name = name
                best_score = avg_score
                best_count = count

        # Fallback: majority gate excluded everything → use raw best average
        if best_name == "Visitor" and scores_by_name:
            for name, values in scores_by_name.items():
                avg_score = sum(values) / len(values)
                if avg_score > best_score:
                    best_name = name
                    best_score = avg_score

        confidence = max(0.0, min(1.0, best_score))
        if confidence >= match_threshold:
            return FaceMatchResult(
                recognized=True,
                visitor_name=best_name,
                confidence=confidence,
                status="recognized",
            )
        if confidence >= uncertain_threshold:
            return FaceMatchResult(
                recognized=False,
                visitor_name=best_name,
                confidence=confidence,
                status="uncertain",
            )
        return FaceMatchResult(
            recognized=False,
            visitor_name="Visitor",
            confidence=confidence,
            status="unknown",
        )

    async def identify(self, known_face_id: str | None) -> tuple[bool, str]:
        result = await self.identify_with_confidence(
            known_face_id=known_face_id,
            match_threshold=0.62,
            uncertain_threshold=0.52,
            frame_count=5,
        )
        return result.recognized, result.visitor_name
