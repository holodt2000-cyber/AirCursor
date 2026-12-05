#!/usr/bin/env python3
"""AirCursor — управление курсором мыши жестами руки.

Один видеопоток с камеры -> детектор кисти (MediaPipe HandLandmarker или
YOLOv8-pose) -> нормализованные 21 точка -> контроллер мыши.

Жесты:
    * наведение           — позиция основания указательного пальца (точка 5);
    * левая кнопка        — сведение большого и указательного (4 + 8);
    * правая кнопка       — сведение большого и среднего (4 + 12);
    * выход               — клавиша q или Esc в окне предпросмотра.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

THUMB_TIP, INDEX_TIP, MIDDLE_TIP, INDEX_MCP = 4, 8, 12, 5

MEDIAPIPE_MODELS = (
    MODELS_DIR / "hand_landmarker.task",
    ROOT / "hand_landmarker.task",
)
YOLO_MODELS = (MODELS_DIR / "hand_pose_yolov8n.pt",)


# --------------------------------------------------------------------------- #
#  Точки и геометрия
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Landmark:
    """Точка кисти в нормализованных координатах кадра (0..1)."""

    x: float
    y: float
    z: float = 0.0


def distance(a: Landmark, b: Landmark) -> float:
    """Пространственное расстояние между точками в нормализованных единицах."""
    return float(np.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2))


# --------------------------------------------------------------------------- #
#  Бэкенды детекции
# --------------------------------------------------------------------------- #
class MediaPipeBackend:
    """HandLandmarker из MediaPipe Tasks в режиме LIVE_STREAM."""

    name = "mediapipe"

    def __init__(
        self,
        model_path: Path,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7,
        num_hands: int = 1,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._latest = None
        self._last_timestamp = 0

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            result_callback=self._on_result,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _on_result(self, result, _output_image, _timestamp_ms) -> None:
        self._latest = result

    def detect(self, frame_bgr: np.ndarray) -> list[Landmark]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        timestamp = int(time.monotonic() * 1000)
        if timestamp <= self._last_timestamp:
            timestamp = self._last_timestamp + 1
        self._last_timestamp = timestamp

        self._landmarker.detect_async(mp_image, timestamp)

        result = self._latest
        if result is None or not result.hand_landmarks:
            return []
        return [Landmark(lm.x, lm.y, lm.z) for lm in result.hand_landmarks[0]]

    def close(self) -> None:
        self._landmarker.close()


class YoloPoseBackend:
    """YOLOv8-pose, дообученный на 21 точке кисти (класс R_hand).

    Порядок точек совпадает со схемой MediaPipe, поэтому остальной код
    не зависит от выбранного бэкенда.
    """

    name = "yolo"

    def __init__(self, model_path: Path, confidence: float = 0.35) -> None:
        from ultralytics import YOLO

        self._model = YOLO(str(model_path))
        self._confidence = confidence

    def detect(self, frame_bgr: np.ndarray) -> list[Landmark]:
        result = self._model.predict(
            frame_bgr, conf=self._confidence, verbose=False, device="cpu"
        )[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            return []

        points = result.keypoints.xyn[0].cpu().numpy()
        return [Landmark(float(x), float(y), 0.0) for x, y in points]

    def close(self) -> None:
        return None


# --------------------------------------------------------------------------- #
#  Настройки и контроллер мыши
# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    smoothing: float = 0.5
    box_min: float = 0.10
    box_max: float = 0.90
    click_dist: float = 0.040
    release_dist: float = 0.070
    release_frames: int = 3
    snap_after_frames: int = 8
    right_click: bool = True
    right_click_cooldown: float = 0.4


class MouseController:
    """Переводит точки кисти в перемещение курсора и нажатия кнопок."""

    def __init__(self, settings: Settings, dry_run: bool = False) -> None:
        self.settings = settings
        self.dry_run = dry_run
        self._gui = None

        if dry_run:
            self.screen_w, self.screen_h = 1920, 1080
        else:
            import pyautogui

            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0
            self._gui = pyautogui
            self.screen_w, self.screen_h = pyautogui.size()

        self.x = self.screen_w // 2
        self.y = self.screen_h // 2

        self.left_down = False
        self.right_down = False
        self.lost_frames = 0
        self._release_counter = 0
        self._right_cooldown_until = 0.0

        self.d_left = 0.0
        self.d_right = 0.0

    # -- управление кнопками ------------------------------------------------ #
    def _press_left(self) -> None:
        if not self.dry_run and not self.left_down:
            self._gui.mouseDown(button="left")
        self.left_down = True

    def _release_left(self) -> None:
        if not self.dry_run and self.left_down:
            self._gui.mouseUp(button="left")
        self.left_down = False
        self._release_counter = 0

    def _click_right(self) -> None:
        if not self.dry_run:
            self._gui.click(button="right")
        self.right_down = True

    def release_all(self) -> None:
        """Отпустить кнопки — вызывается при выходе и потере руки."""
        self._release_left()
        self.right_down = False

    # -- основной шаг ------------------------------------------------------- #
    def update(self, hand: list[Landmark] | None, now: float) -> None:
        if hand is None or len(hand) < 21:
            self.lost_frames += 1
            if self.lost_frames >= self.settings.snap_after_frames:
                self.release_all()
            return

        settings = self.settings
        snap = self.lost_frames >= settings.snap_after_frames
        self.lost_frames = 0

        # Курсор ведём по основанию указательного пальца.
        anchor = hand[INDEX_MCP]
        raw_x = np.interp(
            anchor.x, [settings.box_min, settings.box_max], [0, self.screen_w]
        )
        raw_y = np.interp(
            anchor.y, [settings.box_min, settings.box_max], [0, self.screen_h]
        )

        if snap:
            self.x, self.y = int(raw_x), int(raw_y)
        else:
            alpha = settings.smoothing
            self.x = int(self.x * alpha + raw_x * (1 - alpha))
            self.y = int(self.y * alpha + raw_y * (1 - alpha))

        if not self.dry_run:
            self._gui.moveTo(self.x, self.y)

        self.d_left = distance(hand[THUMB_TIP], hand[INDEX_TIP])
        self.d_right = distance(hand[THUMB_TIP], hand[MIDDLE_TIP])

        # Левая кнопка: гистерезис, чтобы не было дребезга на границе порога.
        if self.d_left < settings.click_dist:
            self._release_counter = 0
            if not self.left_down:
                self._press_left()
        elif self.d_left > settings.release_dist and self.left_down:
            self._release_counter += 1
            if self._release_counter >= settings.release_frames:
                self._release_left()
        else:
            self._release_counter = 0

        # Правая кнопка: одиночное нажатие с паузой.
        if settings.right_click:
            if self.d_right < settings.click_dist and now >= self._right_cooldown_until:
                self._click_right()
                self._right_cooldown_until = now + settings.right_click_cooldown
            elif self.d_right > settings.release_dist:
                self.right_down = False


# --------------------------------------------------------------------------- #
#  Ввод / вывод
# --------------------------------------------------------------------------- #
def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw_overlay(
    frame: np.ndarray,
    hand: list[Landmark] | None,
    controller: MouseController,
    settings: Settings,
    fps: float,
    backend_name: str,
    debug: bool,
) -> None:
    h, w = frame.shape[:2]

    x0 = int(settings.box_min * w)
    x1 = int(settings.box_max * w)
    y0 = int(settings.box_min * h)
    y1 = int(settings.box_max * h)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (60, 60, 60), 1)

    if hand:
        if debug:
            for point in hand:
                cv2.circle(frame, (int(point.x * w), int(point.y * h)), 3, (0, 200, 255), -1)

        color = (0, 255, 0) if controller.left_down else (0, 0, 255)
        for index in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP):
            cv2.circle(frame, (int(hand[index].x * w), int(hand[index].y * h)), 8, color, 2)

    lines = [
        f"backend: {backend_name}   fps: {fps:4.1f}",
        f"LMB dist: {controller.d_left:.3f}  {'DOWN' if controller.left_down else 'up'}",
        f"RMB dist: {controller.d_right:.3f}",
        f"cursor: {controller.x}, {controller.y}",
    ]
    if not hand:
        lines.append("hand: not detected")

    for i, text in enumerate(lines):
        cv2.putText(
            frame, text, (10, 26 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 255), 2, cv2.LINE_AA,
        )


def resolve_model(explicit: str | None, candidates: tuple[Path, ...], hint: str) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        return path

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Не найдена модель ({hint}). Проверенные пути:\n  "
        + "\n  ".join(str(c) for c in candidates)
    )


def build_backend(args: argparse.Namespace):
    if args.backend == "yolo":
        path = resolve_model(args.model, YOLO_MODELS, "YOLOv8-pose, 21 точка")
        return YoloPoseBackend(path, confidence=args.yolo_conf)
    path = resolve_model(args.model, MEDIAPIPE_MODELS, "hand_landmarker.task")
    return MediaPipeBackend(path, num_hands=args.hands)


# --------------------------------------------------------------------------- #
#  Точка входа
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Управление курсором мыши жестами руки.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", choices=("mediapipe", "yolo"), default="mediapipe")
    parser.add_argument("--model", help="путь к файлу модели (по умолчанию из models/)")
    parser.add_argument("--camera", type=int, default=0, help="индекс камеры")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)

    group = parser.add_argument_group("управление курсором")
    group.add_argument("--smoothing", type=float, default=0.5,
                       help="0 — без сглаживания, ближе к 1 — плавнее и медленнее")
    group.add_argument("--box", type=float, nargs=2, metavar=("MIN", "MAX"),
                       default=(0.10, 0.90), help="активная зона кадра")
    group.add_argument("--click-dist", type=float, default=0.040)
    group.add_argument("--release-dist", type=float, default=0.070)
    group.add_argument("--release-frames", type=int, default=3)
    group.add_argument("--no-right-click", action="store_true",
                       help="отключить правую кнопку (жест большого и среднего)")

    group = parser.add_argument_group("прочее")
    group.add_argument("--yolo-conf", type=float, default=0.35)
    group.add_argument("--hands", type=int, default=1, help="число рук для MediaPipe")
    group.add_argument("--brighten", action="store_true",
                       help="поднять яркость/контраст (тёмная камера)")
    group.add_argument("--dry-run", action="store_true",
                       help="распознавать, но не управлять мышью")
    group.add_argument("--no-preview", action="store_true", help="без окна предпросмотра")
    group.add_argument("--debug", action="store_true", help="рисовать все 21 точку")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    settings = Settings(
        smoothing=args.smoothing,
        box_min=args.box[0],
        box_max=args.box[1],
        click_dist=args.click_dist,
        release_dist=args.release_dist,
        release_frames=args.release_frames,
        right_click=not args.no_right_click,
    )
    if settings.release_dist <= settings.click_dist:
        raise SystemExit("--release-dist должен быть больше --click-dist")

    backend = build_backend(args)
    controller = MouseController(settings, dry_run=args.dry_run)
    cap = open_camera(args.camera, args.width, args.height)

    if not cap.isOpened():
        backend.close()
        raise SystemExit(f"Не удалось открыть камеру с индексом {args.camera}")

    window = "AirCursor"
    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.brighten:
                frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=20)
            frame = cv2.flip(frame, 1)

            hand = backend.detect(frame) or None
            controller.update(hand, time.monotonic())

            now = time.monotonic()
            delta = now - prev_time
            prev_time = now
            if delta > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / delta) if fps else 1.0 / delta

            if not args.no_preview:
                draw_overlay(frame, hand, controller, settings, fps, backend.name, args.debug)
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        controller.release_all()
        cap.release()
        backend.close()
        if not args.no_preview:
            cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
