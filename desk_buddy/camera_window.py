"""Live camera preview window for Desk Buddy.

Shows a live camera feed from the Pi camera (index 0 / ov5647) together with
the latest image-detection result.

Camera hardware is managed by the shared :class:`desk_buddy.camera_service.CameraService`
(singleton), so the preview window and the vision detector share a single open
camera instead of fighting over the device.

Colors: Camera.read() already returns true RGB (it corrects libcamera's
inverted RGB888/BGR naming), so frames go straight into Pillow without any
channel conversion here.
"""

from __future__ import annotations

import os
import tempfile
import threading
from typing import Callable, Optional

import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

from desk_buddy.camera_service import camera_service
from desk_buddy.utils.logging import logger
from desk_buddy.vision.yolo_detector import YOLO_DISPLAY_NAME


class CameraWindow(tk.Toplevel):
    """Live camera preview window.

    Starts the shared camera on construction and keeps updating a preview
    frame until destroyed. Camera errors are logged rather than surfaced as
    blocking dialogs so the preview stays open alongside the AI window.
    """

    def __init__(
        self,
        parent,
        on_detection: Optional[Callable[[dict], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        on_take_picture: Optional[Callable[[], None]] = None,
        on_detection_toggle: Optional[Callable[[bool], None]] = None,
        detection_enabled: bool = True,
        transient: bool = True,
        compact: bool = False,
    ):
        super().__init__(parent)
        self.title("Desk Buddy - Camera")
        
        if compact:
            # Small corner window
            self.geometry("320x240")
            self.minsize(240, 180)
            self.attributes("-topmost", True)  # Stay on top
            self.overrideredirect(False)  # Keep window decorations for drag
        else:
            self.geometry("800x640")
            self.minsize(520, 420)
        
        if transient:
            self.transient(parent)

        self.svc = camera_service()
        self.on_detection = on_detection
        self.on_close = on_close
        self.on_take_picture = on_take_picture
        self.on_detection_toggle = on_detection_toggle
        self._detection_enabled = bool(detection_enabled)
        self._preview_after_id: Optional[str] = None
        self._running = False
        self._closing = False
        self._photo = None  # keep a reference so Tkinter doesn't garbage-collect
        self._image_id = None  # persistent canvas image (no delete/recreate)
        self._start_thread: Optional[threading.Thread] = None
        self._start_outcome: Optional[tuple[bool, str]] = None

        # Latest detection boxes (normalized 0-1 coords) drawn over the feed.
        self._detections: list[dict] = []
        self._detection_lock = threading.Lock()
        # Latest face-recognition results (normalized 0-1 boxes + labels).
        self._faces: list[dict] = []
        self._face_lock = threading.Lock()
        # Active search target box (normalized 0-1) drawn in yellow; None when
        # not searching/found. Drawn separately from regular detections.
        self._target_box: Optional[list[float]] = None
        self._target_label: Optional[str] = None
        self._target_lock = threading.Lock()
        self._got_first_frame = False

        self.var_detection = tk.BooleanVar(value=self._detection_enabled)

        self._create_widgets()
        self._start_camera()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI ---
    def _create_widgets(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        preview_frame = ttk.Frame(main, relief=tk.SUNKEN, borderwidth=1)
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.canvas = tk.Canvas(preview_frame, bg="#111111", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_resize)

        self.result_var = tk.StringVar(value="Camera starting...")
        self.result_label = ttk.Label(
            main, textvariable=self.result_var, font=('', 11, 'bold'),
            wraplength=740, justify=tk.CENTER,
        )
        self.result_label.pack(fill=tk.X, pady=(0, 6))

        self.stats_var = tk.StringVar(
            value=f"{YOLO_DISPLAY_NAME}: starting..."
        )
        self.stats_label = ttk.Label(
            main, textvariable=self.stats_var, foreground="#555555",
            justify=tk.CENTER,
        )
        self.stats_label.pack(fill=tk.X, pady=(0, 6))

        btn = ttk.Frame(main)
        btn.pack(fill=tk.X)

        ttk.Checkbutton(
            btn,
            text="Object detection",
            variable=self.var_detection,
            command=self._toggle_detection,
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(btn, text="Close", command=self._on_close).pack(side=tk.RIGHT, padx=5)
        ttk.Button(btn, text="Take Picture",
                   command=self._take_picture).pack(side=tk.RIGHT, padx=5)

    def _toggle_detection(self) -> None:
        enabled = bool(self.var_detection.get())
        self._detection_enabled = enabled
        if not enabled:
            with self._detection_lock:
                self._detections = []
            self.stats_var.set(f"{YOLO_DISPLAY_NAME}: disabled")
            self.result_var.set("Camera live — object detection off")
        else:
            self.stats_var.set(f"{YOLO_DISPLAY_NAME}: starting...")
        callback = self.on_detection_toggle
        if callback is not None:
            try:
                callback(enabled)
            except Exception as e:
                logger.debug(f"Detection toggle callback failed: {e}")

    def set_detection_enabled(self, enabled: bool) -> None:
        """Keep the checkbox in sync when settings change elsewhere."""
        try:
            self.var_detection.set(bool(enabled))
        except tk.TclError:
            pass
        self._detection_enabled = bool(enabled)

    # ------------------------------------------------------------- camera ----
    def _start_camera(self):
        """Start the shared camera (auto-retrying) and the preview tick.

        The actual open runs on a worker thread so creating the camera window
        can never freeze the Tk main loop. A failed first open is not fatal:
        CameraService keeps retrying in the background, and the preview starts
        painting as soon as frames arrive.
        """
        if not self._running:
            self._running = True
            self._preview_after_id = self.after(0, self._preview_tick)

        self.result_var.set("Camera starting...")

        def _open():
            try:
                opened = self.svc.start()
                self._start_outcome = (opened, self.svc.last_error)
            except Exception as e:  # never let a hardware error kill the preview
                logger.error(f"Failed to start camera: {e}")
                self._start_outcome = (False, str(e))

        if self._start_thread is None or not self._start_thread.is_alive():
            self._start_thread = threading.Thread(
                target=_open, name="camera-window-start", daemon=True)
            self._start_thread.start()

    # ------------------------------------------------------------ preview ----
    def _preview_tick(self):
        """Paint the newest frame once, then reschedule (~15 FPS).

        Runs on the Tk main thread; ``CameraService.get_frame`` never blocks on
        the hardware, so this cannot stall the UI.
        """
        if not self._running:
            return
        try:
            # Surface the result of the background open attempt (if any).
            outcome = self._start_outcome
            if outcome is not None:
                self._start_outcome = None
                opened, error = outcome
                if opened:
                    self.result_var.set("Camera live — starting detection...")
                    logger.info(f"Camera started on index {self.svc.camera.index}")
                else:
                    self.result_var.set(
                        f"Camera error: {error or 'device unavailable'} — retrying...")
                    logger.warning(
                        "Camera busy at startup; will open automatically when free")

            frame = self.svc.get_frame()
            if frame is not None:
                if not self._got_first_frame:
                    self._got_first_frame = True
                    self.result_var.set("Camera live — starting detection...")
                    logger.info("Camera preview receiving frames")
                self._draw_frame(frame)
        except Exception as e:
            # Never let a transient Tk/camera hiccup kill the preview.
            logger.debug(f"preview frame skipped: {e}")

        try:
            self._preview_after_id = self.after(66, self._preview_tick)
        except tk.TclError:
            self._running = False  # window was destroyed

    def _draw_frame(self, frame):
        """Draw an RGB frame plus any detection boxes onto the canvas."""
        try:
            canvas_w = max(1, self.canvas.winfo_width())
            canvas_h = max(1, self.canvas.winfo_height())
            if canvas_w <= 1 or canvas_h <= 1:
                return
            h, w = frame.shape[:2]
            scale = min(canvas_w / w, canvas_h / h, 1.0)
            new_w, new_h = int(w * scale), int(h * scale)
            if new_w < 1 or new_h < 1:
                return
            if scale < 0.999:
                resized = cv2.resize(frame, (new_w, new_h),
                                     interpolation=cv2.INTER_AREA)
            else:
                resized = frame  # canvas is at least frame-sized: skip a copy
            img = Image.fromarray(resized)
            self._photo = ImageTk.PhotoImage(image=img)

            # Center the image in the canvas.
            off_x = (canvas_w - new_w) // 2
            off_y = (canvas_h - new_h) // 2

            # Update a persistent image item instead of deleting/recreating
            # all canvas items every frame. That avoids the black flash that
            # appeared between clear and repaint on slower GPUs.
            if self._image_id is None:
                self._image_id = self.canvas.create_image(
                    off_x, off_y, image=self._photo, anchor=tk.NW)
            else:
                self.canvas.coords(self._image_id, off_x, off_y)
                self.canvas.itemconfigure(self._image_id, image=self._photo)
                self.canvas.tag_lower(self._image_id)
            self._draw_detections(off_x, off_y, new_w, new_h)
            self._draw_faces(off_x, off_y, new_w, new_h)
            self._draw_target_box(off_x, off_y, new_w, new_h)
        except Exception as e:
            logger.debug(f"draw frame skipped: {e}")

    def _draw_faces(self, off_x, off_y, img_w, img_h):
        """Overlay face-recognition boxes + names on the preview.

        Drawn separately from object detections so the two overlays never
        clear each other; faces use a distinct blue colour.
        """
        self.canvas.delete("face")
        with self._face_lock:
            faces = list(self._faces)
        for face in faces:
            box = face.get("box") or []
            if len(box) != 4:
                continue
            try:
                x1n, y1n, x2n, y2n = [float(v) for v in box]
            except (TypeError, ValueError):
                continue

            x1 = off_x + int(x1n * img_w)
            y1 = off_y + int(y1n * img_h)
            x2 = off_x + int(x2n * img_w)
            y2 = off_y + int(y2n * img_h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            color = "#2196F3"  # blue, distinct from green object boxes
            self.canvas.create_rectangle(x1, y1, x2, y2,
                                         outline=color, width=2,
                                         tags="face")

            label = str(face.get("label") or "Unknown")
            score = face.get("score")
            if isinstance(score, (int, float)):
                label = f"{label} {int(round(score * 100))}%"

            # Put the name above the box when there's room, else inside it.
            if y1 - off_y >= 18:
                text_y, anchor = y1 - 3, tk.SW
            else:
                text_y, anchor = y1 + 3, tk.NW
            text_id = self.canvas.create_text(
                x1 + 3, text_y, text=label, anchor=anchor,
                fill=color, font=('', 10, 'bold'), tags="face",
            )
            bbox = self.canvas.bbox(text_id)
            if bbox:
                bg_id = self.canvas.create_rectangle(
                    bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                    fill="#000000", outline="", tags="face",
                )
                self.canvas.tag_lower(bg_id, text_id)

    def _draw_detections(self, off_x, off_y, img_w, img_h):
        """Overlay bounding boxes + object names on the preview."""
        # Remove only the previous overlay; the camera image stays in place.
        self.canvas.delete("detection")
        with self._detection_lock:
            detections = list(self._detections)
        for det in detections:
            box = det.get("box") or []
            if len(box) != 4:
                continue
            try:
                x1n, y1n, x2n, y2n = [float(v) for v in box]
            except (TypeError, ValueError):
                continue

            x1 = off_x + int(x1n * img_w)
            y1 = off_y + int(y1n * img_h)
            x2 = off_x + int(x2n * img_w)
            y2 = off_y + int(y2n * img_h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            color = "#00E676"  # bright green, readable on most scenes
            self.canvas.create_rectangle(x1, y1, x2, y2,
                                         outline=color, width=2,
                                         tags="detection")

            label = str(det.get("label") or "object")
            score = det.get("score")
            if isinstance(score, (int, float)):
                label = f"{label} {int(round(score * 100))}%"

            # Put the name above the box when there's room, else inside it.
            if y1 - off_y >= 18:
                text_y, anchor = y1 - 3, tk.SW
            else:
                text_y, anchor = y1 + 3, tk.NW
            text_id = self.canvas.create_text(
                x1 + 3, text_y, text=label, anchor=anchor,
                fill=color, font=('', 10, 'bold'), tags="detection",
            )
            bbox = self.canvas.bbox(text_id)
            if bbox:
                bg_id = self.canvas.create_rectangle(
                    bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                    fill="#000000", outline="", tags="detection",
                )
                self.canvas.tag_lower(bg_id, text_id)

    def _on_resize(self, event=None):
        pass

    # --------------------------------------------------------------- capture
    def capture_photo(self, save_path: Optional[str] = None) -> Optional[str]:
        """Save the newest camera frame as a JPEG and return the path.

        When ``save_path`` is omitted the photo goes to a temporary file (no
        permanent copy). Returns ``None`` when no frame is available yet.
        """
        frame = self.svc.get_frame()
        if frame is None:
            self.result_var.set("Camera has no frame yet — please try again.")
            return None
        if save_path is None:
            fd, save_path = tempfile.mkstemp(
                prefix="desk_buddy_", suffix=".jpg", dir=tempfile.gettempdir())
            os.close(fd)
        try:
            Image.fromarray(frame).save(save_path, "JPEG", quality=90)
        except Exception as e:
            logger.error(f"Could not save camera photo: {e}")
            self.result_var.set(f"Could not save photo: {e}")
            return None
        self.result_var.set(f"Photo saved: {save_path}")
        return save_path

    def _take_picture(self):
        """Take Picture button: delegate to the GUI when it supplied a handler."""
        if self.on_take_picture is not None:
            try:
                self.on_take_picture()
                return
            except Exception as e:
                logger.error(f"Take-picture callback failed: {e}")
                self.result_var.set(f"Capture error: {e}")
                return
        path = self.capture_photo()
        if path:
            logger.info("Photo saved to %s", path)

    # ------------------------------------------------------------------- close
    def _on_close(self):
        if self._closing:
            return
        self._closing = True
        self._running = False
        if self._preview_after_id is not None:
            try:
                self.after_cancel(self._preview_after_id)
            except Exception:
                pass
            self._preview_after_id = None
        callback = self.on_close
        if callback is not None:
            try:
                callback()
            except Exception as e:
                logger.debug(f"Camera close callback failed: {e}")
        try:
            self.destroy()
        except tk.TclError:
            pass

    def stop(self):
        """Public stop (called when the main window closes).

        Cancels the preview timer and destroys the window. The shared camera
        itself is released by the GUI's camera controller.
        """
        self._on_close()

    def set_detection(self, result: dict):
        """Update the overlay boxes, labels and model statistics.

        Safe to call from any thread (marshals to the Tkinter main thread).
        """
        result = result or {}
        state = str(result.get("state") or "")
        detections = result.get("detections") or []
        if state in ("off", "disabled", "standby") or (
            not self._detection_enabled and state != "running"
        ):
            detections = []
        with self._detection_lock:
            self._detections = list(detections)

        def _apply():
            try:
                model = str(result.get("model") or YOLO_DISPLAY_NAME)
                if state == "loading":
                    self.stats_var.set(f"{model}: loading model...")
                    self.result_var.set("Camera live — loading detector...")
                    return
                if state == "error":
                    detail = str(result.get("error") or "model unavailable")
                    self.stats_var.set(f"{model}: error — {detail}")
                    self.result_var.set(f"Camera live — detection error: {detail}")
                    return
                if state == "off":
                    self.stats_var.set(f"{model}: disabled")
                    self.result_var.set("Camera live — object detection off")
                    return
                if state == "standby":
                    self.stats_var.set(f"{model}: standby")
                    self.result_var.set("Camera live — preview only")
                    return
                if not result.get("ok"):
                    self.stats_var.set(f"{model}: idle")
                    self.result_var.set("Camera live — preview only")
                    return

                fps = float(result.get("fps") or 0.0)
                inference = float(result.get("inference_ms") or 0.0)
                count = int(result.get("object_count")
                            or len(detections))
                loaded = "loaded" if result.get("model_loaded") else "unloaded"
                self.stats_var.set(
                    f"{model} ({loaded}) — {fps:.1f} FPS, "
                    f"{inference:.0f} ms inference, {count} object"
                    f"{'s' if count != 1 else ''}"
                )
                desc = result.get("consensus")
                if desc:
                    self.result_var.set(f"Camera live — seeing: {desc}")
                else:
                    self.result_var.set("Camera live — nothing identified")
            except Exception:
                pass  # window was closed between scheduling and running
        try:
            if self.winfo_exists():
                self.after(0, _apply)
        except Exception:
            pass

    def set_faces(self, faces: list[dict]):
        """Update the face-recognition boxes + labels for the preview overlay.

        Safe to call from any thread (marshals to the Tkinter main thread).
        """
        with self._face_lock:
            self._faces = list(faces or [])

    # ------------------------------------------------------------- target ----
    def set_target_box(self, box: Optional[list[float]],
                       label: Optional[str]) -> None:
        """Set the active search target box (drawn in yellow).

        Safe to call from any thread (marshals to the Tkinter main thread).
        Pass ``None`` to clear the target.
        """
        with self._target_lock:
            self._target_box = list(box) if box is not None else None
            self._target_label = label

    def clear_target_box(self) -> None:
        """Clear the active search target box."""
        with self._target_lock:
            self._target_box = None
            self._target_label = None

    def _draw_target_box(self, off_x, off_y, img_w, img_h):
        """Draw the yellow target box around the searched-for object."""
        # Clear any previous target overlay each frame.
        self.canvas.delete("target")
        with self._target_lock:
            box = self._target_box
            label = self._target_label
        if box is None or len(box) != 4:
            return
        try:
            x1n, y1n, x2n, y2n = [float(v) for v in box]
        except (TypeError, ValueError):
            return

        x1 = off_x + int(x1n * img_w)
        y1 = off_y + int(y1n * img_h)
        x2 = off_x + int(x2n * img_w)
        y2 = off_y + int(y2n * img_h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return

        color = "#FFD500"  # yellow target box
        self.canvas.create_rectangle(x1, y1, x2, y2,
                                     outline=color, width=3,
                                     tags="target")
        text = str(label or "target")
        text_id = self.canvas.create_text(
            x1 + 3, y1 + 3, text=text, anchor=tk.NW,
            fill=color, font=('', 11, 'bold'), tags="target",
        )
        bbox = self.canvas.bbox(text_id)
        if bbox:
            bg_id = self.canvas.create_rectangle(
                bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                fill="#000000", outline="", tags="target",
            )
            self.canvas.tag_lower(bg_id, text_id)
