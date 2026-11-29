"""Camera preview running in a separate process.

This module runs the camera preview window in its own process with its own
Tkinter event loop, completely independent from the main chat UI thread.
Frames are captured by CameraService (in the main process) and shared via
multiprocessing shared memory for zero-copy frame transfer.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from typing import Optional

# Force X11 backend on Wayland for Tkinter compatibility
os.environ.setdefault('GDK_BACKEND', 'x11')
os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageEnhance
import tkinter as tk
from tkinter import ttk

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger
from desk_buddy.vision.yolo_detector import YOLO_DISPLAY_NAME

# Use 'spawn' for better GUI compatibility on Wayland
if mp.get_start_method(allow_none=True) != 'spawn':
    mp.set_start_method('spawn', force=True)


def enhance_frame(frame: np.ndarray, brightness: float = 2.0, contrast: float = 1.5) -> np.ndarray:
    """Enhance frame brightness and contrast for better visibility in low light."""
    # Convert to PIL for enhancement
    img = Image.fromarray(frame)
    # Enhance brightness
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(brightness)
    # Enhance contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(contrast)
    return np.array(img)


# Shared memory configuration (must match CameraService)
FRAME_WIDTH = int(config.get('vision', 'frame_width', 640))
FRAME_HEIGHT = int(config.get('vision', 'frame_height', 480))
FRAME_CHANNELS = 3  # RGB
FRAME_SIZE = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS
SHM_NAME = "desk_buddy_camera_frame"
# Additional shared memory for faces and target box (JSON serialized)
SHM_FACES_NAME = "desk_buddy_camera_faces"
SHM_TARGET_NAME = "desk_buddy_camera_target"
FACES_SIZE = 1024 * 16  # 16KB for faces JSON
TARGET_SIZE = 1024      # 1KB for target box JSON

# Commands for preview process control
CMD_SHOW = "show"
CMD_HIDE = "hide"
CMD_COMPACT = "compact"
CMD_NORMAL = "normal"
CMD_STOP = "stop"


class CameraPreviewProcess:
    """Manages the camera preview window in a separate process."""

    def __init__(self, compact: bool = False):
        self.compact = compact
        self._process: Optional[mp.Process] = None
        self._shm: Optional[SharedMemory] = None
        self._shm_faces: Optional[SharedMemory] = None
        self._shm_target: Optional[SharedMemory] = None
        self._stop_event = mp.Event()
        self._command_queue = mp.Queue()
        self._detection_enabled = mp.Value('b', True)
        self._latest_detections = mp.Manager().list()
        self._detection_lock = mp.Lock()
        self._latest_faces = mp.Manager().list()
        self._faces_lock = mp.Lock()
        self._target_box = mp.Manager().dict()
        self._target_lock = mp.Lock()

    def start(self):
        """Start the camera preview process."""
        if self._process is not None and self._process.is_alive():
            return

        # Attach to existing shared memory created by CameraService
        self._attach_shared_memory()

        self._stop_event.clear()

        self._process = mp.Process(
            target=self._run_preview_window,
            args=(
                self._stop_event,
                self._command_queue,
                self._detection_enabled,
                self._latest_detections,
                self._detection_lock,
                self._latest_faces,
                self._faces_lock,
                self._target_box,
                self._target_lock,
                self.compact,
                SHM_NAME,
                SHM_FACES_NAME,
                SHM_TARGET_NAME,
                FRAME_WIDTH,
                FRAME_HEIGHT,
                FRAME_CHANNELS,
            ),
            name="camera-preview",
            daemon=True,
        )
        self._process.start()

        logger.info("Camera preview process started")

    def _attach_shared_memory(self):
        """Attach to shared memory segments created by CameraService, or create if needed."""
        # Frame buffer - create if doesn't exist (fallback)
        try:
            self._shm = SharedMemory(name=SHM_NAME)
        except FileNotFoundError:
            logger.warning("Frame shared memory not found, creating it")
            try:
                self._shm = SharedMemory(name=SHM_NAME, create=True, size=FRAME_SIZE)
            except FileExistsError:
                existing = SharedMemory(name=SHM_NAME)
                existing.close()
                existing.unlink()
                self._shm = SharedMemory(name=SHM_NAME, create=True, size=FRAME_SIZE)

        # Faces buffer
        try:
            self._shm_faces = SharedMemory(name=SHM_FACES_NAME)
        except FileNotFoundError:
            try:
                self._shm_faces = SharedMemory(name=SHM_FACES_NAME, create=True, size=FACES_SIZE)
            except FileExistsError:
                existing = SharedMemory(name=SHM_FACES_NAME)
                existing.close()
                existing.unlink()
                self._shm_faces = SharedMemory(name=SHM_FACES_NAME, create=True, size=FACES_SIZE)

        # Target buffer
        try:
            self._shm_target = SharedMemory(name=SHM_TARGET_NAME)
        except FileNotFoundError:
            try:
                self._shm_target = SharedMemory(name=SHM_TARGET_NAME, create=True, size=TARGET_SIZE)
            except FileExistsError:
                existing = SharedMemory(name=SHM_TARGET_NAME)
                existing.close()
                existing.unlink()
                self._shm_target = SharedMemory(name=SHM_TARGET_NAME, create=True, size=TARGET_SIZE)

    def _run_preview_window(
        self,
        stop_event: mp.Event,
        command_queue: mp.Queue,
        detection_enabled: mp.Value,
        latest_detections: list,
        detection_lock: mp.Lock,
        latest_faces: list,
        faces_lock: mp.Lock,
        target_box: dict,
        target_lock: mp.Lock,
        compact: bool,
        shm_name: str,
        shm_faces_name: str,
        shm_target_name: str,
        width: int,
        height: int,
        channels: int,
    ):
        """Run the Tkinter preview window in a separate process."""
        # Re-attach to shared memory in this process
        shm = SharedMemory(name=shm_name)
        frame_buffer = np.ndarray((height, width, channels), dtype=np.uint8, buffer=shm.buf)
        
        shm_faces = SharedMemory(name=shm_faces_name)
        faces_buffer = shm_faces.buf
        
        shm_target = SharedMemory(name=shm_target_name)
        target_buffer = shm_target.buf

        # Create Tkinter window
        root = tk.Tk()
        root.title("Desk Buddy - Camera Preview")

        if compact:
            root.geometry("320x240")
            root.minsize(240, 180)
            root.attributes("-topmost", True)
        else:
            root.geometry("800x640")
            root.minsize(520, 420)

        root.protocol("WM_DELETE_WINDOW", lambda: command_queue.put(CMD_HIDE))

        # UI setup
        main = ttk.Frame(root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        preview_frame = ttk.Frame(main, relief=tk.SUNKEN, borderwidth=1)
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        canvas = tk.Canvas(preview_frame, bg="#111111", highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True)

        result_var = tk.StringVar(value="Camera starting...")
        result_label = ttk.Label(
            main, textvariable=result_var, font=('', 11, 'bold'),
            wraplength=740, justify=tk.CENTER,
        )
        result_label.pack(fill=tk.X, pady=(0, 6))

        stats_var = tk.StringVar(value=f"{YOLO_DISPLAY_NAME}: starting...")
        stats_label = ttk.Label(
            main, textvariable=stats_var, foreground="#555555", justify=tk.CENTER,
        )
        stats_label.pack(fill=tk.X, pady=(0, 6))

        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X)

        detection_var = tk.BooleanVar(value=True)
        detection_check = ttk.Checkbutton(
            btn_frame,
            text="Object detection",
            variable=detection_var,
            command=lambda: detection_enabled.__setattr__('value', detection_var.get()),
        )
        detection_check.pack(side=tk.LEFT, padx=5)

        ttk.Button(btn_frame, text="Close", command=lambda: command_queue.put(CMD_HIDE)).pack(side=tk.RIGHT, padx=5)

        # Persistent image reference
        photo_ref = [None]
        image_id = [None]

        def preview_tick():
            """Update preview frame from shared memory."""
            if stop_event.is_set():
                root.quit()
                return

            try:
                # Copy frame from shared memory (fast, no copy if we use the buffer directly)
                frame = frame_buffer.copy()
                
                canvas_w = max(1, canvas.winfo_width())
                canvas_h = max(1, canvas.winfo_height())
                if canvas_w > 1 and canvas_h > 1:
                    h, w = frame.shape[:2]
                    scale = min(canvas_w / w, canvas_h / h, 1.0)
                    new_w, new_h = int(w * scale), int(h * scale)
                    if new_w >= 1 and new_h >= 1:
                        if scale < 0.999:
                            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        else:
                            resized = frame
                        # Enhance brightness/contrast for better visibility in low light
                        enhanced = enhance_frame(resized, brightness=1.3, contrast=1.1)
                        img = Image.fromarray(enhanced)
                        photo_ref[0] = ImageTk.PhotoImage(image=img)

                        off_x = (canvas_w - new_w) // 2
                        off_y = (canvas_h - new_h) // 2

                        if image_id[0] is None:
                            image_id[0] = canvas.create_image(
                                off_x, off_y, image=photo_ref[0], anchor=tk.NW)
                        else:
                            canvas.coords(image_id[0], off_x, off_y)
                            canvas.itemconfigure(image_id[0], image=photo_ref[0])
                            canvas.tag_lower(image_id[0])

                        # Draw detections
                        draw_detections(canvas, off_x, off_y, new_w, new_h, latest_detections, detection_lock)
                        # Draw faces
                        draw_faces(canvas, off_x, off_y, new_w, new_h, latest_faces, faces_lock)
                        # Draw target box
                        draw_target_box(canvas, off_x, off_y, new_w, new_h, target_box, target_lock)
                        
                        result_var.set("Camera live")
            except Exception as e:
                logger.debug(f"Preview frame error: {e}")

            # Draw detection stats
            try:
                with detection_lock:
                    detections = list(latest_detections)
                if detections:
                    count = len(detections)
                    stats_var.set(f"{YOLO_DISPLAY_NAME}: {count} object{'s' if count != 1 else ''}")
                else:
                    stats_var.set(f"{YOLO_DISPLAY_NAME}: scanning...")
            except Exception:
                pass

            # Schedule next tick (~30 FPS)
            root.after(33, preview_tick)

        def draw_detections(canvas, off_x, off_y, img_w, img_h, detections_list, lock):
            """Draw detection boxes on canvas."""
            canvas.delete("detection")
            try:
                with lock:
                    detections = list(detections_list)
            except Exception:
                return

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

                color = "#00E676"
                canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2, tags="detection")

                label = str(det.get("label") or "object")
                score = det.get("score")
                if isinstance(score, (int, float)):
                    label = f"{label} {int(round(score * 100))}%"

                if y1 - off_y >= 18:
                    text_y, anchor = y1 - 3, tk.SW
                else:
                    text_y, anchor = y1 + 3, tk.NW
                text_id = canvas.create_text(
                    x1 + 3, text_y, text=label, anchor=anchor,
                    fill=color, font=('', 10, 'bold'), tags="detection",
                )
                bbox = canvas.bbox(text_id)
                if bbox:
                    bg_id = canvas.create_rectangle(
                        bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                        fill="#000000", outline="", tags="detection",
                    )
                    canvas.tag_lower(bg_id, text_id)

        def draw_faces(canvas, off_x, off_y, img_w, img_h, faces_list, lock):
            """Draw face recognition boxes on canvas."""
            canvas.delete("face")
            try:
                with lock:
                    faces = list(faces_list)
            except Exception:
                return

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
                canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2, tags="face")

                label = str(face.get("label") or "Unknown")
                score = face.get("score")
                if isinstance(score, (int, float)):
                    label = f"{label} {int(round(score * 100))}%"

                if y1 - off_y >= 18:
                    text_y, anchor = y1 - 3, tk.SW
                else:
                    text_y, anchor = y1 + 3, tk.NW
                text_id = canvas.create_text(
                    x1 + 3, text_y, text=label, anchor=anchor,
                    fill=color, font=('', 10, 'bold'), tags="face",
                )
                bbox = canvas.bbox(text_id)
                if bbox:
                    bg_id = canvas.create_rectangle(
                        bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                        fill="#000000", outline="", tags="face",
                    )
                    canvas.tag_lower(bg_id, text_id)

        def draw_target_box(canvas, off_x, off_y, img_w, img_h, target_dict, lock):
            """Draw the yellow target box around the searched-for object."""
            canvas.delete("target")
            try:
                with lock:
                    box = target_dict.get("box")
                    label = target_dict.get("label")
            except Exception:
                return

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
            canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3, tags="target")
            text = str(label or "target")
            text_id = canvas.create_text(
                x1 + 3, y1 + 3, text=text, anchor=tk.NW,
                fill=color, font=('', 11, 'bold'), tags="target",
            )
            bbox = canvas.bbox(text_id)
            if bbox:
                bg_id = canvas.create_rectangle(
                    bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                    fill="#000000", outline="", tags="target",
                )
                canvas.tag_lower(bg_id, text_id)

        def on_detection_toggle():
            detection_enabled.value = detection_var.get()
            if not detection_enabled.value:
                with detection_lock:
                    latest_detections[:] = []
                stats_var.set(f"{YOLO_DISPLAY_NAME}: disabled")
                result_var.set("Camera live — object detection off")
            else:
                stats_var.set(f"{YOLO_DISPLAY_NAME}: starting...")

        detection_check.config(command=on_detection_toggle)

        # Start preview loop
        root.after(0, preview_tick)
        root.mainloop()

        # Cleanup
        shm.close()
        shm_faces.close()
        shm_target.close()

    def update_detections(self, detections: list):
        """Update detections from main process (called by object detector)."""
        try:
            with self._detection_lock:
                self._latest_detections[:] = detections
        except Exception:
            pass

    def set_faces(self, faces: list):
        """Update face detections from main process."""
        try:
            with self._faces_lock:
                self._latest_faces[:] = faces
        except Exception:
            pass

    def set_target_box(self, box: Optional[list], label: Optional[str]):
        """Set the target search box."""
        try:
            with self._target_lock:
                if box is not None:
                    self._target_box["box"] = list(box)
                    self._target_box["label"] = label
                else:
                    self._target_box.clear()
        except Exception:
            pass

    def clear_target_box(self):
        """Clear the target search box."""
        try:
            with self._target_lock:
                self._target_box.clear()
        except Exception:
            pass

    def send_command(self, cmd: str):
        """Send a command to the preview process."""
        try:
            self._command_queue.put(cmd)
        except Exception:
            pass

    def show(self):
        """Show the preview window."""
        self.send_command(CMD_SHOW)

    def hide(self):
        """Hide the preview window."""
        self.send_command(CMD_HIDE)

    def set_detection_enabled(self, enabled: bool):
        """Enable/disable detection overlay."""
        self._detection_enabled.value = enabled

    def stop(self):
        """Stop the preview process and cleanup."""
        self._stop_event.set()
        
        if self._process is not None and self._process.is_alive():
            self._process.join(timeout=3.0)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1.0)
        
        # Clean up shared memory (preview process created faces/target)
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None
            
        if self._shm_faces is not None:
            try:
                self._shm_faces.close()
                self._shm_faces.unlink()
            except Exception:
                pass
            self._shm_faces = None
            
        if self._shm_target is not None:
            try:
                self._shm_target.close()
                self._shm_target.unlink()
            except Exception:
                pass
            self._shm_target = None
        
        self._process = None
        logger.info("Camera preview process stopped")

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.is_alive()


# Global instance for easy access
_preview_process: Optional[CameraPreviewProcess] = None


def get_preview_process(compact: bool = False) -> CameraPreviewProcess:
    """Get or create the global camera preview process."""
    global _preview_process
    if _preview_process is None:
        _preview_process = CameraPreviewProcess(compact=compact)
    return _preview_process


def start_preview(compact: bool = False) -> CameraPreviewProcess:
    """Start the camera preview in a separate process."""
    global _preview_process
    if _preview_process is not None:
        _preview_process.stop()
    _preview_process = CameraPreviewProcess(compact=compact)
    _preview_process.start()
    return _preview_process


def stop_preview():
    """Stop the camera preview process."""
    global _preview_process
    if _preview_process is not None:
        _preview_process.stop()
        _preview_process = None