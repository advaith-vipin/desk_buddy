"""Display detection for Wayland using wlr-randr.

Detects connected displays, their connectors, resolutions, positions, and status.
Designed for Raspberry Pi with dual-display setup (HDMI + DPI).
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class DisplayMode:
    """A single display mode (resolution + refresh rate)."""
    width: int
    height: int
    refresh: float
    preferred: bool
    current: bool


@dataclass
class DisplayInfo:
    """Information about a connected display."""
    name: str
    description: str
    make: Optional[str]
    model: Optional[str]
    serial: Optional[str]
    physical_width_mm: int
    physical_height_mm: int
    enabled: bool
    modes: list[DisplayMode]
    current_mode: Optional[DisplayMode]
    position_x: int
    position_y: int
    transform: str
    scale: float
    adaptive_sync: bool

    @property
    def width(self) -> int:
        return self.current_mode.width if self.current_mode else 0

    @property
    def height(self) -> int:
        return self.current_mode.height if self.current_mode else 0

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def position(self) -> tuple[int, int]:
        return (self.position_x, self.position_y)

    @property
    def is_small_display(self) -> bool:
        """Heuristic: small display is ~640x480 or physical size ~3-4 inches diagonal."""
        # Check resolution
        if self.width <= 640 and self.height <= 480:
            return True
        # Check physical size (diagonal in inches)
        if self.physical_width_mm > 0 and self.physical_height_mm > 0:
            diagonal_mm = (self.physical_width_mm ** 2 + self.physical_height_mm ** 2) ** 0.5
            diagonal_inches = diagonal_mm / 25.4
            if diagonal_inches <= 5.0:  # 3.5-5 inch displays
                return True
        return False

    @property
    def connector_type(self) -> str:
        """Extract connector type from name (e.g., 'HDMI-A-2' -> 'HDMI', 'DPI-1' -> 'DPI')."""
        if '-' in self.name:
            return self.name.split('-')[0]
        return self.name


class DisplayDetector:
    """Detects and monitors Wayland displays using wlr-randr."""

    def __init__(self, poll_interval: float = 5.0):
        self._poll_interval = poll_interval
        self._displays: list[DisplayInfo] = []
        self._callbacks: list[Callable[[list[DisplayInfo]], None]] = []
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_state_hash: Optional[str] = None

    def scan(self) -> list[DisplayInfo]:
        """Scan for connected displays using wlr-randr."""
        try:
            result = subprocess.run(
                ["wlr-randr", "--json"],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            if result.returncode != 0:
                return self._displays

            data = json.loads(result.stdout)
            displays = []
            for d in data:
                modes = [
                    DisplayMode(
                        width=m["width"],
                        height=m["height"],
                        refresh=m["refresh"],
                        preferred=m["preferred"],
                        current=m["current"],
                    )
                    for m in d.get("modes", [])
                ]
                current_mode = next((m for m in modes if m.current), modes[0] if modes else None)

                display = DisplayInfo(
                    name=d["name"],
                    description=d.get("description", ""),
                    make=d.get("make"),
                    model=d.get("model"),
                    serial=d.get("serial"),
                    physical_width_mm=d.get("physical_size", {}).get("width", 0),
                    physical_height_mm=d.get("physical_size", {}).get("height", 0),
                    enabled=d.get("enabled", False),
                    modes=modes,
                    current_mode=current_mode,
                    position_x=d.get("position", {}).get("x", 0),
                    position_y=d.get("position", {}).get("y", 0),
                    transform=d.get("transform", "normal"),
                    scale=d.get("scale", 1.0),
                    adaptive_sync=d.get("adaptive_sync", False),
                )
                displays.append(display)

            self._displays = displays
            return displays

        except (subprocess.TimeoutExpired, subprocess.SubprocessError, json.JSONDecodeError, KeyError) as e:
            # Return cached displays on error
            return self._displays

    def get_displays(self) -> list[DisplayInfo]:
        """Get cached display list (refreshes if empty)."""
        if not self._displays:
            return self.scan()
        return self._displays

    def get_small_display(self) -> Optional[DisplayInfo]:
        """Get the small display (e.g., 3.5-inch DPI display)."""
        for d in self.get_displays():
            if d.is_small_display and d.enabled:
                return d
        return None

    def get_primary_display(self) -> Optional[DisplayInfo]:
        """Get the primary/large display (e.g., HDMI monitor)."""
        for d in self.get_displays():
            if not d.is_small_display and d.enabled:
                return d
        # Fallback: return first enabled display
        for d in self.get_displays():
            if d.enabled:
                return d
        return None

    def get_display_by_name(self, name: str) -> Optional[DisplayInfo]:
        """Get display by connector name."""
        for d in self.get_displays():
            if d.name == name:
                return d
        return None

    def _compute_state_hash(self) -> str:
        """Compute a hash of the current display state for change detection."""
        parts = []
        for d in sorted(self._displays, key=lambda x: x.name):
            parts.append(f"{d.name}:{d.enabled}:{d.width}x{d.height}@{d.position_x},{d.position_y}")
        return "|".join(parts)

    def has_changed(self) -> bool:
        """Check if display configuration has changed since last scan."""
        current_hash = self._compute_state_hash()
        if self._last_state_hash is None:
            self._last_state_hash = current_hash
            return False
        if current_hash != self._last_state_hash:
            self._last_state_hash = current_hash
            return True
        return False

    def register_callback(self, callback: Callable[[list[DisplayInfo]], None]) -> None:
        """Register a callback to be called when displays change."""
        self._callbacks.append(callback)

    def _notify_callbacks(self) -> None:
        """Notify all registered callbacks."""
        displays = self.get_displays()
        for callback in self._callbacks:
            try:
                callback(displays)
            except Exception:
                pass

    def start_monitoring(self) -> None:
        """Start background monitoring for display changes."""
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return

        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="display-monitor",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop_monitoring(self) -> None:
        """Stop background monitoring."""
        self._stop_event.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None

    def _monitor_loop(self) -> None:
        """Background loop to detect display changes."""
        while not self._stop_event.is_set():
            try:
                old_count = len(self._displays)
                self.scan()
                new_count = len(self._displays)

                if self.has_changed() or old_count != new_count:
                    self._notify_callbacks()

            except Exception:
                pass

            self._stop_event.wait(self._poll_interval)


# Global instance
_display_detector: Optional[DisplayDetector] = None


def get_display_detector() -> DisplayDetector:
    """Get the global DisplayDetector instance."""
    global _display_detector
    if _display_detector is None:
        _display_detector = DisplayDetector()
    return _display_detector


def detect_displays() -> list[DisplayInfo]:
    """Convenience function to detect displays."""
    return get_display_detector().scan()


def get_small_display() -> Optional[DisplayInfo]:
    """Convenience function to get the small display."""
    return get_display_detector().get_small_display()


def get_primary_display() -> Optional[DisplayInfo]:
    """Convenience function to get the primary display."""
    return get_display_detector().get_primary_display()