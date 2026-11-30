"""Read packed RGB frames from an Isaac viewport without stepping physics."""

from __future__ import annotations

import ctypes
import time

import numpy as np


class NativeViewportCapture:
    def __init__(self, app, camera_path, resolution, output, *, settle_updates=3):
        from omni.kit.viewport.utility import get_active_viewport

        self.app = app
        self.viewport = get_active_viewport()
        if self.viewport is None:
            raise RuntimeError("Expected an active Isaac viewport")
        self.resolution = resolution
        self.viewport.set_texture_resolution(resolution)
        self.viewport.camera_path = str(camera_path)
        self.viewport.updates_enabled = True
        self.settle_updates = settle_updates
        self.first = True

    def warmup(self, count):
        for _ in range(count):
            self.app.update()

    def capture_rgb(self, timeout_seconds=45):
        from omni.kit.async_engine import run_coroutine
        from omni.kit.viewport.utility import capture_viewport_to_buffer

        self.warmup(100 if self.first else self.settle_updates)
        result = {}

        def receive(buffer, size, width, height, pixel_format):
            try:
                if (width, height) != self.resolution or size not in (3 * width * height, 4 * width * height):
                    raise ValueError(f"Unexpected native viewport frame {width}×{height} {pixel_format}")
                try:
                    values = np.frombuffer(buffer, dtype=np.uint8, count=size)
                except TypeError:
                    pointer_fn = ctypes.pythonapi.PyCapsule_GetPointer
                    pointer_fn.restype = ctypes.c_void_p
                    pointer_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
                    pointer = pointer_fn(buffer, None)
                    if not pointer:
                        raise ValueError("Empty viewport buffer")
                    values = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(pointer))
                result["image"] = values.reshape(height, width, -1)[:, :, :3].copy()
            except Exception as exc:
                result["error"] = exc

        capture = capture_viewport_to_buffer(self.viewport, receive, is_hdr=False)
        future = run_coroutine(capture.wait_for_result(completion_frames=0))
        deadline = time.monotonic() + timeout_seconds
        while not future.done() or not result:
            if time.monotonic() >= deadline:
                future.cancel()
                raise TimeoutError("Isaac viewport capture timed out")
            self.app.update()
        if "error" in result:
            raise result["error"]
        if not future.result():
            raise RuntimeError("Isaac viewport capture failed")
        self.first = False
        return result["image"]
