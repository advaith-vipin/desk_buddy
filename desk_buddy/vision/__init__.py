"""Vision package for Desk Buddy.

Live camera viewing is handled by :class:`desk_buddy.camera_service.CameraService`.
Object detection runs on the shared frame cache:

* :class:`desk_buddy.vision.yolo_detector.YoloDetector` — YOLO26n, the 80
  COCO categories; the only detector, always used first.
* :class:`desk_buddy.vision.object_memory.ObjectMemoryStore` — remembers
  objects the user teaches Desk Buddy (max 20, LRU).

Continuous background detection is in :mod:`desk_buddy.vision.detector`; face
recognition is in :mod:`desk_buddy.vision.face_recognition`.
"""
