"""Vision package for Desk Buddy.

Live camera viewing is handled by :class:`desk_buddy.camera_service.CameraService`.
Object detection runs on the shared frame cache:

* :class:`desk_buddy.vision.object_detector.ObjectDetector` — DEIMv2 DINOv3-X,
  the 80 COCO categories; the primary detector, always tried first.
* :class:`desk_buddy.vision.grounding_dino.GroundingDinoDetector` — open
  vocabulary, loaded on demand only for objects the primary detector cannot
  name.
* :class:`desk_buddy.vision.unified_search.UnifiedObjectSearch` — primary
  first, Grounding DINO second, results merged and de-duplicated.

Continuous background detection is in :mod:`desk_buddy.vision.detector`; face
recognition is in :mod:`desk_buddy.vision.face_recognition`.
"""
