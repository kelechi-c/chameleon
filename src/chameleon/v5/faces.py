"""Yunet face boxes, the crop around one, and the photo-vs-drawn clip prompts of the face-realism rule."""
from __future__ import annotations

import numpy as np
from PIL import Image

FACE_PHOTO: tuple[str, ...] = ("a photo of a person's face",)
FACE_DRAWN: tuple[str, ...] = ("a drawing of a face", "a painting of a face")


class Faces:
    """Yunet face boxes (x0, y0, x1, y1) in image pixels, largest first."""

    def __init__(self, score_min: float = 0.7) -> None:
        import cv2
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
        self.detector = cv2.FaceDetectorYN.create(weights, "", (320, 320), score_min)

    def __call__(self, im: Image.Image) -> list[tuple[int, int, int, int]]:
        """Detect on a copy at most 640 px on the long side."""
        small = im.convert("RGB").copy()
        small.thumbnail((640, 640), Image.Resampling.LANCZOS)
        s = im.width / small.width
        self.detector.setInputSize((small.width, small.height))
        _, found = self.detector.detect(np.asarray(small)[:, :, ::-1].copy())
        boxes = [] if found is None else [(round(float(f[0]) * s), round(float(f[1]) * s), round(float(f[0] + f[2]) * s),
                                           round(float(f[1] + f[3]) * s)) for f in found]
        return sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def face_crop(im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Square crop around a face box with a 15% margin per side."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = 0.65 * max(box[2] - box[0], box[3] - box[1])
    return im.crop((max(0, round(cx - half)), max(0, round(cy - half)),
                    min(im.width, round(cx + half)), min(im.height, round(cy + half))))
