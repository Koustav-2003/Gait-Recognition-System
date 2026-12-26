import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import normalize_mask, sample_indices


FRAMES = 24
MAX_BYTES = 50 * 1024 * 1024


def video_embedding(upload, model, device, detector):
    suffix = Path(upload.name).suffix.lower()
    if suffix not in {'.mp4', '.avi', '.mov'}:
        raise ValueError('Upload an MP4, AVI or MOV video.')
    if upload.size > MAX_BYTES:
        raise ValueError('Video must be 50 MB or smaller.')
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            path = temp.name
            temp.write(upload.getvalue())
        capture = cv2.VideoCapture(path)
        try:
            if not capture.isOpened():
                raise ValueError('Could not open the video.')
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                raise ValueError('Could not read the video frame count.')
            usable = min(total, 300)
            indexes = sample_indices(usable, min(FRAMES * 3, usable))
            masks = []
            for index in indexes:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    continue
                result = detector.predict(frame, classes=[0], conf=0.35, verbose=False)[0]
                if result.masks is None or result.boxes is None or len(result.boxes) != 1:
                    continue
                mask = (result.masks.data[0].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
                try:
                    masks.append(normalize_mask(mask))
                except ValueError:
                    pass
        finally:
            capture.release()
        if len(masks) < 4:
            raise ValueError('Fewer than 4 usable frames showed exactly one person. Try a clear walking video.')
        selected = [masks[i] for i in sample_indices(len(masks), FRAMES)]
        batch = torch.from_numpy(np.stack(selected)).unsqueeze(1).unsqueeze(0).to(device)
        with torch.inference_mode():
            embedding = model(batch)[0].cpu().numpy()
        return embedding, len(masks)
    finally:
        if path and os.path.exists(path):
            os.unlink(path)
