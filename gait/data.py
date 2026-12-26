import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

FRAME_NAME = re.compile(r"^(\d{3})-(nm|bg|cl)-(\d{2})-(\d{3})-(\d+)\.(?:png|jpg|jpeg|bmp)$", re.I)


def scan_sequences(root):
    root = Path(root)
    groups = defaultdict(list)
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        match = FRAME_NAME.match(path.name)
        if match:
            subject, condition, sequence, view, frame = match.groups()
            groups[(subject, condition.lower(), sequence, view)].append((int(frame), str(path)))
    records = []
    for (subject, condition, sequence, view), frames in sorted(groups.items()):
        frames.sort(key=lambda item: (item[0], item[1]))
        records.append({"subject": subject, "condition": condition, "sequence": sequence,
                        "view": view, "frames": [path for _, path in frames]})
    return records


def split_subjects(records, seed=42):
    subjects = sorted({record["subject"] for record in records})
    if len(subjects) < 10:
        raise ValueError("At least 10 different subjects are needed for train, validation and test splits.")
    random.Random(seed).shuffle(subjects)
    n_val = max(2, round(len(subjects) * 0.2))
    n_test = max(2, round(len(subjects) * 0.2))
    return {"train": sorted(subjects[:-n_val-n_test]), "validation": sorted(subjects[-n_val-n_test:-n_test]), "test": sorted(subjects[-n_test:])}


def normalize_mask(mask, height=96, width=64):
    array = np.asarray(mask.convert("L") if isinstance(mask, Image.Image) else mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    foreground = array > 127
    if not foreground.any():
        raise ValueError("A silhouette contains no foreground pixels.")
    ys, xs = np.where(foreground)
    crop = Image.fromarray((foreground[ys.min():ys.max()+1, xs.min():xs.max()+1] * 255).astype(np.uint8))
    scale = min((height - 8) / crop.height, (width - 8) / crop.width)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    crop = crop.resize(size, Image.Resampling.NEAREST)
    canvas = Image.new("L", (width, height), 0)
    canvas.paste(crop, ((width - size[0]) // 2, (height - size[1]) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def sample_indices(length, count):
    if length < 1:
        raise ValueError("The sequence is empty.")
    return np.linspace(0, length - 1, count).round().astype(int).tolist()


def load_sequence(record, frame_count=16):
    import torch
    frames = []
    for index in sample_indices(len(record["frames"]), frame_count):
        with Image.open(record["frames"][index]) as image:
            frames.append(normalize_mask(image))
    return torch.from_numpy(np.stack(frames)).unsqueeze(1)


def index_by_subject(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["subject"]].append(record)
    return dict(groups)


def gallery_probe(records, max_queries=4):
    galleries, probes = [], []
    for subject, sequences in sorted(index_by_subject(records).items()):
        sequences = sorted(sequences, key=lambda r: (r["condition"] != "nm", r["sequence"], r["view"] != "090", r["view"]))
        gallery = sequences[0]
        candidates = [r for r in sequences if (r["condition"], r["sequence"]) != (gallery["condition"], gallery["sequence"])]
        if candidates:
            galleries.append(gallery)
            probes.extend(candidates[:max_queries])
    return galleries, probes
