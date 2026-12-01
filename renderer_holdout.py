"""New scene families rendered under matched color, texture and angle conditions."""
import csv
import itertools
import json
import math
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import TensorDataset

from evaluation import score
from fixture import (BACKGROUND, COLORS, RGB, SHAPES, SIZE, boxes, digest, encoded,
                     load_fixture, question, read_json, tokens)
from learning import MODES, classify, load_model, setup, tensor_image

# The same family layout and two color assignments occur in every condition.
CONDITIONS = {
    "upright": (1.0, False, 0),
    "dim": (0.60, False, 0),
    "textured": (1.0, True, 0),
    "rotated": (1.0, False, 28),
    "combined": (0.60, True, 28),
}


def geometry(shapes, bounds):
    return tuple(sorted((shape, tuple(box)) for shape, box in zip(shapes, bounds, strict=True)))


def render_view(shapes, bounds, colors, phase, condition):
    brightness, textured, degrees = CONDITIONS[condition]
    image = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(image)
    if textured:
        for y in range(SIZE):
            for x in range(SIZE):
                value = (x + 2 * y + phase) % 14
                draw.point((x, y), fill=(38 + value, 43 + value, 56 + value))
    for i, (shape, (x, y, right, bottom), color) in enumerate(zip(shapes, bounds, colors, strict=True)):
        cx, cy = (x + right) / 2, (y + bottom) / 2
        # Inscribe polygon vertices in the same disk at every angle, within the
        # sampled box. Rotating an object never moves it into its neighbor.
        radius = (right - x) / 2
        fill = tuple(round(ch * brightness) for ch in RGB[COLORS.index(color)])
        if shape == "circle":
            draw.ellipse((x, y, right, bottom), fill=fill)
        else:
            n = 3 if shape == "triangle" else 4
            origin = (-90 if n == 3 else -135) + (degrees if (phase + i) % 2 else -degrees)
            angles = [math.radians(origin + j * 360 / n) for j in range(n)]
            points = [(round(cx + radius * math.cos(a)), round(cy + radius * math.sin(a))) for a in angles]
            draw.polygon(points, fill=fill)
    return image


def scenes(data, seed, blocks):
    _, original = load_fixture(data)
    original_geometry = {geometry(f["shapes"], f["boxes"]) for f in original}
    original_pixels = {view["sha256"] for f in original for view in f["views"]}
    used = set(original_geometry)
    rng = random.Random(seed)
    assignments = list(itertools.product(itertools.combinations(SHAPES, 2), itertools.combinations(COLORS, 2)))
    families = []
    for _ in range(blocks):
        rng.shuffle(assignments)
        for shapes, pair in assignments:
            bounds = boxes(rng)
            while geometry(shapes, bounds) in used:
                bounds = boxes(rng)
            used.add(geometry(shapes, bounds))
            families.append((shapes, bounds, rng.sample(pair, 2), rng.randrange(14)))
    rows, images, manifest = [], {}, []
    for index, (shapes, bounds, colors, phase) in enumerate(families):
        family = f"renderer-v2-{index:03d}"
        views = []
        for condition in CONDITIONS:
            for variant, palette in enumerate((colors, colors[::-1])):
                name = f"{family}-{condition}-{variant}"
                img = render_view(shapes, bounds, palette, phase, condition)
                checksum = digest(img.tobytes())
                if checksum in original_pixels:
                    raise ValueError("New image duplicates an original training, tuning or test image")
                views.append((name, checksum))
                images[name] = img
                for shape, label in zip(shapes, palette, strict=True):
                    rows.append(dict(family=family, condition=condition, variant=variant,
                                     image=name, shape=shape, question=question(shape), label=label))
        manifest.append((family, shapes, bounds, colors, phase, views))
    return rows, images, digest(encoded(manifest))


def evaluate_renderer(data, run, protocol_path, out):
    protocol = read_json(protocol_path)
    original, _ = load_fixture(data)
    if protocol["conditions"] != {k: list(v) for k, v in CONDITIONS.items()}:
        raise ValueError("Renderer conditions differ from freeze")
    if digest(encoded(original)) != protocol["original_protocol_sha256"]:
        raise ValueError("Original data protocol changed")
    rows, images, checksum = scenes(data, protocol["seed"], protocol["blocks"])
    if checksum != protocol["scene_manifest_sha256"]:
        raise ValueError("Renderer holdout differs from freeze")
    setup(2)
    ds = TensorDataset(torch.stack([tensor_image(images[r["image"]]) for r in rows]),
                       torch.tensor([tokens(r["question"]) for r in rows]),
                       torch.tensor([COLORS.index(r["label"]) for r in rows]))
    for mode in MODES:
        checkpoint = run / f"{mode}.pt"
        if digest(checkpoint.read_bytes()) != protocol["checkpoints"][mode]:
            raise ValueError(f"{mode} checkpoint differs from freeze")
        model, state = load_model(checkpoint)
        if state["mode"] != mode or state["protocol_sha256"] != protocol["original_protocol_sha256"]:
            raise ValueError("Checkpoint identity differs from training protocol")
        for r, prediction in zip(rows, classify(model, ds, 64).tolist(), strict=True):
            r[mode] = COLORS[prediction]
    metrics = {}
    for condition in CONDITIONS:
        subset = [r for r in rows if r["condition"] == condition]
        by_mode = score(subset, original)[0]["models"]
        metrics[condition] = {
            mode: {key: values[key] for key in ("correct", "total", "same_image", "swap")}
            for mode, values in by_mode.items()
        }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8", newline="\n")
    return metrics
