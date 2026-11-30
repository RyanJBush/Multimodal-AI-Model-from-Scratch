"""Deterministic scene-family fixture. Geometry and labels live outside model inputs."""
import hashlib
import io
import itertools
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 32
SHAPES = ("circle", "square", "triangle")
COLORS = ("red", "green", "blue", "yellow")
RGB = ((240, 55, 55), (55, 240, 85), (55, 95, 240), (240, 215, 55))
BACKGROUND = (15, 18, 25)
SPLITS = ("train", "validation", "test")
VOCAB = ("what", "color", "is", "the", *SHAPES)


def question(shape):
    return f"What color is the {shape}?"


def tokens(text):
    words = re.sub(r"\?$", "", text.strip().lower()).split()
    if words[:-1] != list(VOCAB[:4]) or words[-1:] not in [[s] for s in SHAPES]:
        raise ValueError("Expected 'What color is the circle/square/triangle?'")
    return [VOCAB.index(word) for word in words]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def boxes(rng):
    while True:
        result = []
        for _ in range(2):
            side = rng.randint(8, 13)
            x = rng.randint(1, SIZE - side - 1)
            y = rng.randint(1, SIZE - side - 1)
            result.append([x, y, x + side - 1, y + side - 1])
        a, b = result
        if any(a[i + 2] + 2 < b[i] or b[i + 2] + 2 < a[i] for i in (0, 1)):
            return result


def render(shapes, bounds, colors):
    image = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for shape, (x, y, r, b), color in zip(shapes, bounds, colors, strict=True):
        fill = RGB[COLORS.index(color)]
        if shape == "triangle":
            draw.polygon([((x+r)//2, y), (x, b), (r, b)], fill=fill)
        elif shape == "square":
            draw.rectangle((x, y, r, b), fill=fill)
        else:
            draw.ellipse((x, y, r, b), fill=fill)
    return image


def examples(families):
    for f in families:
        for variant, view in enumerate(f["views"]):
            for i, shape in enumerate(f["shapes"]):
                yield dict(family=f["id"], variant=variant, image=view["image"],
                           shape=shape, question=question(shape),
                           label=f["colors"][i ^ variant])


def inspect(families):
    """Audit each color assignment and both views, including cross-split pixel collisions."""
    geometry, pixels, families_seen = {}, {}, set()
    balance = {split: {s: Counter() for s in SHAPES} for split in SPLITS}
    for f in families:
        split = f["split"]
        if f["id"] in families_seen:
            raise ValueError("Duplicate family ID")
        families_seen.add(f["id"])
        key = tuple(sorted((s, tuple(b)) for s, b in zip(f["shapes"], f["boxes"], strict=True)))
        if geometry.setdefault(key, split) != split:
            raise ValueError("Scene geometry crosses splits")
        if len(set(f["shapes"])) != 2 or len(set(f["colors"])) != 2 or len(f["views"]) != 2:
            raise ValueError("Invalid paired family")
        for view in f["views"]:
            if pixels.setdefault(view["sha256"], split) != split:
                raise ValueError("Duplicate RGB pixels across splits")
        for row in examples([f]):
            balance[split][row["shape"]][row["label"]] += 1
    for group in balance.values():
        for counts in group.values():
            if set(counts) != set(COLORS) or len(set(counts.values())) != 1:
                raise ValueError("Unbalanced question group")
    return balance


def generate(root, seed=1801, blocks=(36, 6, 10)):
    if len(blocks) != 3 or min(blocks) < 1:
        raise ValueError("Each split needs a positive number of blocks")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    families, seen = [], set()
    with zipfile.ZipFile(root / "pixels.zip", "w") as archive:
        for split, n in zip(SPLITS, blocks, strict=True):
            for _ in range(n):
                assignments = list(itertools.product(itertools.combinations(SHAPES, 2),
                                                     itertools.combinations(COLORS, 2)))
                rng.shuffle(assignments)
                for shapes, pair in assignments:
                    while True:
                        bounds = boxes(rng)
                        key = (shapes, tuple(map(tuple, bounds)))
                        if key not in seen:
                            seen.add(key)
                            break
                    colors = rng.sample(pair, 2)
                    family = dict(id=f"f{len(families):05d}", split=split, shapes=list(shapes),
                                  boxes=bounds, colors=colors, views=[])
                    for v, palette in enumerate((colors, colors[::-1])):
                        image = render(shapes, bounds, palette)
                        name = f"{family['id']}-{v}.png"
                        buf = io.BytesIO()
                        image.save(buf, format="PNG")
                        archive.writestr(zipfile.ZipInfo(name), buf.getvalue())
                        family["views"].append(dict(image=name, sha256=digest(image.tobytes())))
                        if not families and v == 0:
                            image.save(root / "sample.png")
                    families.append(family)
    balance = inspect(families)
    save_json(root / "manifest.json", families)
    protocol = dict(version=1, generator_seed=seed, blocks=list(blocks),
                    colors=COLORS, shapes=SHAPES, balance=balance,
                    manifest_sha256=digest(encoded(families)),
                    fingerprints={s: digest(encoded([f for f in families if f["split"] == s]))
                                  for s in SPLITS},
                    test_unit="Every question on each original and swapped render, equally weighted.",
                    paired="Both predictions correct; group by image, or by (family, question).",
                    selection="Highest validation correct count, earliest epoch on ties.",
                    accuracy_target=0.85, lead_target=0.15, image_ceiling=0.5, question_ceiling=0.25)
    save_json(root / "protocol.json", protocol)
    return protocol


def load_fixture(root):
    protocol, families = read_json(root / "protocol.json"), read_json(root / "manifest.json")
    if digest(encoded(families)) != protocol["manifest_sha256"]:
        raise ValueError("Manifest differs from frozen protocol")
    return protocol, families


def read_pixels(archive, view):
    with Image.open(io.BytesIO(archive.read(view["image"]))) as img:
        if img.mode != "RGB" or img.size != (SIZE, SIZE) or digest(img.tobytes()) != view["sha256"]:
            raise ValueError("Pixel checksum or format mismatch")
        return img.copy()

