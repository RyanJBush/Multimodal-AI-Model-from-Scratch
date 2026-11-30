"""Recompute fixture invariants and score tables from PNGs and the prediction CSV."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


COLORS = ("red", "green", "blue", "yellow")
PALETTE = dict(zip(COLORS, [(240, 55, 55), (55, 240, 85), (55, 95, 240), (240, 215, 55)]))
BACKGROUND = (15, 18, 25)
SHAPES = ("circle", "square", "triangle")
SPLITS = ("train", "validation", "test")
MODELS = ("fused", "image_only", "question_only")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode_shapes(image):
    """Read the color, bounds and coarse silhouette of each solid foreground region."""
    require(image.size == (32, 32) and image.mode == "RGB", "Unexpected RGB image format")
    masks = defaultdict(set)
    for y in range(image.height):
        for x in range(image.width):
            pixel = image.getpixel((x, y))
            if pixel != BACKGROUND:
                masks[pixel].add((x, y))
    require(len(masks) == 2 and set(masks) <= set(PALETTE.values()), "Expected two palette colors")
    shapes = {}
    for color, rgb in PALETTE.items():
        if rgb not in masks:
            continue
        points = masks[rgb]
        xs, ys = zip(*points)
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        width = right - left + 1
        require(width == bottom - top + 1, "Non-square object bounds")
        rows = Counter(ys)
        if len(points) == width * width:
            name = "square"
        elif rows[top] == 1 and rows[bottom] == width:
            name = "triangle"
        else:
            require(rows[top] == rows[bottom] < width and rows[(top+bottom)//2] == width,
                    "Unexpected circular silhouette")
            name = "circle"
        require(name not in shapes, "Repeated shape")
        shapes[name] = (color, (left, top, right, bottom), points)
    return shapes


def audit_fixture(data, protocol):
    manifest = read_json(data / "manifest.json")
    require(fingerprint(manifest) == protocol["manifest_sha256"], "Manifest fingerprint mismatch")
    require(tuple(protocol["colors"]) == COLORS and tuple(protocol["shapes"]) == SHAPES, "Class order mismatch")
    ids, paths, geometry, hashes = set(), set(), {}, {}
    balance = {s: {q: Counter() for q in SHAPES} for s in SPLITS}
    counts = Counter()
    expected_test = {}
    with ZipFile(data / "pixels.zip") as archive:
        for family in manifest:
            fid, split = family["id"], family["split"]
            require(fid not in ids and split in SPLITS, f"Repeated family or unknown split: {fid}")
            ids.add(fid)
            counts[split] += 1
            require(len(family["views"]) == len(family["boxes"]) == len(family["shapes"]) ==
                    len(family["colors"]) == 2, f"Invalid family cardinality: {fid}")
            first, second = family["boxes"]
            require(any(first[d+2] < second[d] or second[d+2] < first[d] for d in (0, 1)),
                    f"Overlapping shape bounds: {fid}")
            key = tuple(sorted((s, tuple(b)) for s, b in zip(family["shapes"], family["boxes"])))
            require(geometry.setdefault(key, fid) == fid, f"Repeated geometry: {fid}")
            previous = {}
            for variant, view in enumerate(family["views"]):
                path = view["image"]
                require(path not in paths, f"Image name reused: {path}")
                paths.add(path)
                with Image.open(io.BytesIO(archive.read(path))) as image:
                    pixel_hash = sha(image.tobytes())
                    require(pixel_hash == view["sha256"], f"Pixel fingerprint mismatch: {path}")
                    require(hashes.setdefault(pixel_hash, split) == split, f"Cross-split duplicate: {path}")
                    decoded = decode_shapes(image)
                require(set(decoded) == set(family["shapes"]), f"Pixel/metadata shape mismatch: {path}")
                for idx, name in enumerate(family["shapes"]):
                    color, box, mask = decoded[name]
                    require(list(box) == family["boxes"][idx], f"Incorrect bounds: {path}/{name}")
                    require(color == family["colors"][idx if variant == 0 else 1-idx],
                            f"Pixel/metadata label mismatch: {path}/{name}")
                    if variant:
                        require(previous[name][2] == mask and previous[name][0] != color,
                                f"Swap changed silhouette or kept color: {path}/{name}")
                    balance[split][name][color] += 1
                    if split == "test":
                        expected_test[(fid, str(variant), name)] = (path, f"What color is the {name}?", color)
                previous = decoded
        require(len(archive.namelist()) == len(paths) and set(archive.namelist()) == paths,
                "Archive membership differs from manifest")
    for split in SPLITS:
        partition = [f for f in manifest if f["split"] == split]
        require(fingerprint(partition) == protocol["fingerprints"][split], f"Split hash mismatch: {split}")
        for name, histogram in balance[split].items():
            require(set(histogram) == set(COLORS) and len(set(histogram.values())) == 1,
                    f"Unequal color counts: {split}/{name}")
    require(balance == protocol["balance"], "Protocol color counts disagree with pixels")
    return expected_test, dict(families=counts, images=len(paths), unique_pixel_hashes=len(hashes),
                               question_color_counts=balance, fingerprints=protocol["fingerprints"])


def group_counts(rows, mode, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {k: [sum(r[mode] == r["label"] for r in group), len(group)] for k, group in groups.items()}


def pair_counts(groups):
    require(all(n == 2 for _, n in groups.values()), "Invalid diagnostic pair size")
    return [sum(ok == 2 for ok, _ in groups.values()), len(groups)]


def scores(rows, mode):
    table = Counter((r["label"], r[mode]) for r in rows)
    return dict(correct=sum(table[c,c] for c in COLORS), total=len(rows),
                by_shape=group_counts(rows, mode, lambda r: r["shape"]),
                by_color=group_counts(rows, mode, lambda r: r["label"]),
                confusion=[[table[true, pred] for pred in COLORS] for true in COLORS],
                same_image=pair_counts(group_counts(rows, mode, lambda r: r["image"])),
                swap=pair_counts(group_counts(rows, mode, lambda r: (r["family"], r["question"]))))


def audit(data, run):
    protocol = read_json(data / "protocol.json")
    config = read_json(run / "config.json")
    protocol_hash = fingerprint(protocol)
    require(config["protocol_sha256"] == protocol_hash, "Protocol differs from training configuration")
    require((protocol["accuracy_target"], protocol["lead_target"]) == (0.85, 0.15),
            "Learning criteria changed")
    expected, details = audit_fixture(data, protocol)
    csv_path = run / "predictions.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    image_choices, text_choices = {}, {}
    for row in rows:
        key = (row["family"], row["variant"], row["shape"])
        observed = (row["image"], row["question"], row["label"])
        require(expected.pop(key, None) == observed, f"Extra, repeated, or mislabeled test row: {key}")
        require(all(row[m] in COLORS for m in MODELS), f"Invalid prediction: {key}")
        require(image_choices.setdefault(row["image"], row["image_only"]) == row["image_only"],
                f"Image-only choice depends on question: {key}")
        require(text_choices.setdefault(row["question"], row["question_only"]) == row["question_only"],
                f"Question-only choice depends on image: {key}")
    require(not expected, f"Missing {len(expected)} test rows")
    models = {mode: scores(rows, mode) for mode in MODELS}
    reported = read_json(run / "metrics.json")
    for mode, result in models.items():
        for k, value in result.items():
            require(value == reported["models"][mode][k], f"Metric mismatch: {mode}/{k}")
    total = len(rows)
    fused, image, question = (models[m]["correct"] for m in MODELS)
    require(image * 2 <= total and question * 4 == total, "Deterministic baseline bound violated")
    targets = dict(accuracy_pass=100*fused >= 85*total,
                   lead_pass=100*(fused-max(image, question)) >= 15*total)
    require(all(reported["targets"][k] == v for k, v in targets.items()), "Target decision mismatch")
    return dict(status="pass", protocol_sha256=protocol_hash, predictions_file_sha256=sha(csv_path.read_bytes()),
                fixture=details, recomputed=models, targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("recorded/data"))
    parser.add_argument("--run", type=Path, default=Path("recorded/run"))
    parser.add_argument("--output", type=Path, default=Path("recorded/audit.json"))
    args = parser.parse_args()
    result = audit(args.data, args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Audit passed for {result['recomputed']['fused']['total']} test rows. Evidence in {args.output}")


if __name__ == "__main__":
    main()
