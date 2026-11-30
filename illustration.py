"""Render two actual held-out families with their saved fused predictions."""
import io
import zipfile
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont


def draw_pairs(rows, data, output):
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    panels = []
    for desired, title in ((True, "All four answers correct"), (False, "Observed error")):
        for family, group in families.items():
            if all(r["label"] == r["fused"] for r in group) == desired:
                panels.append((family, group, title))
                break
    canvas = Image.new("RGB", (800, 66 + 222 * len(panels)), "#f4f2eb")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default
    draw.text((24, 16), "What changes when the colors swap?", fill="#172c30", font=font(size=26))
    with zipfile.ZipFile(data / "pixels.zip") as archive:
        for i, (family, group, title) in enumerate(panels):
            top = 66 + i * 222
            draw.text((24, top), f"{title}   /   {family}", fill="#214851", font=font(size=18))
            for variant, name in enumerate(("Original", "Color swap")):
                pair = [r for r in group if int(r["variant"]) == variant]
                left = 24 + variant * 387
                draw.rounded_rectangle((left, top+30, left+367, top+198), radius=9, fill="white")
                with Image.open(io.BytesIO(archive.read(pair[0]["image"]))) as im:
                    canvas.paste(im.resize((128, 128), Image.Resampling.NEAREST), (left+12, top+52))
                draw.text((left+154, top+44), name, fill="#243137", font=font(size=19))
                for j, r in enumerate(pair):
                    y = top + 81 + j * 52
                    draw.text((left+154, y), f"{r['shape'].capitalize()}  /  true {r['label']}",
                              fill="#445960", font=font(size=15))
                    draw.text((left+154, y+20), f"Model: {r['fused']}",
                              fill="#1c6449" if r["label"] == r["fused"] else "#a53125", font=font(size=15))
    canvas.save(output)

