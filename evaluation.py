"""Frozen scoring rules and a Markdown report derived from held-out predictions."""
import csv
import os
import time
from collections import defaultdict

from fixture import COLORS, SHAPES, digest, encoded, load_fixture, read_json, save_json
from learning import MODES, classify, dataset, load_model, setup
from illustration import draw_pairs


def stratum(rows, mode):
    return [sum(r[mode] == r["label"] for r in rows), len(rows)]


def paired(rows, mode, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    both, failures = 0, []
    for group in groups.values():
        if len(group) != 2 or group[0]["label"] == group[1]["label"]:
            raise ValueError("Expected two distinct labels per diagnostic pair")
        if all(r[mode] == r["label"] for r in group):
            both += 1
        elif len(failures) < 2:
            failures.append(" / ".join(f"{r['image']} {r['shape']} {r['label']}→{r[mode]}" for r in group))
    return [both, len(groups)], failures


def score(rows, protocol):
    result, failures = {}, {}
    for mode in MODES:
        correct, total = stratum(rows, mode)
        same, ex1 = paired(rows, mode, lambda r: r["image"])
        swap, ex2 = paired(rows, mode, lambda r: (r["family"], r["question"]))
        matrix = [[0 for _ in COLORS] for _ in COLORS]
        for r in rows:
            matrix[COLORS.index(r["label"])][COLORS.index(r[mode])] += 1
        result[mode] = dict(correct=correct, total=total, confusion=matrix,
                            by_shape={s: stratum([r for r in rows if r["shape"] == s], mode) for s in SHAPES},
                            by_color={c: stratum([r for r in rows if r["label"] == c], mode) for c in COLORS},
                            same_image=same, swap=swap)
        failures[mode] = dict(same_image=ex1, swap=ex2)
    fused = result["fused"]["correct"]
    lead = fused - max(result[m]["correct"] for m in MODES[1:])
    targets = dict(accuracy_pass=fused >= total * protocol["accuracy_target"],
                   lead_pass=lead >= total * protocol["lead_target"])
    if (result["image_only"]["correct"] > total * protocol["image_ceiling"] or
            result["question_only"]["correct"] > total * protocol["question_ceiling"]):
        raise ValueError("A unimodal bound was exceeded; inspect pairs and balance")
    return dict(models=result, targets=targets), failures


def fraction(pair):
    a, b = pair
    return f"{a}/{b} ({100*a/b:.1f}%)"


def report(metrics, failures, protocol, history, cfg, seconds, protocol_link):
    models = metrics["models"]
    lines = ["# Project 18 · Reading color by shape", "",
             "Each held-out family contributes two images and four answers. A paired success requires both answers to be correct.", "",
             "| Model | Correct answers | Both questions on one image | Same question after color swap |",
             "|---|---:|---:|---:|"]
    for m, v in models.items():
        lines.append(f"| {m} | {fraction([v['correct'],v['total']])} | {fraction(v['same_image'])} | {fraction(v['swap'])} |")
    total = models["fused"]["total"]
    lead = (models["fused"]["correct"] - max(models[m]["correct"] for m in MODES[1:])) / total
    passed = lambda flag: "passed" if flag else "missed"
    lines += ["", f"The fused accuracy target of {protocol['accuracy_target']:.0%} **{passed(metrics['targets']['accuracy_pass'])}**. "
              f"The lead was **{100*lead:.1f} percentage points** over the stronger baseline. "
              f"The {100*protocol['lead_target']:.0f}-point lead target **{passed(metrics['targets']['lead_pass'])}**.", "",
              "Two distinct answers for each image cap deterministic image-only accuracy at 50% and its same-image paired score at zero. "
              "Exact four-color balance within each question fixes deterministic question-only accuracy at 25%. "
              "Changing the target color with a fixed question forces its color-swap paired score to zero.", "",
              "## Correct answers by target", "", "| Group | Fused | Image only | Question only |", "|---|---:|---:|---:|"]
    for key in ("by_shape", "by_color"):
        for item in models["fused"][key]:
            lines.append("| " + " | ".join([item] + [fraction(models[m][key][item]) for m in MODES]) + " |")
    lines += ["", "## Confusion matrices", "", "Rows give the true color. Columns give the predicted color."]
    for m in MODES:
        lines += ["", f"### {m}", "", "| True color | " + " | ".join(COLORS) + " |", "|---|---:|---:|---:|---:|"]
        for c, row in zip(COLORS, models[m]["confusion"], strict=True):
            lines.append("| " + " | ".join([c, *map(str, row)]) + " |")
    lines += ["", "## Paired errors", "", "Each entry gives image, queried shape and true→predicted color. Examples follow manifest order."]
    for m in MODES:
        for key, title in (("same_image","two questions"),("swap","swapped colors")):
            lines += ["", f"**{m}, {title}**", ""]
            lines += ["- " + e for e in failures[m][key]] or ["All pairs were correct."]
    lines += ["", "## Training record", "",
              f"CPU · Python {cfg['python']} · PyTorch {cfg['torch']} · {cfg['threads']} PyTorch threads. "
              f"Each model used {cfg['epochs']} epochs, batch size {cfg['batch_size']}, Adam at {cfg['learning_rate']}, and seed {cfg['seed']}. "
              "The earliest epoch attaining the highest validation accuracy supplied each checkpoint. Each model received one full training configuration.", "",
              "| Model | Parameters | Updates | Selected epoch | Validation correct | Wall seconds | Process CPU seconds |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m, h in history.items():
        epoch = h["selected_epoch"]
        lines.append(f"| {m} | {h['parameters']:,} | {h['updates']} | {epoch} | {h['epochs'][epoch-1]['val_correct']}/{h['val_total']} | {h['wall_seconds']:.1f} | {h['process_cpu_seconds']:.1f} |")
    lines += ["", f"Held-out loading and scoring took {seconds:.2f} wall seconds. Estimates and milestone timing appear in the README.", "",
              "## Interpretation", "", "The two paired scores measure whether the selected color follows the named shape across a question change or a color change. "
              "Counts describe this single seed and renderer. The four answers in each family share geometry and are correlated. "
              "The experiment covers three upright shapes, four flat colors, and one question template. Generalization to photographs, paraphrases and other renderers is unmeasured.", "",
              "![Original and swapped held-out scenes with fused predictions](paired-examples.png)", "",
              f"[Raw predictions](predictions.csv) · [Metrics](metrics.json) · [Validation history](history.json) · [Frozen protocol](<{protocol_link}>)"]
    return "\n".join(lines) + "\n"


def evaluate(data, run):
    start = time.perf_counter()
    protocol, families = load_fixture(data)
    cfg = read_json(run / "config.json")
    if cfg["protocol_sha256"] != digest(encoded(protocol)):
        raise ValueError("Run and evaluation protocol differ")
    setup(cfg["threads"])
    ds, rows = dataset(data, families, "test")
    for mode in MODES:
        model, state = load_model(run / f"{mode}.pt")
        if state["mode"] != mode or state["protocol_sha256"] != cfg["protocol_sha256"]:
            raise ValueError("Wrong checkpoint for this evaluation")
        for r, pred in zip(rows, classify(model, ds, cfg["batch_size"]).tolist(), strict=True):
            r[mode] = COLORS[pred]
    with (run / "predictions.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics, failures = score(rows, protocol)
    seconds = time.perf_counter() - start
    save_json(run / "metrics.json", metrics)
    draw_pairs(rows, data, run / "paired-examples.png")
    link = os.path.relpath(data / "protocol.json", run).replace(os.sep, "/")
    content = report(metrics, failures, protocol, read_json(run / "history.json"), cfg, seconds, link)
    (run / "report.md").write_text(content, encoding="utf-8")
    print(run / "report.md")

