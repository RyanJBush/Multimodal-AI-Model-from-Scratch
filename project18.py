"""Local CLI for the synthetic visual question-answering experiment."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from evaluation import evaluate
from fixture import COLORS, SIZE, generate, question, read_json, tokens
from learning import load_model, setup, tensor_image, train

DATA = Path("recorded/data")
RUN = Path("recorded/run")


@torch.inference_mode()
def predict(checkpoint, image_path, questions):
    setup(2)
    model, _ = load_model(checkpoint)
    with Image.open(image_path) as img:
        if img.size != (SIZE, SIZE):
            raise ValueError(f"Expected a {SIZE} x {SIZE} image")
        pixels = tensor_image(img.convert("RGB")).unsqueeze(0)
    for text in questions:
        label = model(pixels, torch.tensor([tokens(text)])).argmax(dim=1).item()
        print(f"{text}  {COLORS[label]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    gen = subs.add_parser("generate", help="create a new balanced fixture and frozen protocol")
    gen.add_argument("--data", type=Path, default=DATA)
    gen.add_argument("--seed", type=int, default=1801)
    gen.add_argument("--blocks", nargs=3, type=int, default=[36, 6, 10], metavar=("TRAIN", "VAL", "TEST"))
    fit = subs.add_parser("train", help="fit all three models using train and validation only")
    fit.add_argument("--epochs", type=int, default=32)
    fit.add_argument("--seed", type=int, default=1818)
    fit.add_argument("--threads", type=int, default=2)
    ev = subs.add_parser("evaluate", help="score the selected checkpoints on the frozen test split")
    for cmd in (fit, ev):
        cmd.add_argument("--data", type=Path, default=DATA)
        cmd.add_argument("--run", type=Path, default=RUN)
    rend = subs.add_parser("evaluate-renderer", help="evaluate all three frozen checkpoints on matched renderer shifts")
    rend.add_argument("--out", type=Path, required=True, help="new output directory")
    pred = subs.add_parser("predict", help="answer a question about a 32 x 32 image")
    pred.add_argument("--checkpoint", type=Path, default=RUN / "fused.pt")
    pred.add_argument("--image", type=Path, required=True)
    pred.add_argument("--question", required=True)
    demo = subs.add_parser("demo", help="ask both questions about the included training sample")
    demo.add_argument("--checkpoint", type=Path, default=RUN / "fused.pt")
    demo.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if args.command == "generate":
        print("Manifest SHA-256:", generate(args.data, args.seed, args.blocks)["manifest_sha256"])
    elif args.command == "train":
        train(args.data, args.run, seed=args.seed, epochs=args.epochs, threads=args.threads)
    elif args.command == "evaluate":
        evaluate(args.data, args.run)
    elif args.command == "evaluate-renderer":
        from renderer_holdout import evaluate_renderer
        evaluate_renderer(DATA, RUN, Path("recorded/renderer-v2/protocol.json"), args.out)
        print(args.out / "metrics.json")
    elif args.command == "predict":
        predict(args.checkpoint, args.image, [args.question])
    else:
        sample = read_json(args.data / "manifest.json")[0]
        predict(args.checkpoint, args.data / "sample.png", [question(s) for s in sample["shapes"]])


if __name__ == "__main__":
    main()

