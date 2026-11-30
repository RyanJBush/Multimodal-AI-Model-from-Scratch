"""Trainable spatial attention and matched unimodal ablations on CPU."""
import platform
import sys
import time
import zipfile

import PIL
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from fixture import COLORS, SIZE, VOCAB, digest, encoded, examples, load_fixture, read_pixels, save_json, tokens

MODES = ("fused", "image_only", "question_only")


def tensor_image(image):
    return (torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            .reshape(SIZE, SIZE, 3).permute(2, 0, 1).float().div_(255))


def dataset(root, families, split):
    families = [f for f in families if f["split"] == split]
    with zipfile.ZipFile(root / "pixels.zip") as archive:
        images = {v["image"]: tensor_image(read_pixels(archive, v)) for f in families for v in f["views"]}
    rows = list(examples(families))
    return TensorDataset(torch.stack([images[r["image"]] for r in rows]),
                         torch.tensor([tokens(r["question"]) for r in rows]),
                         torch.tensor([COLORS.index(r["label"]) for r in rows])), rows


class ColorReader(nn.Module):
    """Learn where the queried shape is, then read weighted RGB at those locations."""
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        self.mode = mode
        width = 24
        if mode != "image_only":
            self.words = nn.Embedding(len(VOCAB), width)
            self.query = nn.Linear(width, width)
        if mode != "question_only":
            # Brightness exposes silhouette; retain a spatial 8 x 8 grid of learned keys.
            self.keys = nn.Sequential(nn.Conv2d(1, 12, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv2d(12, width, 3, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(width, width, 3, padding=1))
            if mode == "image_only":
                self.query_vector = nn.Parameter(torch.randn(width))
        self.head = nn.Sequential(nn.Linear(width if mode == "question_only" else 3, 32),
                                  nn.ReLU(), nn.Linear(32, len(COLORS)))

    def forward(self, pixels, question_ids):
        if self.mode != "image_only":
            # All five words are embedded. The final token identifies the requested shape.
            embeddings = self.words(question_ids)
            query = self.query(embeddings[:, -1] + embeddings.mean(dim=1))
        if self.mode == "question_only":
            return self.head(query)
        if self.mode == "image_only":
            query = self.query_vector.expand(pixels.shape[0], -1)
        keys = self.keys(pixels.amax(dim=1, keepdim=True)).flatten(2)
        weights = torch.bmm(query.unsqueeze(1), keys).div(keys.shape[1] ** 0.5).softmax(dim=-1)
        colors = F.avg_pool2d(pixels, 4).flatten(2)
        return self.head(torch.bmm(colors, weights.transpose(1, 2)).squeeze(-1))


def setup(threads):
    if threads < 1:
        raise ValueError("CPU thread count must be positive")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


@torch.inference_mode()
def classify(model, ds, batch_size):
    model.eval()
    return torch.cat([model(x, q).argmax(dim=1) for x, q, _ in DataLoader(ds, batch_size=batch_size)])


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ColorReader(state["mode"])
    model.load_state_dict(state["weights"])
    return model.eval(), state


def train(data, run, seed=1818, epochs=32, batch_size=64, lr=0.003, threads=2):
    if min(epochs, batch_size) < 1 or lr <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    setup(threads)
    protocol, families = load_fixture(data)
    train_set, _ = dataset(data, families, "train")
    validation, _ = dataset(data, families, "validation")
    run.mkdir(parents=True, exist_ok=False)
    cfg = dict(seed=seed, epochs=epochs, batch_size=batch_size, learning_rate=lr,
               threads=threads, optimizer="Adam", selection=protocol["selection"],
               protocol_sha256=digest(encoded(protocol)), manifest_sha256=protocol["manifest_sha256"],
               device="cpu", python=sys.version.split()[0], torch=str(torch.__version__),
               pillow=PIL.__version__, os=platform.system(), architecture="ColorReader-v1")
    save_json(run / "config.json", cfg)
    history = {}
    for mode in MODES:
        start, cpu_start = time.perf_counter(), time.process_time()
        torch.manual_seed(seed)
        model = ColorReader(mode)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        order = torch.Generator().manual_seed(seed)
        batches = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=order)
        log = []
        best = -1
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.
            for x, q, y in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x, q), y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(y)
            correct = int((classify(model, validation, batch_size) == validation.tensors[2]).sum())
            log.append(dict(epoch=epoch, training_loss=loss_sum / len(train_set), val_correct=correct))
            if correct > best:
                best, selected = correct, epoch
                torch.save(dict(mode=mode, epoch=epoch, weights=model.state_dict(),
                                protocol_sha256=cfg["protocol_sha256"]), run / f"{mode}.pt")
            if epoch == 1 or epoch % 8 == 0:
                print(f"{mode} epoch {epoch}: validation {correct}/{len(validation)}", flush=True)
        history[mode] = dict(epochs=log, selected_epoch=selected, val_total=len(validation),
                             parameters=sum(p.numel() for p in model.parameters()),
                             updates=epochs * len(batches), wall_seconds=time.perf_counter()-start,
                             process_cpu_seconds=time.process_time()-cpu_start)
        save_json(run / "history.json", history)

