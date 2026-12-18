import argparse
import csv
import hashlib
import json
import math
import random
import wave
from pathlib import Path

import numpy as np

LABELS = ["良品", "轻微", "中等", "严重"]
SPLITS = ["train", "val", "test"]
START, LENGTH, RATE = 134400, 280800, 48000
HERE = Path(__file__).resolve().parent


def features(root, manifest, cache):
    rows = list(csv.DictReader(manifest.open(encoding="utf-8-sig")))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if cache.exists():
        with np.load(cache) as archive:
            if archive["manifest"].item() == digest:
                return archive["features"], rows
    frequencies = np.fft.rfftfreq(2048, 1 / RATE)
    upper_mel = 2595 * np.log10(1 + 24000 / 700)
    edges = 700 * (10 ** (np.linspace(0, upper_mel, 130) / 2595) - 1)
    left, mid, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    filters = np.maximum(0, np.minimum((frequencies - left) / (mid - left),
                                      (right - frequencies) / (right - mid))).astype(np.float32)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(2048) / 2048)).astype(np.float32)
    result = np.empty((len(rows), 1, 128, 581), dtype=np.float32)
    for index, row in enumerate(rows):
        with wave.open(str(root / row["path"]), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 2, 3):
                raise ValueError(row["path"])
            wav.setpos(START)
            raw = np.frombuffer(wav.readframes(LENGTH), np.uint8).reshape(LENGTH, 6)
        left_bytes = raw[:, :3].copy()
        if hashlib.sha256(left_bytes).hexdigest() != row["hash"]:
            raise ValueError(f"Recording differs from manifest: {row['path']}")
        pcm = left_bytes.astype(np.int32)
        value = pcm[:, 0] | (pcm[:, 1] << 8) | (pcm[:, 2] << 16)
        signal = ((value ^ 0x800000) - 0x800000).astype(np.float32) / 8388608
        frames = np.lib.stride_tricks.sliding_window_view(signal, 2048)[::480]
        power = (np.abs(np.fft.rfft(frames * window, axis=-1)) ** 2).astype(np.float32)
        result[index, 0] = np.log10(np.maximum(filters @ power.T, 1e-12))
        if (index + 1) % 200 == 0:
            print(f"Prepared {index + 1}/{len(rows)}", flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite log-Mel")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".tmp.npz")
    np.savez(temp, features=result, manifest=digest)
    temp.replace(cache)
    return result, rows


def metrics(predictions, truth):
    matrix = np.bincount(4 * truth + predictions, minlength=16).reshape(4, 4)
    hits = np.diag(matrix)
    actual = matrix.sum(1)
    predicted = matrix.sum(0)
    f1 = 2 * hits / np.maximum(actual + predicted, 1)
    return dict(accuracy=float(hits.sum() / matrix.sum()), macro_f1=float(f1.mean()),
                recall=(hits / np.maximum(actual, 1)).tolist(), f1=f1.tolist(),
                confusion_matrix=matrix.tolist())


def train(args, data, rows):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from selective_scan import selective_scan, check_scan

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    from drum_baselines import WAVEFORM_MODELS, build_model
    if args.model.endswith("mamba"):
        check_scan()
    waveform = args.model in WAVEFORM_MODELS
    indices = {split: np.array([i for i, row in enumerate(rows) if row["split"] == split])
               for split in SPLITS}
    if waveform:
        total = squares = count = 0
        for batch in np.array_split(indices["train"], 28):
            raw = data[batch]
            total += raw.sum(dtype=np.float64)
            squares += np.square(raw, dtype=np.float64).sum()
            count += raw.size
        mean = np.array(total / count, dtype=np.float32)
        std = np.array(max((squares / count - (total / count)**2)**0.5, 1e-6), dtype=np.float32)
        def batch_inputs(batch):
            return torch.from_numpy((data[batch] - mean) / std).cuda()
    else:
        stats_data = data[indices["train"]]
        mean = stats_data.mean((0, 3), dtype=np.float64).astype(np.float32)[..., None]
        std = stats_data.std((0, 3), dtype=np.float64).astype(np.float32)[..., None].clip(1e-6)
        del stats_data
        x = torch.from_numpy((data - mean) / std)
        def batch_inputs(batch):
            return x[batch].cuda()
    y = torch.tensor([int(row["labelId"]) for row in rows])

    class Mixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(192, 768, bias=False)
            self.conv = nn.Conv1d(384, 384, 3, padding=2, groups=384)
            self.params = nn.Linear(384, 12 + 32, bias=False)
            self.step = nn.Linear(12, 384)
            nn.init.uniform_(self.step.weight, -(12 ** -0.5), 12 ** -0.5)
            initial = torch.exp(torch.empty(384).uniform_(math.log(0.001), math.log(0.1)))
            with torch.no_grad():
                self.step.bias.copy_(initial + torch.log(-torch.expm1(-initial)))
            self.log_a = nn.Parameter(torch.arange(1, 17).float().log()[:, None].repeat(1, 384))
            self.skip = nn.Parameter(torch.ones(384))
            self.output = nn.Linear(384, 192, bias=False)

        def forward(self, x):
            u, gate = self.input(x).chunk(2, dim=-1)
            u = F.silu(self.conv(u.transpose(1, 2))[..., :x.size(1)].transpose(1, 2))
            delta, b, c = self.params(u).split((12, 16, 16), dim=-1)
            step = F.softplus(self.step(delta).float())
            result = selective_scan(u, step, -self.log_a.exp(), b, c)
            return self.output((result + u * self.skip) * F.silu(gate))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
                                     nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.GELU(),
                                     nn.AvgPool2d((4, 1)))
            self.embed = nn.Linear(512, 192)
            self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(192), Mixer(), nn.Dropout(args.dropout))
                                         for _ in range(2)])
            self.head = nn.Sequential(nn.LayerNorm(192))
            self.classifier = nn.Sequential(nn.Dropout(args.dropout), nn.Linear(192, 4))

        def forward(self, x):
            x = self.embed(self.cnn(x).flatten(1, 2).transpose(1, 2))
            for block in self.blocks:
                x = x + block(x)
            return self.classifier(self.head(x).mean(dim=1))

    args.output.mkdir(parents=True, exist_ok=args.evaluate_only)
    model = (Model() if args.model == "cnn-mamba"
             else build_model(args.model, args.dropout, Mixer)).cuda()
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if name.endswith(("log_a", "skip")) else decay).append(param)
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0}],
                                  lr=args.lr, weight_decay=1e-2)
    counts = torch.bincount(y[indices["train"]], minlength=len(LABELS)).float()
    weights = (counts.mean() / counts).pow(args.weight_power)
    weights = (weights / weights.mean()).cuda()
    configuration = dict(seed=args.seed, lr=args.lr, weight_power=args.weight_power,
                         dropout=args.dropout, batch=args.batch, max_epochs=args.epochs)
    count_params = sum(p.numel() for p in model.parameters())
    history = []
    best_key, best_epoch = (-1, -float("inf")), 0
    checkpoint = args.output / "best.pt"

    def evaluate(split):
        model.eval()
        logits = []
        with torch.inference_mode():
            for batch in np.array_split(indices[split], math.ceil(len(indices[split]) / args.batch)):
                logits.append(model(batch_inputs(batch)).cpu())
        scores = torch.cat(logits)
        truth = y[indices[split]]
        report = metrics(scores.argmax(1).numpy(), truth.numpy())
        report["loss"] = F.cross_entropy(scores, truth).item()
        return report, scores.softmax(dim=1).numpy()

    if args.evaluate_only:
        selected = json.loads((args.output / "validation.json").read_text(encoding="utf-8"))
        if selected["configuration"] != configuration:
            raise ValueError("Evaluation settings differ from the saved validation run")
        history = json.loads((args.output / "history.json").read_text(encoding="utf-8"))
        best_epoch = selected["best_epoch"]
    for epoch in (() if args.evaluate_only else range(1, args.epochs + 1)):
        model.train()
        order = np.random.permutation(indices["train"])
        train_loss = torch.zeros((), device="cuda")
        for start in range(0, len(order), args.batch):
            batch = order[start:start + args.batch]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch_inputs(batch)), y[batch].cuda(), weight=weights)
            loss.backward()
            optimizer.step()
            train_loss += loss.detach() * len(batch)
        validation, _ = evaluate("val")
        record = dict(epoch=epoch, train_loss=train_loss.item() / len(order), **validation)
        history.append(record)
        print(json.dumps(record), flush=True)
        key = (validation["macro_f1"], -validation["loss"])
        if key > best_key:
            best_key, best_epoch = key, epoch
            torch.save(dict(model=model.state_dict(), feature_mean=torch.from_numpy(mean),
                            feature_std=torch.from_numpy(std), labels=LABELS, epoch=epoch), checkpoint)
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        if epoch - best_epoch >= 6:
            break
    if not args.evaluate_only:
        selection = dict(configuration=configuration, best_epoch=best_epoch,
                         validation=history[best_epoch - 1], epochs=len(history),
                         class_weights=weights.cpu().tolist())
        (args.output / "validation.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    if args.validation_only:
        return
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    test, probabilities = evaluate("test")
    report = dict(seed=args.seed, best_epoch=best_epoch, epochs=len(history), parameters=count_params,
                  labels=LABELS, model=args.model, configuration=configuration, validation=history[best_epoch - 1], test=test,
                  torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "group", "actual", "predicted", *[f"p_{label}" for label in LABELS]])
        for index, p in zip(indices["test"], probabilities):
            row = rows[index]
            writer.writerow([row["path"], row["group"], row["label"], LABELS[p.argmax()], *p.tolist()])
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    from drum_baselines import MODEL_NAMES, WAVEFORM_MODELS, run_svm, waveform_features
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=HERE / "耳机鼓声_四分类划分.csv")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=("cnn-mamba", *MODEL_NAMES), default="cnn-mamba")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-power", type=float, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--features-only", action="store_true")
    mode.add_argument("--validation-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    loader = waveform_features if args.model in WAVEFORM_MODELS else features
    data, rows = loader(args.root, args.manifest, args.cache)
    if not args.features_only:
        if args.model == "svm":
            run_svm(args, data, rows)
        else:
            train(args, data, rows)
