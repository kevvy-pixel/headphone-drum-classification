import csv
import hashlib
import wave
from pathlib import Path

import numpy as np

WAVEFORM_MODELS = {"wave-cnn", "wave-cnn-mamba", "raw-mamba"}
MODEL_NAMES = {
    "cnn": "CNN", "gru": "CNN+GRU", "bigru": "CNN+BiGRU",
    "transformer": "CNN+Transformer", "mel-mamba": "Log-Mel+Mamba",
    "resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2",
    "wave-cnn": "1D-CNN", "wave-cnn-mamba": "1D-CNN+Mamba",
    "raw-mamba": "Raw Audio+Mamba", "svm": "RBF-SVM",
}


def waveform_features(root, manifest, cache):
    from train_drum import RATE, START, LENGTH
    with manifest.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    path = cache.with_name(f"waveform-{digest[:16]}.npy")
    if not path.exists():
        tmp = path.with_suffix(".tmp.npy")
        data = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(rows), 1, LENGTH))
        for index, row in enumerate(rows):
            with wave.open(str(root / row["path"]), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 2, 3):
                    raise ValueError(row["path"])
                wav.setpos(START)
                raw = np.frombuffer(wav.readframes(LENGTH), np.uint8).reshape(LENGTH, 6)[:, :3].copy()
            if hashlib.sha256(raw).hexdigest() != row["hash"]:
                raise ValueError(row["path"])
            b = raw.astype(np.int32)
            value = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            data[index, 0] = ((value ^ 0x800000) - 0x800000).astype(np.float32) / 8388608
        data.flush()
        del data
        tmp.replace(path)
    return np.load(path, mmap_mode="r"), rows


def build_model(name, dropout, mixer_factory):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if name in {"resnet18", "mobilenetv2"}:
        from torchvision.models import mobilenet_v2, resnet18
        if name == "resnet18":
            model = resnet18(weights=None, num_classes=4)
            model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        else:
            model = mobilenet_v2(weights=None, num_classes=4, dropout=dropout)
            model.features[0][0] = nn.Conv2d(1, 32, 3, 2, 1, bias=False)
        nn.init.kaiming_normal_((model.conv1 if name == "resnet18" else model.features[0][0]).weight,
                               mode="fan_out")
        return model

    class SpectrogramCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),
                                         nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.GELU(),
                                         nn.AvgPool2d((4, 1)))
            self.projection = nn.Linear(512, 192)

        def forward(self, x):
            return self.projection(self.encoder(x).flatten(1, 2).transpose(1, 2))

    class GroupedMel(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(512, 192)

        def forward(self, x):
            frames = x[:, 0].transpose(1, 2)
            frames = F.pad(frames, (0, 0, 0, -frames.size(1) % 4))
            return self.projection(frames.reshape(x.size(0), -1, 512))

    class WaveformCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Conv1d(1, 32, 40, 40), nn.BatchNorm1d(32), nn.GELU(),
                                        nn.Conv1d(32, 64, 12, 4), nn.BatchNorm1d(64), nn.GELU(),
                                        nn.Conv1d(64, 192, 22, 12), nn.BatchNorm1d(192), nn.GELU())

        def forward(self, x):
            return self.layers(x).transpose(1, 2)

    class WindowedWaveform(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(3840, 192)

        def forward(self, x):
            return self.projection(x[:, 0].unfold(-1, 3840, 1920))

    class SequenceClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            frontends = {"mel-mamba": GroupedMel, "wave-cnn": WaveformCNN,
                         "wave-cnn-mamba": WaveformCNN, "raw-mamba": WindowedWaveform}
            self.frontend = frontends.get(name, SpectrogramCNN)()
            if name in {"gru", "bigru"}:
                bidirectional = name == "bigru"
                self.gru = nn.GRU(192, 96 if bidirectional else 192, 2,
                                  batch_first=True, dropout=dropout, bidirectional=bidirectional)
            elif name == "transformer":
                self.positions = nn.Parameter(torch.empty(146, 192))
                nn.init.normal_(self.positions, std=0.02)
                layer = nn.TransformerEncoderLayer(192, 4, 256, dropout, activation="gelu",
                                                   batch_first=True, norm_first=True)
                self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            elif name.endswith("mamba"):
                self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(192), mixer_factory(),
                                                           nn.Dropout(dropout)) for _ in range(2)])
            self.norm = nn.LayerNorm(192)
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(192, 4))

        def forward(self, x):
            x = self.frontend(x)
            if name in {"gru", "bigru"}:
                x, _ = self.gru(x)
            elif name == "transformer":
                x = self.transformer(x + self.positions[:x.size(1)])
            elif name.endswith("mamba"):
                for block in self.blocks:
                    x = x + block(x)
            return self.classifier(self.norm(x).mean(dim=1))

    return SequenceClassifier()


def run_svm(args, mel, rows):
    import json
    from joblib import dump
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from train_drum import LABELS, metrics

    x = np.concatenate((mel[:, 0].mean(-1), mel[:, 0].std(-1)), axis=1)
    y = np.array([int(row["labelId"]) for row in rows])
    splits = {name: np.array([i for i, row in enumerate(rows) if row["split"] == name])
              for name in ("train", "val", "test")}
    train, val, test = (splits[key] for key in ("train", "val", "test"))
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x)
    history, best = [], None
    for c in (0.3, 1, 3, 10):
        for gamma in (0.25/256, 1/256, 4/256):
            model = SVC(C=c, gamma=gamma, probability=True, random_state=args.seed)
            model.fit(x[train], y[train])
            prediction = model.predict_proba(x[val]).argmax(1)
            validation = metrics(prediction, y[val])
            history.append(dict(C=c, gamma=gamma, **validation))
            key = (validation["macro_f1"], validation["accuracy"], -c, -gamma)
            if best is None or key > best[0]:
                best = key, model, history[-1]
    _, model, validation = best
    probs = model.predict_proba(x[test])
    args.output.mkdir(parents=True, exist_ok=False)
    dump(dict(model=model, scaler=scaler, labels=LABELS), args.output / "best.joblib")
    (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    report = dict(seed=args.seed, model="svm", labels=LABELS, validation=validation,
                  test=metrics(probs.argmax(1), y[test]), best_epoch=None,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    with (args.output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "group", "actual", "predicted", *[f"p_{label}" for label in LABELS]])
        for i, p in zip(test, probs):
            row = rows[i]
            writer.writerow([row["path"], row["group"], row["label"], LABELS[p.argmax()], *p.tolist()])
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
