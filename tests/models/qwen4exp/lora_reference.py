"""Small PEFT fixtures and an independent projection oracle, not a model runner."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


QSA = range(3, 40, 4)
# (input, output). q includes the gate rows.
SHAPES = {"q_proj": (2048, 8192), "k_proj": (2048, 512), "v_proj": (2048, 512), "o_proj": (4096, 2048)}

GDN, SHARED = "linear_attn.out_proj", "mlp.shared_expert.down_proj"
ALL_SHAPES = {**SHAPES, GDN: (4096, 2048), SHARED: (512, 2048)}
# Config, weights. Revisions and source links are in docs/models/qwen4-lora-qa.md.
PINNED = {
    "trial-14": ("6825c1961f24723d351b6efa6e962527dde498707aa5da613bc7ade565aa3d3c",
                 "639272967b5fc9363dd345968a571e2c4ed38211c7c8c672f8e58d0b44cfbd66"),
}


def pinned_adapter(root, name):
    """Read only the two expected local files, never a link or remote adapter code."""
    folder = root.resolve(strict=True) / name
    for filename, sha in zip(("adapter_config.json", "adapter_model.safetensors"), PINNED[name]):
        path = folder / filename
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError(f"expected regular file {path} (no links)")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"wrong SHA-256 for {path}")
    return folder


def key(layer, module, side):
    path = f"self_attn.{module}" if module in SHAPES else module
    return f"base_model.model.model.language_model.layers.{layer}.{path}.lora_{side}.weight"


def write_fixture(directory: Path, seed: int, layers=None, *, target=None):
    """Write all QSA targets or an isolated residual writer; never overwrite existing files."""
    directory.mkdir(exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(directory)
    shapes = SHAPES if target is None else {target: ALL_SHAPES[target]}
    if layers is None:
        layers = QSA if target is None else [i for i in range(40) if target == SHARED or i not in QSA]
    r = 8
    config = {"base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "peft_type": "LORA",
              "r": r, "lora_alpha": 2 * r, "bias": "none",
              "target_modules": [name.split(".")[-1] for name in shapes]}
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    rng = np.random.default_rng(seed)
    tensors = {}
    for layer in layers:
        for module, (n_in, n_out) in shapes.items():
            a = rng.normal(0, 1 / np.sqrt(n_in), (r, n_in))
            b = rng.normal(0, 0.02 / np.sqrt(r), (n_out, r))
            tensors[key(layer, module, "A")] = a.astype(np.float16)
            tensors[key(layer, module, "B")] = b.astype(np.float16)
    save_file(tensors, directory / "adapter_model.safetensors", metadata={"format": "pt"})


def project(x, base_output, a, b, alpha):
    """Double-precision PEFT reference for row batches; base_output is the existing projection."""
    x, y, a, b = [np.asarray(t, dtype=np.float64) for t in (x, base_output, a, b)]
    if not (x.ndim == y.ndim == a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1] > 0
            and x.shape == (len(y), a.shape[1]) and y.shape[1] == len(b)):
        raise ValueError("incompatible LoRA projection")
    return y + ((x @ a.T) @ b.T) * (alpha / a.shape[0])


def check_adapter(probe, folder, dst):
    run = subprocess.run([probe, folder, dst], stdout=subprocess.PIPE, text=True)
    if run.returncode:
        raise AssertionError(f"{folder.name}: probe exited {run.returncode}: {run.stdout}")
    config = json.loads((folder / "adapter_config.json").read_bytes())
    weights = load_file(folder / "adapter_model.safetensors")
    rows, manifest = [], []
    for layer in range(40):
        for module, (n_in, n_out) in ALL_SHAPES.items():
            if key(layer, module, "A") not in weights:
                continue
            a, b = [weights.pop(key(layer, module, side)) for side in "AB"]
            manifest.append(f"{layer} {module} {config['r']}")
            x = ((np.arange(n_in) % 13) - 6)[None, :] / 7.0
            rows.append(project(x, np.full((1, n_out), 0.125), a, b, config["lora_alpha"]).ravel())
    if weights or manifest != run.stdout.splitlines():
        raise AssertionError(f"{folder.name}: loader and safetensors disagree on layers, targets or rank")
    out = np.fromfile(dst, dtype="<f8")
    ref = np.concatenate(rows)
    np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-12, equal_nan=False)
    diff = abs(out - ref)
    print(f"{folder.name}: {len(manifest)} projections, {len(ref)} outputs, max_abs={diff.max():.4g}, "
          f"max_rel={(diff / np.maximum(abs(ref), 1e-12)).max():.4g}", flush=True)


def check_loader(probe, root=None, pinned=None):
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "rows.bin"
        for name, seed, target in (("a", 13, None), ("b", 37, None),
                                   ("gdn", 43, GDN), ("shared", 53, SHARED)):
            folder = Path(tmp) / name
            write_fixture(folder, seed, target=target)
            check_adapter(probe, folder, dst)
        bad = Path(tmp) / "invalid"
        write_fixture(bad, 13, layers=[0])
        if subprocess.run([probe, bad, dst]).returncode != 1:
            raise AssertionError("expected loader rejection on a non-QSA layer")
        if pinned:
            check_adapter(probe, pinned_adapter(root, pinned), dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="path to the compiled lora_projection_probe")
    parser.add_argument("--root", type=Path, help="same trusted directory as --lora-root")
    parser.add_argument("--pinned", choices=PINNED, help="also check a SHA-pinned local PEFT adapter")
    args = parser.parse_args()
    if args.pinned and not args.root:
        parser.error("--pinned needs --root")
    check_loader(args.probe.resolve(), args.root, args.pinned)
