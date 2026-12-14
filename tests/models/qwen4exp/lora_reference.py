"""Small PEFT fixtures and an independent projection oracle, not a model runner."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


QSA = range(3, 40, 4)
# (input, output). q includes the gate rows.
SHAPES = {"q_proj": (2048, 8192), "k_proj": (2048, 512), "v_proj": (2048, 512), "o_proj": (4096, 2048)}


def key(layer, module, side):
    return f"base_model.model.model.language_model.layers.{layer}.self_attn.{module}.lora_{side}.weight"


def write_fixture(directory: Path, seed: int, layers=QSA):
    """Write a new FP16 adapter directory. Layer 0 instead of QSA makes a negative fixture."""
    directory.mkdir(exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(directory)
    r = 8
    config = {"base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "peft_type": "LORA",
              "r": r, "lora_alpha": 2 * r, "bias": "none", "target_modules": list(SHAPES)}
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    rng = np.random.default_rng(seed)
    tensors = {}
    for layer in layers:
        for module, (n_in, n_out) in SHAPES.items():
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


def check_loader(probe):
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "rows.bin"
        for name, seed in (("a", 13), ("b", 37)):
            folder = Path(tmp) / name
            write_fixture(folder, seed)
            subprocess.run([probe, folder, dst], check=True)
            out = np.fromfile(dst, dtype="<f8")
            weights = load_file(folder / "adapter_model.safetensors")
            rows = []
            for layer in QSA:
                for module, (n_in, n_out) in SHAPES.items():
                    a, b = [weights[key(layer, module, side)] for side in "AB"]
                    x = ((np.arange(n_in) % 13) - 6)[None, :] / 7.0
                    rows.append(project(x, np.full((1, n_out), 0.125), a, b, 16).ravel())
            ref = np.concatenate(rows)
            np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-12)
            diff = abs(out - ref)
            print(f"{name}: {len(ref)} outputs, max_abs={diff.max():.4g}, "
                  f"max_rel={(diff / np.maximum(abs(ref), 1e-12)).max():.4g}", flush=True)
        bad = Path(tmp) / "invalid"
        write_fixture(bad, 13, layers=[0])
        if subprocess.run([probe, bad, dst]).returncode != 1:
            raise AssertionError("expected loader rejection on a non-QSA layer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="path to the compiled lora_projection_probe")
    check_loader(parser.parse_args().probe.resolve())
