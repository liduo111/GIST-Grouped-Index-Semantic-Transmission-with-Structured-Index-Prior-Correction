from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from PIL import Image

from paper_ieee_jscc.experiments.baseline_code._paths import KODAK24_DIR, RAW_METRICS_ROOT, WORKSPACE_ROOT
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


JCM_REPO_ROOT = WORKSPACE_ROOT / "_external" / "JCM-VAE"
DEFAULT_OUTPUT_DIR = RAW_METRICS_ROOT / "jcm_vae_official_4qam_bpp025_kodak24_20260602_dense"
DEFAULT_IMG_SIZE = 256
DEFAULT_PATCH_SIZE = 32
DEFAULT_CHANNEL_USE = 128
DEFAULT_MOD_METHOD = "4qam"
DEFAULT_CHECKPOINT_SNR = 12.0
OFFICIAL_TRAIN_SNRS = (-18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0)


def _image_paths(dataset_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        paths.extend(Path(dataset_dir).glob(pattern))
    return sorted(paths)


def _safe_mean_std(values: Iterable[object]) -> tuple[float, float]:
    usable: List[float] = []
    for value in values:
        try:
            number = float(value)
        except Exception:
            continue
        if not math.isnan(number):
            usable.append(number)
    if not usable:
        return float("nan"), float("nan")
    mean = sum(usable) / len(usable)
    variance = sum((item - mean) ** 2 for item in usable) / len(usable)
    return mean, math.sqrt(variance)


def _modulation_bits_per_complex_symbol(mod_method: str) -> int:
    method = mod_method.strip().lower()
    if method == "bpsk":
        return 1
    if method in ("4qam", "qpsk"):
        return 2
    if method == "16qam":
        return 4
    if method == "64qam":
        return 6
    raise ValueError(f"Unsupported JCM-VAE modulation: {mod_method}")


def estimate_source_bpp(channel_use: int, mod_method: str, patch_size: int = DEFAULT_PATCH_SIZE) -> float:
    bits_per_symbol = _modulation_bits_per_complex_symbol(mod_method)
    return float(channel_use * bits_per_symbol) / float(patch_size * patch_size)


def _checkpoint_name(mod_method: str, train_snr: float, channel_use: int) -> str:
    return f"CIFAR_SNR{train_snr:.3f}_Trans{int(channel_use)}_{mod_method}.pth.tar"


def _checkpoint_path(
    checkpoint_root: Path,
    mod_method: str,
    train_snr: float,
    channel_use: int,
) -> Path:
    return Path(checkpoint_root) / mod_method / _checkpoint_name(mod_method, float(train_snr), int(channel_use))


def _nearest_official_snr(snr: float) -> float:
    return min(OFFICIAL_TRAIN_SNRS, key=lambda item: abs(float(item) - float(snr)))


def _ensure_official_jcm_on_path() -> None:
    repo = str(JCM_REPO_ROOT)
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    # The official repository imports local modules as top-level names.
    sys.modules.pop("modules", None)
    sys.modules.pop("network", None)


def load_official_jcm_model(
    *,
    mod_method: str,
    channel_use: int,
    checkpoint_snr: float,
    checkpoint_root: Path,
    device: torch.device,
):
    _ensure_official_jcm_on_path()
    from network import JCM  # type: ignore

    checkpoint = _checkpoint_path(checkpoint_root, mod_method, checkpoint_snr, channel_use)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing official JCM-VAE checkpoint: {checkpoint}")

    config = SimpleNamespace(
        channel_use=int(channel_use),
        mod_method=str(mod_method),
        mode="test",
        snr_train=float(checkpoint_snr),
        snr_test=float(checkpoint_snr),
    )
    model = JCM(config, device).to(device)
    state_dict = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, checkpoint


def split_patches(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"Expected [1,C,H,W] tensor, got {tuple(x.shape)}")
    _, c, h, w = x.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"Image size {(h, w)} must be divisible by patch_size={patch_size}")
    patches = (
        x.unfold(2, patch_size, patch_size)
        .unfold(3, patch_size, patch_size)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .view(-1, c, patch_size, patch_size)
    )
    return patches


def stitch_patches(patches: torch.Tensor, image_size: int, patch_size: int) -> torch.Tensor:
    if patches.ndim != 4:
        raise ValueError(f"Expected [N,C,P,P] patches, got {tuple(patches.shape)}")
    grid = image_size // patch_size
    if patches.shape[0] != grid * grid:
        raise ValueError(f"Expected {grid * grid} patches, got {patches.shape[0]}")
    c = patches.shape[1]
    x = (
        patches.view(1, grid, grid, c, patch_size, patch_size)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(1, c, image_size, image_size)
    )
    return x


def _save_tensor_image(tensor: torch.Tensor, output_path: Path) -> None:
    array = (
        tensor.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    Image.fromarray(array).save(output_path)


def run_model_on_image(
    model,
    x_minus_one_to_one: torch.Tensor,
    *,
    snr_db: float,
    image_size: int,
    patch_size: int,
    patch_batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    model.config.snr_test = float(snr_db)
    patches = split_patches(x_minus_one_to_one, patch_size)
    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, patches.shape[0], patch_batch_size):
            batch = patches[start : start + patch_batch_size].to(device)
            _, _, _, _, recon = model(batch)
            outputs.append(recon.detach().cpu())
    recon_patches = torch.cat(outputs, dim=0).to(device)
    recon = stitch_patches(recon_patches, image_size=image_size, patch_size=patch_size)
    return ((recon + 1.0) / 2.0).clamp(0.0, 1.0)


def build_summary_rows(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["method"]), int(record["snr"]))].append(dict(record))

    rows: List[Dict[str, object]] = []
    for (method, snr), items in sorted(grouped.items(), key=lambda pair: (pair[0][0], pair[0][1])):
        row: Dict[str, object] = {
            "method": method,
            "channel": "awgn",
            "snr": int(snr),
            "count": len(items),
            "mod_method": items[0]["mod_method"],
            "channel_use": items[0]["channel_use"],
            "checkpoint_snr": items[0]["checkpoint_snr"],
        }
        for key in ("psnr", "ssim", "lpips", "bpp_estimate", "inference_time_ms"):
            mean_v, std_v = _safe_mean_std(item.get(key) for item in items)
            row[f"{key}_mean"] = mean_v
            row[f"{key}_std"] = std_v
        rows.append(row)
    return rows


def run_jcm_vae_official_eval(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    checkpoint_root: Path = JCM_REPO_ROOT / "checkpoints",
    snr_list: Optional[Sequence[int]] = None,
    mod_method: str = DEFAULT_MOD_METHOD,
    channel_use: int = DEFAULT_CHANNEL_USE,
    checkpoint_snr: float = DEFAULT_CHECKPOINT_SNR,
    adaptive_checkpoint: bool = False,
    img_size: int = DEFAULT_IMG_SIZE,
    patch_size: int = DEFAULT_PATCH_SIZE,
    patch_batch_size: int = 64,
    max_images: Optional[int] = None,
    seed: int = 0,
    save_all_reconstructions: bool = False,
    method_name: Optional[str] = None,
) -> Dict[str, Path]:
    from gdun_visualize_16x16 import (
        LPIPSEvaluator,
        calculate_psnr,
        calculate_ssim,
        load_and_preprocess_image,
    )

    if snr_list is None:
        snr_list = list(range(16))
    if img_size % patch_size != 0:
        raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")

    bpp_estimate = estimate_source_bpp(channel_use, mod_method, patch_size=patch_size)
    if mod_method == "4qam" and int(channel_use) == 128 and abs(bpp_estimate - 0.25) > 1e-9:
        raise RuntimeError("Unexpected JCM-VAE 4QAM Trans128 bpp estimate")
    if method_name is None:
        prefix = "retrained" if "retrain" in str(checkpoint_root).lower() else "official"
        method_name = f"JCM-VAE {prefix} {mod_method.upper()}"

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_eval = LPIPSEvaluator(device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = output_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    image_paths = _image_paths(Path(dataset_dir))
    if max_images is not None:
        image_paths = image_paths[: int(max_images)]
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_dir}")

    model_cache: Dict[float, object] = {}
    checkpoint_cache: Dict[float, Path] = {}

    def get_model(test_snr: int):
        train_snr = _nearest_official_snr(float(test_snr)) if adaptive_checkpoint else float(checkpoint_snr)
        if train_snr not in model_cache:
            model, checkpoint_path = load_official_jcm_model(
                mod_method=mod_method,
                channel_use=channel_use,
                checkpoint_snr=train_snr,
                checkpoint_root=Path(checkpoint_root),
                device=device,
            )
            model_cache[train_snr] = model
            checkpoint_cache[train_snr] = checkpoint_path
        return model_cache[train_snr], checkpoint_cache[train_snr], train_snr

    records: List[Dict[str, object]] = []
    for image_path in image_paths:
        target = load_and_preprocess_image(str(image_path), img_size).unsqueeze(0).to(device)
        x_minus_one_to_one = target * 2.0 - 1.0
        for snr in snr_list:
            model, used_checkpoint, used_train_snr = get_model(int(snr))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            recon = run_model_on_image(
                model,
                x_minus_one_to_one,
                snr_db=float(snr),
                image_size=img_size,
                patch_size=patch_size,
                patch_batch_size=int(patch_batch_size),
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_time_ms = (perf_counter() - started) * 1000.0
            record = {
                "method": method_name,
                "dataset": "Kodak24",
                "image": image_path.name,
                "snr": int(snr),
                "psnr": float(calculate_psnr(recon, target)),
                "ssim": float(calculate_ssim(recon, target)),
                "lpips": float(lpips_eval(recon, target)),
                "ber": float("nan"),
                "ser": float("nan"),
                "bpp_estimate": float(bpp_estimate),
                "mod_method": mod_method,
                "channel_use": int(channel_use),
                "checkpoint_snr": float(used_train_snr),
                "checkpoint": str(used_checkpoint),
                "img_size": int(img_size),
                "patch_size": int(patch_size),
                "inference_time_ms": float(inference_time_ms),
            }
            records.append(record)
            if save_all_reconstructions or int(snr) in (0, 5, 10, 15):
                _save_tensor_image(recon.squeeze(0), recon_dir / f"{image_path.stem}_{int(snr):02d}dB.png")

    raw_csv = output_dir / "metrics_raw.csv"
    raw_fields = [
        "method",
        "dataset",
        "image",
        "snr",
        "psnr",
        "ssim",
        "lpips",
        "ber",
        "ser",
        "bpp_estimate",
        "mod_method",
        "channel_use",
        "checkpoint_snr",
        "checkpoint",
        "img_size",
        "patch_size",
        "inference_time_ms",
    ]
    with raw_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["snr"] = f"{int(record['snr'])}dB"
            row["ber"] = ""
            row["ser"] = ""
            writer.writerow(row)

    summary_rows = build_summary_rows(records)
    summary_csv = output_dir / "metrics_summary.csv"
    summary_fields = [
        "method",
        "channel",
        "snr",
        "count",
        "mod_method",
        "channel_use",
        "checkpoint_snr",
        "psnr_mean",
        "psnr_std",
        "ssim_mean",
        "ssim_std",
        "lpips_mean",
        "lpips_std",
        "bpp_estimate_mean",
        "bpp_estimate_std",
        "inference_time_ms_mean",
        "inference_time_ms_std",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    manifest = {
        "method": method_name,
        "source_repo": str(JCM_REPO_ROOT),
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "mod_method": mod_method,
        "channel_use": int(channel_use),
        "estimated_source_bpp": bpp_estimate,
        "checkpoint_snr": float(checkpoint_snr),
        "adaptive_checkpoint": bool(adaptive_checkpoint),
        "snr_list": [int(item) for item in snr_list],
        "img_size": int(img_size),
        "patch_size": int(patch_size),
        "image_count": len(image_paths),
        "records": len(records),
        "device": str(device),
        "seed": int(seed),
    }
    manifest_json = output_dir / "manifest.json"
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "output_dir": output_dir,
        "raw_csv": raw_csv,
        "summary_csv": summary_csv,
        "manifest_json": manifest_json,
        "reconstruction_dir": recon_dir,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the official JCM-VAE checkpoints on Kodak24 patches.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=KODAK24_DIR)
    parser.add_argument("--checkpoint-root", type=Path, default=JCM_REPO_ROOT / "checkpoints")
    parser.add_argument("--snr-list", type=int, nargs="+", default=list(range(16)))
    parser.add_argument("--mod-method", type=str, default=DEFAULT_MOD_METHOD)
    parser.add_argument("--channel-use", type=int, default=DEFAULT_CHANNEL_USE)
    parser.add_argument("--checkpoint-snr", type=float, default=DEFAULT_CHECKPOINT_SNR)
    parser.add_argument("--adaptive-checkpoint", action="store_true")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--patch-batch-size", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-all-reconstructions", action="store_true")
    parser.add_argument("--method-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_jcm_vae_official_eval(
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        checkpoint_root=args.checkpoint_root,
        snr_list=args.snr_list,
        mod_method=args.mod_method,
        channel_use=args.channel_use,
        checkpoint_snr=args.checkpoint_snr,
        adaptive_checkpoint=bool(args.adaptive_checkpoint),
        img_size=args.img_size,
        patch_size=args.patch_size,
        patch_batch_size=args.patch_batch_size,
        max_images=args.max_images,
        seed=args.seed,
        save_all_reconstructions=bool(args.save_all_reconstructions),
        method_name=args.method_name,
    )
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()

