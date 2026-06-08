from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from PIL import Image

from paper_ieee_jscc.experiments.baseline_code._paths import KODAK24_DIR, RAW_METRICS_ROOT, WORKSPACE_ROOT
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from paper_ieee_jscc.experiments.baseline_code.runners.paper_jcm_vae_official_eval import (
    JCM_REPO_ROOT,
    _image_paths,
    _nearest_official_snr,
    estimate_source_bpp,
    load_official_jcm_model,
    split_patches,
    stitch_patches,
)


DEFAULT_OUTPUT_DIR = RAW_METRICS_ROOT / "jcm_vae_official_0p25_ber_channel_kodak24_20260603_matched"
DEFAULT_IMG_SIZE = 256
DEFAULT_PATCH_SIZE = 32
DEFAULT_CHANNEL_USE = 128
ACTUAL_MOD_METHOD = "4qam"
BER_MODS = ("bpsk", "4qam", "16qam")


def qfunc(x: float) -> float:
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def ber_proxy_uncoded_esn0(mod_method: str, snr_db: float) -> float:
    gamma_s = 10.0 ** (float(snr_db) / 10.0)
    method = mod_method.lower()
    if method == "bpsk":
        return qfunc(math.sqrt(2.0 * gamma_s))
    if method in {"4qam", "qpsk"}:
        return qfunc(math.sqrt(gamma_s))
    if method == "16qam":
        return 0.75 * qfunc(math.sqrt(0.8 * gamma_s))
    raise ValueError(f"Unsupported BER modulation: {mod_method}")


def ber_formula(mod_method: str) -> str:
    method = mod_method.lower()
    if method == "bpsk":
        return "Q(sqrt(2*gamma_s)), gamma_s=10^(SNR_dB/10)"
    if method in {"4qam", "qpsk"}:
        return "Q(sqrt(gamma_s)), Gray QPSK/4QAM, gamma_s=10^(SNR_dB/10)"
    if method == "16qam":
        return "0.75*Q(sqrt(0.8*gamma_s)), Gray square-16QAM approximation"
    raise ValueError(f"Unsupported BER modulation: {mod_method}")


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


def _ensure_normalize_imported():
    from modules import normalize  # type: ignore

    return normalize


def decode_with_ber_flips(
    model,
    x_minus_one_to_one: torch.Tensor,
    *,
    ber_by_mod: Dict[str, float],
    image_size: int,
    patch_size: int,
    patch_batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    normalize = _ensure_normalize_imported()
    patches = split_patches(x_minus_one_to_one, patch_size)
    outputs: Dict[str, List[torch.Tensor]] = {mod: [] for mod in ber_by_mod}

    with torch.no_grad():
        for start in range(0, patches.shape[0], patch_batch_size):
            batch = patches[start : start + patch_batch_size].to(device)
            x_f = model.encoder(batch).reshape(batch.shape[0], -1)
            logits = model.prob_convs(x_f).reshape(batch.shape[0], -1, model.num_category)
            code = model.reparameterize(logits)
            for mod, ber in ber_by_mod.items():
                if ber <= 0.0:
                    flipped = code
                else:
                    flip_mask = torch.rand_like(code) < float(ber)
                    flipped = torch.where(flip_mask, -code, code)
                _, z_hat = normalize(flipped)
                recon = model.decoder_recon(z_hat)
                outputs[mod].append(recon.detach().cpu())

    recon_by_mod: Dict[str, torch.Tensor] = {}
    for mod, chunks in outputs.items():
        recon_patches = torch.cat(chunks, dim=0).to(device)
        recon = stitch_patches(recon_patches, image_size=image_size, patch_size=patch_size)
        recon_by_mod[mod] = ((recon + 1.0) / 2.0).clamp(0.0, 1.0)
    return recon_by_mod


def build_summary_rows(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["ber_proxy_modulation"]), int(record["snr"]))].append(dict(record))

    rows: List[Dict[str, object]] = []
    for (ber_mod, snr), items in sorted(grouped.items(), key=lambda pair: (pair[0][0], pair[0][1])):
        row: Dict[str, object] = {
            "method": items[0]["method"],
            "dataset": "Kodak24",
            "channel": "bsc_sign_flip_on_jcm_latent",
            "snr": int(snr),
            "count": len(items),
            "actual_model_modulation": ACTUAL_MOD_METHOD.upper(),
            "ber_proxy_modulation": ber_mod,
            "ber_proxy_uncoded_esn0": items[0]["ber_proxy_uncoded_esn0"],
            "ber_proxy_formula": items[0]["ber_proxy_formula"],
            "channel_use": items[0]["channel_use"],
            "checkpoint_snr": items[0]["checkpoint_snr"],
            "bpp_estimate_mean": items[0]["bpp_estimate"],
        }
        for key in ("psnr", "ssim", "lpips", "inference_time_ms"):
            mean_v, std_v = _safe_mean_std(item.get(key) for item in items)
            row[f"{key}_mean"] = mean_v
            row[f"{key}_std"] = std_v
        rows.append(row)
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def write_pivots(output_dir: Path, rows: Sequence[Dict[str, object]]) -> None:
    snrs = sorted({int(row["snr"]) for row in rows})
    mods = ["BPSK", "4QAM", "16QAM"]
    for metric in ("ber_proxy_uncoded_esn0", "psnr_mean", "ssim_mean", "lpips_mean"):
        out_rows: List[Dict[str, object]] = []
        for mod in mods:
            by_snr = {
                int(row["snr"]): row
                for row in rows
                if str(row["ber_proxy_modulation"]).upper() == mod
            }
            out: Dict[str, object] = {"ber_proxy_modulation": mod, "source_bpp_estimate": 0.25}
            for snr in snrs:
                out[f"{snr}dB"] = by_snr[snr][metric]
            out_rows.append(out)
        write_csv(
            output_dir / f"pivot_{metric}.csv",
            out_rows,
            ["ber_proxy_modulation", "source_bpp_estimate"] + [f"{snr}dB" for snr in snrs],
        )


def run_eval(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    checkpoint_root: Path = JCM_REPO_ROOT / "checkpoints",
    snr_list: Optional[Sequence[int]] = None,
    checkpoint_snr: float = 12.0,
    adaptive_checkpoint: bool = True,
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

    bpp_estimate = estimate_source_bpp(DEFAULT_CHANNEL_USE, ACTUAL_MOD_METHOD, patch_size=patch_size)
    if abs(bpp_estimate - 0.25) > 1e-9:
        raise RuntimeError(f"Expected JCM-VAE 4QAM/Trans128 bpp=0.25, got {bpp_estimate}")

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
                mod_method=ACTUAL_MOD_METHOD,
                channel_use=DEFAULT_CHANNEL_USE,
                checkpoint_snr=train_snr,
                checkpoint_root=Path(checkpoint_root),
                device=device,
            )
            model_cache[train_snr] = model
            checkpoint_cache[train_snr] = checkpoint_path
        return model_cache[train_snr], checkpoint_cache[train_snr], train_snr

    if method_name is None:
        method_name = "JCM-VAE official 0.25bpp BER-channel"

    records: List[Dict[str, object]] = []
    for image_path in image_paths:
        target = load_and_preprocess_image(str(image_path), img_size).unsqueeze(0).to(device)
        x_minus_one_to_one = target * 2.0 - 1.0
        for snr in snr_list:
            model, used_checkpoint, used_train_snr = get_model(int(snr))
            ber_by_mod = {mod: ber_proxy_uncoded_esn0(mod, int(snr)) for mod in BER_MODS}
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            recon_by_mod = decode_with_ber_flips(
                model,
                x_minus_one_to_one,
                ber_by_mod=ber_by_mod,
                image_size=img_size,
                patch_size=patch_size,
                patch_batch_size=int(patch_batch_size),
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_time_ms = (perf_counter() - started) * 1000.0
            for ber_mod, recon in recon_by_mod.items():
                record = {
                    "method": method_name,
                    "dataset": "Kodak24",
                    "image": image_path.name,
                    "snr": int(snr),
                    "actual_model_modulation": ACTUAL_MOD_METHOD.upper(),
                    "ber_proxy_modulation": ber_mod.upper(),
                    "ber_proxy_uncoded_esn0": float(ber_by_mod[ber_mod]),
                    "ber_proxy_formula": ber_formula(ber_mod),
                    "psnr": float(calculate_psnr(recon, target)),
                    "ssim": float(calculate_ssim(recon, target)),
                    "lpips": float(lpips_eval(recon, target)),
                    "bpp_estimate": float(bpp_estimate),
                    "channel_use": int(DEFAULT_CHANNEL_USE),
                    "checkpoint_snr": float(used_train_snr),
                    "checkpoint": str(used_checkpoint),
                    "img_size": int(img_size),
                    "patch_size": int(patch_size),
                    "inference_time_ms": float(inference_time_ms),
                }
                records.append(record)
                if save_all_reconstructions or int(snr) in (0, 5, 10, 15):
                    _save_tensor_image(
                        recon.squeeze(0),
                        recon_dir / f"{image_path.stem}_{ber_mod}_{int(snr):02d}dB.png",
                    )

    raw_fields = [
        "method",
        "dataset",
        "image",
        "snr",
        "actual_model_modulation",
        "ber_proxy_modulation",
        "ber_proxy_uncoded_esn0",
        "ber_proxy_formula",
        "psnr",
        "ssim",
        "lpips",
        "bpp_estimate",
        "channel_use",
        "checkpoint_snr",
        "checkpoint",
        "img_size",
        "patch_size",
        "inference_time_ms",
    ]
    raw_csv = output_dir / "metrics_raw.csv"
    write_csv(raw_csv, records, raw_fields)

    summary_rows = build_summary_rows(records)
    summary_fields = [
        "method",
        "dataset",
        "channel",
        "snr",
        "count",
        "actual_model_modulation",
        "ber_proxy_modulation",
        "ber_proxy_uncoded_esn0",
        "ber_proxy_formula",
        "channel_use",
        "checkpoint_snr",
        "bpp_estimate_mean",
        "psnr_mean",
        "psnr_std",
        "ssim_mean",
        "ssim_std",
        "lpips_mean",
        "lpips_std",
        "inference_time_ms_mean",
        "inference_time_ms_std",
    ]
    summary_csv = output_dir / "metrics_summary.csv"
    write_csv(summary_csv, summary_rows, summary_fields)
    write_pivots(output_dir, summary_rows)

    selected_rows = [row for row in summary_rows if int(row["snr"]) in {0, 5, 10, 15}]
    write_csv(output_dir / "selected_snr_0_5_10_15.csv", selected_rows, summary_fields)

    manifest = {
        "method": method_name,
        "actual_model": "JCM-VAE official 4QAM/Trans128",
        "source_repo": str(JCM_REPO_ROOT),
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "actual_mod_method": ACTUAL_MOD_METHOD,
        "ber_proxy_modulations": [mod.upper() for mod in BER_MODS],
        "channel_error_model": "independent sign flip on each official 4QAM latent coordinate",
        "channel_use": int(DEFAULT_CHANNEL_USE),
        "estimated_source_bpp": float(bpp_estimate),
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

    readme = """# JCM-VAE Official 0.25bpp BER-Channel Evaluation

Actual model:
- Official JCM-VAE 4QAM/Trans128 checkpoint only.
- Source bpp remains 0.25 for all rows.

Channel proxy:
- Instead of changing the model bpp, each +-1 latent coordinate is independently sign-flipped with probability equal to the requested modulation's uncoded AWGN BER proxy.
- This makes BPSK, 4QAM, and 16QAM produce different reconstructions while keeping the same official 0.25bpp encoder/decoder.

BER formulas use SNR as Es/N0:
- BPSK: Q(sqrt(2*gamma_s))
- 4QAM/QPSK: Q(sqrt(gamma_s))
- 16QAM: 0.75*Q(sqrt(0.8*gamma_s))
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    return {
        "output_dir": output_dir,
        "raw_csv": raw_csv,
        "summary_csv": summary_csv,
        "manifest_json": manifest_json,
        "reconstruction_dir": recon_dir,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate official JCM-VAE 0.25bpp with BER-proxy sign flips.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=KODAK24_DIR)
    parser.add_argument("--checkpoint-root", type=Path, default=JCM_REPO_ROOT / "checkpoints")
    parser.add_argument("--snr-list", type=int, nargs="+", default=list(range(16)))
    parser.add_argument("--checkpoint-snr", type=float, default=12.0)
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
    outputs = run_eval(
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        checkpoint_root=args.checkpoint_root,
        snr_list=args.snr_list,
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

