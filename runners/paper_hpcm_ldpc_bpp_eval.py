import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from paper_ieee_jscc.experiments.baseline_code._paths import KODAK24_DIR, RAW_METRICS_ROOT, WORKSPACE_ROOT
HPCM_ROOT = Path.home() / ".cache" / "hpcm" / "LIC-HPCM"
if HPCM_ROOT.is_dir() and str(HPCM_ROOT) not in sys.path:
    sys.path.insert(0, str(HPCM_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import torch

from gdun_visualize_16x16 import (
    LPIPSEvaluator,
    _deterministic_unit_uniform_from_tensor,
    calculate_psnr,
    calculate_ssim,
    load_and_preprocess_image,
)
from paper_ieee_jscc.experiments.baseline_code.runners.paper_jpeg_ldpc_dense_eval import (
    DEFAULT_IMG_SIZE,
    build_jpeg_ldpc_runtime_config,
    tx_bits_budget_from_bpp,
)
from paper_ieee_jscc.experiments.baseline_code.runners.paper_learned_ldpc_bpp1_eval import (
    _estimated_bits_from_likelihoods,
    _format_bpp,
    _frame_success_probability,
    _image_paths,
    _ldpc_rate_candidates,
    _safe_mean_std,
    _save_tensor_image,
)


TARGET_BPP = 0.25
TARGET_TX_BITS_BUDGET = tx_bits_budget_from_bpp(DEFAULT_IMG_SIZE, TARGET_BPP)
DEFAULT_OUTPUT_DIR = RAW_METRICS_ROOT / "hpcm_large_ldpc_bpp025_kodak24_20260601_dense"
DEFAULT_CKPT_DIR = Path.home() / ".cache" / "hpcm" / "checkpoints"
DEFAULT_HPCM_CHECKPOINTS = [
    ("lambda=0.0018", DEFAULT_CKPT_DIR / "hpcm_large_mse_lambda_0p0018.pth.tar"),
    ("lambda=0.0035", DEFAULT_CKPT_DIR / "hpcm_large_mse_lambda_0p0035.pth.tar"),
]


def _parse_code_rates(value: Optional[str]) -> Optional[List[float]]:
    if value is None or not str(value).strip():
        return None
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def _quality_summary(items: Sequence[Dict[str, object]]) -> str:
    values = [str(item.get("quality", "")) for item in items if str(item.get("quality", ""))]
    if not values:
        return ""
    return Counter(values).most_common(1)[0][0]


def _summarize_records(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["channel"]), record["snr"])].append(dict(record))

    rows: List[Dict[str, object]] = []
    for (channel, snr), items in sorted(grouped.items(), key=lambda pair: (pair[0][0], float(pair[0][1]))):
        success_items = [item for item in items if int(item.get("frame_failed", 0)) == 0]
        metric_items = items
        row: Dict[str, object] = {
            "channel": channel,
            "snr": snr,
            "count": len(metric_items),
            "total_count": len(items),
            "success_count": len(success_items),
        }
        for key in ("psnr", "ssim", "lpips", "estimated_source_bpp", "source_bits"):
            mean_v, std_v = _safe_mean_std(item.get(key) for item in metric_items)
            row[f"{key}_mean"] = mean_v
            row[f"{key}_std"] = std_v
        rate_mean, _ = _safe_mean_std(item.get("ldpc_rate") for item in metric_items)
        coded_bits_mean, _ = _safe_mean_std(item.get("coded_bits") for item in metric_items)
        avg_rate_bpp_mean, _ = _safe_mean_std(item.get("avg_rate_bpp") for item in metric_items)
        frame_success_prob_mean, frame_success_prob_std = _safe_mean_std(
            item.get("frame_success_prob") for item in metric_items
        )
        block_bler_mean, block_bler_std = _safe_mean_std(item.get("block_bler") for item in metric_items)
        frame_failed_rate, _ = _safe_mean_std(item.get("frame_failed") for item in items)
        row["quality"] = _quality_summary(metric_items)
        row["ldpc_rate"] = rate_mean
        row["avg_coded_bits"] = coded_bits_mean
        row["avg_rate_bpp"] = avg_rate_bpp_mean
        row["frame_success_prob_mean"] = frame_success_prob_mean
        row["frame_success_prob_std"] = frame_success_prob_std
        row["block_bler_mean"] = block_bler_mean
        row["block_bler_std"] = block_bler_std
        row["frame_failed_rate"] = frame_failed_rate
        rows.append(row)
    return rows


def _load_hpcm_model(checkpoint_path: Path, device: torch.device):
    from src.models.HPCM_Large import HPCM

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model = HPCM()
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def run_hpcm_ldpc_dense_eval(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    snr_list: Optional[Sequence[int]] = None,
    tx_bits_budget: int = TARGET_TX_BITS_BUDGET,
    target_bpp: Optional[float] = None,
    method_name: Optional[str] = None,
    code_rates: Optional[Sequence[float]] = None,
    img_size: int = DEFAULT_IMG_SIZE,
    num_images: Optional[int] = None,
    save_all_reconstructions: bool = False,
) -> Dict[str, Path]:
    if snr_list is None:
        snr_list = list(range(16))
    if target_bpp is None:
        target_bpp = float(tx_bits_budget) / float(int(img_size) * int(img_size))
    if method_name is None:
        method_name = f"HPCM-Large+LDPC@{_format_bpp(float(target_bpp))}bpp"

    if not HPCM_ROOT.is_dir():
        raise FileNotFoundError(f"Missing HPCM repo at {HPCM_ROOT}")
    missing = [str(path) for _, path in DEFAULT_HPCM_CHECKPOINTS if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing HPCM checkpoints: " + "; ".join(missing))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = output_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(dataset_dir)
    image_paths = _image_paths(dataset_dir)
    if num_images is not None and int(num_images) > 0:
        image_paths = image_paths[: int(num_images)]
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("HPCM official model initializes CUDA parameters; CUDA is required for this local run.")

    lpips_eval = LPIPSEvaluator(str(device))
    runtime_config = build_jpeg_ldpc_runtime_config(
        codec="hpcm-large",
        tx_bits_budget=tx_bits_budget,
        img_size=img_size,
        code_rates=code_rates,
    )
    runtime_config["traditional_baseline_codec"] = "hpcm-large"

    images: Dict[str, torch.Tensor] = {
        image_path.name: load_and_preprocess_image(str(image_path), img_size).unsqueeze(0)
        for image_path in image_paths
    }

    pixels = int(img_size) * int(img_size)
    codec_cache: Dict[str, List[Dict[str, object]]] = {image_path.name: [] for image_path in image_paths}
    with torch.no_grad():
        for label, checkpoint_path in DEFAULT_HPCM_CHECKPOINTS:
            print(f"[hpcm_ldpc] preload {label} checkpoint={checkpoint_path} device={device}", flush=True)
            model = _load_hpcm_model(checkpoint_path, device)
            for image_index, image_path in enumerate(image_paths, start=1):
                target_img = images[image_path.name].to(device)
                print(
                    f"[hpcm_ldpc] forward {label} image={image_index}/{len(image_paths)} name={image_path.name}",
                    flush=True,
                )
                out = model(target_img, training=False)
                recon = out["x_hat"].clamp(0.0, 1.0)
                estimated_bits = _estimated_bits_from_likelihoods(out["likelihoods"])
                codec_cache[image_path.name].append(
                    {
                        "quality": label,
                        "estimated_bits": float(estimated_bits),
                        "estimated_bpp": float(estimated_bits / float(pixels)),
                        "source_psnr": float(calculate_psnr(recon, target_img)),
                        "recon": recon.detach().cpu(),
                    }
                )
                del out, recon
            del model
            torch.cuda.empty_cache()

    records: List[Dict[str, object]] = []
    for image_index, image_path in enumerate(image_paths, start=1):
        print(f"[hpcm_ldpc] channel metrics image={image_index}/{len(image_paths)} name={image_path.name}", flush=True)
        img_cpu = images[image_path.name]
        img_batch = img_cpu.to(device)
        candidates = codec_cache[image_path.name]
        outage_u = _deterministic_unit_uniform_from_tensor(img_cpu)
        black_recon_cpu = torch.zeros_like(img_cpu)
        black_psnr = float(calculate_psnr(black_recon_cpu.to(device), img_batch))
        for snr in snr_list:
            chosen = None
            best_score = None
            chosen_rate = 0.0
            chosen_bler = 1.0
            chosen_budget = 0
            chosen_success_prob = 0.0
            chosen_n_blocks = 0
            source_bpp_budget = 0.0
            for channel_code_rate, block_bler in _ldpc_rate_candidates(int(snr), runtime_config):
                source_bits_budget = int(max(0, math.floor(float(tx_bits_budget) * float(channel_code_rate))))
                candidate_source_bpp_budget = float(source_bits_budget) / float(pixels)
                feasible = [item for item in candidates if float(item["estimated_bpp"]) <= candidate_source_bpp_budget]
                for item in feasible:
                    source_bits_used = int(math.ceil(max(1.0, float(item["estimated_bits"]))))
                    frame_success_prob_item, n_blocks_item = _frame_success_probability(
                        source_bits=source_bits_used,
                        channel_code_rate=float(channel_code_rate),
                        block_bler=float(block_bler),
                        config=runtime_config,
                    )
                    success = outage_u <= frame_success_prob_item
                    realized_psnr = float(item.get("source_psnr", black_psnr)) if success else black_psnr
                    score = (
                        realized_psnr,
                        1 if success else 0,
                        float(frame_success_prob_item),
                        float(item.get("source_psnr", -1e9)),
                        float(item["estimated_bpp"]),
                    )
                    if best_score is None or score > best_score:
                        chosen = item
                        best_score = score
                        chosen_rate = float(channel_code_rate)
                        chosen_bler = float(block_bler)
                        chosen_budget = int(source_bits_budget)
                        chosen_success_prob = float(frame_success_prob_item)
                        chosen_n_blocks = int(n_blocks_item)
                        source_bpp_budget = float(candidate_source_bpp_budget)

            if chosen is None:
                recon_cpu = torch.zeros_like(img_cpu)
                quality = "none_under_budget"
                estimated_bits = 0.0
                estimated_bpp = 0.0
                channel_code_rate = 0.0
                block_bler = 1.0
                source_bits_budget = 0
                frame_success_prob = 0.0
                n_blocks = 0
                frame_failed = 1
            else:
                quality = str(chosen["quality"])
                estimated_bits = float(chosen["estimated_bits"])
                estimated_bpp = float(chosen["estimated_bpp"])
                channel_code_rate = float(chosen_rate)
                block_bler = float(chosen_bler)
                source_bits_budget = int(chosen_budget)
                frame_success_prob = float(chosen_success_prob)
                n_blocks = int(chosen_n_blocks)
                recon_cpu = chosen["recon"]
                frame_failed = 0
                if outage_u > frame_success_prob:
                    recon_cpu = torch.zeros_like(img_cpu)
                    frame_failed = 1

            recon = recon_cpu.to(device)
            records.append(
                {
                    "method": method_name,
                    "channel": "awgn",
                    "image": image_path.name,
                    "snr": int(snr),
                    "psnr": float(calculate_psnr(recon, img_batch)),
                    "ssim": float(calculate_ssim(recon, img_batch)),
                    "lpips": float(lpips_eval(recon, img_batch)),
                    "model": "HPCM-Large",
                    "quality": quality,
                    "ldpc_rate": float(channel_code_rate),
                    "source_bits": int(math.ceil(max(0.0, estimated_bits))),
                    "source_bits_budget": int(source_bits_budget),
                    "estimated_source_bpp": float(estimated_bpp),
                    "source_bpp_budget": float(source_bpp_budget),
                    "coded_bits": int(tx_bits_budget),
                    "avg_rate_bpp": float(tx_bits_budget) / float(pixels),
                    "frame_success_prob": float(frame_success_prob),
                    "block_bler": float(block_bler),
                    "n_blocks": int(n_blocks),
                    "frame_failed": int(frame_failed),
                }
            )
            if save_all_reconstructions or int(snr) in (0, 5, 10, 15):
                _save_tensor_image(recon_cpu.squeeze(0), recon_dir / f"{image_path.stem}_{int(snr):02d}dB.png")

    raw_csv = output_dir / "metrics_raw.csv"
    raw_fields = [
        "method",
        "image",
        "snr",
        "psnr",
        "ssim",
        "lpips",
        "model",
        "quality",
        "ldpc_rate",
        "source_bits",
        "source_bits_budget",
        "estimated_source_bpp",
        "source_bpp_budget",
        "coded_bits",
        "avg_rate_bpp",
        "frame_success_prob",
        "block_bler",
        "n_blocks",
        "frame_failed",
    ]
    with raw_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["snr"] = f"{int(row['snr'])}dB"
            writer.writerow({key: row[key] for key in raw_fields})

    summary_csv = output_dir / "metrics_summary.csv"
    summary_fields = [
        "channel",
        "snr",
        "count",
        "total_count",
        "success_count",
        "psnr_mean",
        "psnr_std",
        "ssim_mean",
        "ssim_std",
        "lpips_mean",
        "lpips_std",
        "estimated_source_bpp_mean",
        "estimated_source_bpp_std",
        "source_bits_mean",
        "source_bits_std",
        "avg_rate_bpp",
        "avg_coded_bits",
        "frame_success_prob_mean",
        "frame_success_prob_std",
        "block_bler_mean",
        "block_bler_std",
        "quality",
        "ldpc_rate",
        "frame_failed_rate",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in _summarize_records(records):
            writer.writerow({key: row[key] for key in summary_fields})

    config_json = output_dir / "run_config.json"
    config_json.write_text(
        json.dumps(
            {
                "method_name": method_name,
                "dataset_dir": str(dataset_dir),
                "snr_list": list(snr_list),
                "target_bpp": float(target_bpp),
                "tx_bits_budget": int(tx_bits_budget),
                "img_size": int(img_size),
                "num_images": len(image_paths),
                "hpcm_root": str(HPCM_ROOT),
                "checkpoints": [{"quality": label, "path": str(path)} for label, path in DEFAULT_HPCM_CHECKPOINTS],
                "rate_accounting": "source bits estimated from HPCM likelihoods; official rANS extension is Linux/Python3.8-specific",
                "ldpc_policy": "joint deterministic MCS/source optimization over all configured LDPC rates",
                "channel_model": "same practical LDPC proxy as paper_jpeg_ldpc_dense_eval",
                "runtime_config": runtime_config,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[hpcm_ldpc] wrote raw={raw_csv} summary={summary_csv}", flush=True)
    return {"raw_csv": raw_csv, "summary_csv": summary_csv, "config_json": config_json}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HPCM-Large + LDPC at fixed bpp on Kodak24.")
    parser.add_argument("--dataset_dir", default=str(KODAK24_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--snrs", default=",".join(str(i) for i in range(16)))
    parser.add_argument("--target_bpp", type=float, default=TARGET_BPP)
    parser.add_argument("--code_rates", default=None)
    parser.add_argument("--img_size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--num_images", type=int, default=None)
    parser.add_argument("--save_all_reconstructions", action="store_true")
    args = parser.parse_args()

    target_bits = tx_bits_budget_from_bpp(args.img_size, args.target_bpp)
    snrs = [int(float(item.strip())) for item in str(args.snrs).split(",") if item.strip()]
    run_hpcm_ldpc_dense_eval(
        output_dir=Path(args.output_dir),
        dataset_dir=Path(args.dataset_dir),
        snr_list=snrs,
        tx_bits_budget=target_bits,
        target_bpp=float(args.target_bpp),
        code_rates=_parse_code_rates(args.code_rates),
        img_size=int(args.img_size),
        num_images=args.num_images,
        save_all_reconstructions=bool(args.save_all_reconstructions),
    )


if __name__ == "__main__":
    main()

