import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from paper_ieee_jscc.experiments.baseline_code._paths import KODAK24_DIR, RAW_METRICS_ROOT, WORKSPACE_ROOT
COMPRESSAI_NOEXT_ROOT = WORKSPACE_ROOT / "_external" / "compressai_noext" / "compressai-1.2.8"
if COMPRESSAI_NOEXT_ROOT.is_dir():
    sys.path.insert(0, str(COMPRESSAI_NOEXT_ROOT))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import torch

from gdun_visualize_16x16 import (
    LPIPSEvaluator,
    _deterministic_unit_uniform_from_tensor,
    _estimate_block_bler_awgn,
    _select_code_rate_practical,
    calculate_psnr,
    calculate_ssim,
    load_and_preprocess_image,
)
from paper_ieee_jscc.experiments.baseline_code.runners.paper_jpeg_ldpc_dense_eval import (
    DEFAULT_IMG_SIZE,
    build_jpeg_ldpc_runtime_config,
    tx_bits_budget_from_bpp,
)


TARGET_BPP = 1.0
TARGET_TX_BITS_BUDGET = tx_bits_budget_from_bpp(DEFAULT_IMG_SIZE, TARGET_BPP)
DEFAULT_OUTPUT_DIR = RAW_METRICS_ROOT / "cheng2020_attn_ldpc_bpp1_kodak24_20260531_dense"


def _format_bpp(value: float) -> str:
    return f"{float(value):g}"


def _parse_code_rates(value: Optional[str]) -> Optional[List[float]]:
    if value is None or not str(value).strip():
        return None
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def _parse_scales(value: Optional[str]) -> Optional[List[float]]:
    if value is None or not str(value).strip():
        return None
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def _parse_vbr_qsteps(value: Optional[str]) -> Optional[List[int]]:
    if value is None or not str(value).strip():
        return None
    return [int(float(item.strip())) for item in str(value).split(",") if item.strip()]


def _normalize_scales(scales: Optional[Sequence[float]]) -> List[float]:
    if scales is None:
        scales = [1.0]
    normalized = sorted({float(item) for item in scales if float(item) > 0.0}, reverse=True)
    return normalized or [1.0]


def _normalize_vbr_qsteps(qsteps: Optional[Sequence[int]]) -> List[int]:
    if qsteps is None:
        qsteps = [32, 28, 24, 20, 18, 16, 14, 12, 10]
    normalized = sorted({int(item) for item in qsteps if int(item) > 0}, reverse=True)
    return normalized or [32, 28, 24, 20, 18, 16, 14, 12, 10]


def _image_paths(dataset_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        paths.extend(dataset_dir.glob(pattern))
    return sorted(paths)


def _safe_mean_std(values: Iterable[object]) -> tuple:
    usable: List[float] = []
    for value in values:
        try:
            number = float(value)
        except Exception:
            continue
        if math.isnan(number):
            continue
        usable.append(number)
    if not usable:
        return float("nan"), float("nan")
    mean = sum(usable) / len(usable)
    var = sum((item - mean) ** 2 for item in usable) / len(usable)
    return mean, math.sqrt(var)


def _save_tensor_image(tensor: torch.Tensor, output_path: Path) -> None:
    from PIL import Image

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


def _estimated_bits_from_likelihoods(likelihoods: Dict[str, torch.Tensor]) -> float:
    total = 0.0
    for likelihood in likelihoods.values():
        total += float(torch.log(likelihood).sum().detach().cpu() / (-math.log(2.0)))
    return total


def _select_ldpc_rate(snr_db: int, tx_bits_budget: int, config: Dict[str, object]) -> tuple:
    block_bits = int(max(128, int(config.get("traditional_baseline_block_bits", 6144))))
    target_bler = float(config.get("traditional_baseline_target_bler", 0.10))
    impl_gap_db = float(config.get("traditional_baseline_impl_gap_db", 2.0))
    code_rates = list(config.get("traditional_baseline_code_rates", [1.0 / 3.0, 1.0 / 2.0]))
    modulation = str(config.get("traditional_baseline_modulation", "bpsk")).lower()
    return _select_code_rate_practical(
        snr_db=snr_db,
        modulation=modulation,
        code_rates=code_rates,
        block_bits=block_bits,
        target_bler=target_bler,
        impl_gap_db=impl_gap_db,
        tx_bits_budget=tx_bits_budget,
        target_frame_success=float(config.get("traditional_baseline_target_frame_success", 0.90)),
    )


def _ldpc_rate_candidates(snr_db: int, config: Dict[str, object]) -> List[tuple]:
    block_bits = int(max(128, int(config.get("traditional_baseline_block_bits", 6144))))
    impl_gap_db = float(config.get("traditional_baseline_impl_gap_db", 2.0))
    modulation = str(config.get("traditional_baseline_modulation", "bpsk")).lower()
    rates = sorted({float(item) for item in config.get("traditional_baseline_code_rates", [1.0 / 3.0, 1.0 / 2.0])})
    rows: List[tuple] = []
    for rate in rates:
        if rate <= 0.0:
            continue
        block_bler = _estimate_block_bler_awgn(
            snr_db=snr_db,
            modulation=modulation,
            code_rate=rate,
            block_bits=block_bits,
            impl_gap_db=impl_gap_db,
        )
        rows.append((float(rate), float(block_bler)))
    return rows


def _frame_success_probability(
    source_bits: int,
    channel_code_rate: float,
    block_bler: float,
    config: Dict[str, object],
) -> tuple:
    block_bits = int(max(128, int(config.get("traditional_baseline_block_bits", 6144))))
    info_bits_per_block = max(1, int(math.floor(float(channel_code_rate) * float(block_bits))))
    n_blocks = int(math.ceil(float(source_bits) / float(info_bits_per_block)))
    frame_success_prob = float(max(0.0, 1.0 - float(block_bler)) ** max(n_blocks, 0))
    frame_success_prob = float(min(1.0, max(0.0, frame_success_prob)))
    return frame_success_prob, n_blocks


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
        quality_mean, _ = _safe_mean_std(item.get("quality") for item in metric_items)
        row["quality"] = int(round(quality_mean)) if not math.isnan(quality_mean) else ""
        row["ldpc_rate"] = rate_mean
        row["avg_coded_bits"] = coded_bits_mean
        row["avg_rate_bpp"] = avg_rate_bpp_mean
        row["frame_success_prob_mean"] = frame_success_prob_mean
        row["frame_success_prob_std"] = frame_success_prob_std
        row["block_bler_mean"] = block_bler_mean
        row["block_bler_std"] = block_bler_std
        row["frame_failed_rate"] = frame_failed_rate
        scale_mean, _ = _safe_mean_std(item.get("scale") for item in metric_items)
        row["scale"] = scale_mean
        rows.append(row)
    return rows


def _load_factory(model_name: str):
    normalized = model_name.strip().lower()
    if normalized == "cheng2020-attn":
        from compressai.zoo import cheng2020_attn

        return {
            "factory": cheng2020_attn,
            "base_method_name": "Cheng2020-attn+LDPC",
            "qualities": [1, 2, 3, 4],
            "is_vbr": False,
        }
    if normalized == "mbt2018-vbr":
        from compressai.zoo.image_vbr import mbt2018_vbr

        return {
            "factory": mbt2018_vbr,
            "base_method_name": "MBT2018-VBR+LDPC",
            "qualities": None,
            "is_vbr": True,
        }
    if normalized == "mbt2018-mean-vbr":
        from compressai.zoo.image_vbr import mbt2018_mean_vbr

        return {
            "factory": mbt2018_mean_vbr,
            "base_method_name": "MBT2018-Mean-VBR+LDPC",
            "qualities": None,
            "is_vbr": True,
        }
    if normalized == "bmshj2018-hyperprior-vbr":
        from compressai.zoo.image_vbr import bmshj2018_hyperprior_vbr

        return {
            "factory": bmshj2018_hyperprior_vbr,
            "base_method_name": "BMSHJ2018-Hyperprior-VBR+LDPC",
            "qualities": None,
            "is_vbr": True,
        }
    raise ValueError(
        f"Unsupported learned LDPC model '{model_name}'. Supported: cheng2020-attn, "
        "mbt2018-vbr, mbt2018-mean-vbr, bmshj2018-hyperprior-vbr."
    )


def run_learned_ldpc_dense_eval(
    model_name: str = "cheng2020-attn",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    snr_list: Optional[Sequence[int]] = None,
    tx_bits_budget: int = TARGET_TX_BITS_BUDGET,
    target_bpp: Optional[float] = None,
    method_name: Optional[str] = None,
    code_rates: Optional[Sequence[float]] = None,
    scales: Optional[Sequence[float]] = None,
    vbr_qsteps: Optional[Sequence[int]] = None,
    img_size: int = DEFAULT_IMG_SIZE,
    num_images: Optional[int] = None,
    save_all_reconstructions: bool = False,
) -> Dict[str, Path]:
    model_info = _load_factory(model_name)
    factory = model_info["factory"]
    base_method_name = str(model_info["base_method_name"])
    is_vbr = bool(model_info["is_vbr"])
    qualities = _normalize_vbr_qsteps(vbr_qsteps) if is_vbr else list(model_info["qualities"])
    if target_bpp is None:
        target_bpp = float(tx_bits_budget) / float(int(img_size) * int(img_size))
    if method_name is None:
        method_name = f"{base_method_name}@{_format_bpp(float(target_bpp))}bpp"
    scales = _normalize_scales(scales)
    if snr_list is None:
        snr_list = list(range(16))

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
    lpips_eval = LPIPSEvaluator(str(device))
    runtime_config = build_jpeg_ldpc_runtime_config(
        codec="bpg",
        tx_bits_budget=tx_bits_budget,
        img_size=img_size,
        code_rates=code_rates,
    )
    runtime_config["traditional_baseline_codec"] = str(model_name)

    images: Dict[str, torch.Tensor] = {}
    for image_path in image_paths:
        images[image_path.name] = load_and_preprocess_image(str(image_path), img_size).unsqueeze(0)

    codec_cache: Dict[str, List[Dict[str, object]]] = {image_path.name: [] for image_path in image_paths}
    pixels = int(img_size) * int(img_size)
    with torch.no_grad():
        if is_vbr:
            model_iter = [("vbr", factory(quality=0, metric="mse", pretrained=True, progress=True).to(device))]
        else:
            model_iter = [
                (int(quality), factory(quality=int(quality), metric="mse", pretrained=True, progress=True).to(device))
                for quality in qualities
            ]
        for quality_marker, model in model_iter:
            print(f"[learned_ldpc] preload model={model_name} quality={quality_marker} device={device}", flush=True)
            model.eval()
            candidate_qualities = qualities if is_vbr else [int(quality_marker)]
            for quality in candidate_qualities:
                for image_index, image_path in enumerate(image_paths, start=1):
                    img_cpu = images[image_path.name]
                    target_img = img_cpu.to(device)
                    for scale in scales:
                        scaled_size = max(16, int(round(float(img_size) * float(scale))))
                        print(
                            f"[learned_ldpc] forward model={model_name} quality={quality} "
                            f"scale={float(scale):.3f} image={image_index}/{len(image_paths)} "
                            f"name={image_path.name}",
                            flush=True,
                        )
                        img = target_img
                        if scaled_size != int(img_size):
                            img = torch.nn.functional.interpolate(
                                target_img,
                                size=(scaled_size, scaled_size),
                                mode="bilinear",
                                align_corners=False,
                            )
                        if is_vbr:
                            inputscale = torch.tensor(1.0 / float(quality), device=device)
                            out = model(img, stage=2, inputscale=inputscale)
                        else:
                            out = model(img)
                        recon = out["x_hat"].clamp(0.0, 1.0)
                        if scaled_size != int(img_size):
                            recon_full = torch.nn.functional.interpolate(
                                recon,
                                size=(int(img_size), int(img_size)),
                                mode="bilinear",
                                align_corners=False,
                            ).clamp(0.0, 1.0)
                        else:
                            recon_full = recon
                        estimated_bits = _estimated_bits_from_likelihoods(out["likelihoods"])
                        codec_cache[image_path.name].append(
                            {
                                "quality": int(quality),
                                "scale": float(scale),
                                "scaled_size": int(scaled_size),
                                "estimated_bits": float(estimated_bits),
                                "estimated_bpp": float(estimated_bits / float(pixels)),
                                "source_psnr": float(calculate_psnr(recon_full, target_img)),
                                "recon": recon_full.detach().cpu(),
                            }
                        )
                        del out, recon, recon_full, img
            del model
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

    records: List[Dict[str, object]] = []
    for image_index, image_path in enumerate(image_paths, start=1):
        print(
            f"[learned_ldpc] channel metrics image={image_index}/{len(image_paths)} "
            f"name={image_path.name}",
            flush=True,
        )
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
            for channel_code_rate, block_bler in _ldpc_rate_candidates(int(snr), runtime_config):
                source_bits_budget = int(max(0, math.floor(float(tx_bits_budget) * float(channel_code_rate))))
                source_bpp_budget = float(source_bits_budget) / float(pixels)
                feasible = [item for item in candidates if float(item["estimated_bpp"]) <= source_bpp_budget]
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

            if chosen is None:
                recon_cpu = torch.zeros_like(img_cpu)
                quality = 0
                scale = 0.0
                estimated_bits = 0.0
                estimated_bpp = 0.0
                channel_code_rate = 0.0
                block_bler = 1.0
                source_bits_budget = 0
                frame_success_prob = 0.0
                n_blocks = 0
                frame_failed = 1
            else:
                quality = int(chosen["quality"])
                scale = float(chosen.get("scale", 1.0))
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
            psnr = calculate_psnr(recon, img_batch)
            ssim = calculate_ssim(recon, img_batch)
            lpips = lpips_eval(recon, img_batch)
            source_bits_record = int(math.ceil(max(0.0, estimated_bits)))
            record = {
                "method": method_name,
                "channel": "awgn",
                "image": image_path.name,
                "snr": int(snr),
                "psnr": float(psnr),
                "ssim": float(ssim),
                "lpips": float(lpips),
                "model": model_name,
                "quality": int(quality),
                "scale": float(scale),
                "ldpc_rate": float(channel_code_rate),
                "source_bits": int(source_bits_record),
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
            records.append(record)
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
        "scale",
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

    summary_rows = _summarize_records(records)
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
        "scale",
        "ldpc_rate",
        "frame_failed_rate",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({key: row[key] for key in summary_fields})

    config_json = output_dir / "run_config.json"
    config_json.write_text(
        json.dumps(
            {
                "method_name": method_name,
                "model_name": model_name,
                "dataset_dir": str(dataset_dir),
                "snr_list": list(snr_list),
                "target_bpp": float(target_bpp),
                "tx_bits_budget": int(tx_bits_budget),
                "img_size": int(img_size),
                "num_images": len(image_paths),
                "qualities_evaluated": qualities,
                "quality_semantics": "VBR quantization step; larger means lower source bpp"
                if is_vbr
                else "CompressAI quality index",
                "scales_evaluated": list(scales),
                "rate_accounting": "source bits estimated from CompressAI likelihoods; rANS bitstream unavailable in local no-extension runtime",
                "ldpc_policy": "joint deterministic MCS/source optimization over all configured LDPC rates",
                "channel_model": "same practical LDPC proxy as paper_jpeg_ldpc_dense_eval, but rate is selected jointly with source candidate",
                "runtime_config": runtime_config,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "raw_csv": raw_csv,
        "summary_csv": summary_csv,
        "reconstructions": recon_dir,
        "config_json": config_json,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate learned image codec + LDPC at fixed bpp on Kodak24.")
    parser.add_argument("--model", default="cheng2020-attn")
    parser.add_argument("--dataset_dir", default=str(KODAK24_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--snrs", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    parser.add_argument("--target_bpp", type=float, default=TARGET_BPP)
    parser.add_argument("--code_rates", default=None)
    parser.add_argument("--scales", default=None)
    parser.add_argument("--vbr_qsteps", default=None)
    parser.add_argument("--num_images", type=int, default=0)
    parser.add_argument("--save_all_reconstructions", action="store_true")
    args = parser.parse_args()
    tx_bits_budget = tx_bits_budget_from_bpp(DEFAULT_IMG_SIZE, float(args.target_bpp))

    outputs = run_learned_ldpc_dense_eval(
        model_name=str(args.model),
        output_dir=Path(args.output_dir),
        dataset_dir=Path(args.dataset_dir),
        snr_list=[int(item.strip()) for item in str(args.snrs).split(",") if item.strip()],
        tx_bits_budget=int(tx_bits_budget),
        target_bpp=float(args.target_bpp),
        code_rates=_parse_code_rates(args.code_rates),
        scales=_parse_scales(args.scales),
        vbr_qsteps=_parse_vbr_qsteps(args.vbr_qsteps),
        num_images=int(args.num_images) if int(args.num_images) > 0 else None,
        save_all_reconstructions=bool(args.save_all_reconstructions),
    )
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()

