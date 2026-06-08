import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from paper_ieee_jscc.experiments.baseline_code._paths import (
    KODAK24_DIR,
    RAW_METRICS_ROOT,
    WORKSPACE_ROOT,
    dense_snr_list,
)
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


JPEG_LDPC_TX_BITS_BUDGET = 163840
JPEG_LDPC_BPP1_TX_BITS_BUDGET = 65536
DEFAULT_OUTPUT_DIR = RAW_METRICS_ROOT / "jpeg_ldpc_kodak24_20260329_dense"
DEFAULT_BPG_OUTPUT_DIR = RAW_METRICS_ROOT / "bpg_ldpc_kodak24_20260404_dense_bpp1"
DEFAULT_IMG_SIZE = 256


def tx_bits_budget_from_bpp(img_size: int, target_bpp: float) -> int:
    return int(round(float(img_size) * float(img_size) * float(target_bpp)))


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


def _save_tensor_image(tensor, output_path: Path) -> None:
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


def _image_paths(dataset_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        paths.extend(dataset_dir.glob(pattern))
    return sorted(paths)


def build_jpeg_ldpc_runtime_config(
    codec: str = "jpeg",
    tx_bits_budget: int = JPEG_LDPC_TX_BITS_BUDGET,
    img_size: int = DEFAULT_IMG_SIZE,
    code_rates: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    codec_name = str(codec).strip().lower()
    if codec_name == "bpg":
        quality_min = 0
        quality_max = 51
    else:
        quality_min = 1
        quality_max = 95
    return {
        "img_size": int(img_size),
        "traditional_baseline_codec": codec_name,
        "traditional_baseline_modulation": "bpsk",
        "_traditional_baseline_runtime_modulation": "bpsk",
        "traditional_baseline_mode": "practical_ldpc",
        "traditional_baseline_code_rates": list(code_rates)
        if code_rates is not None
        else [1.0 / 3.0, 1.0 / 2.0, 2.0 / 3.0, 3.0 / 4.0],
        "traditional_baseline_block_bits": 6144,
        "traditional_baseline_target_bler": 0.10,
        "traditional_baseline_target_frame_success": 0.90,
        "traditional_baseline_impl_gap_db": 2.0,
        "traditional_baseline_fail_strategy": "deterministic_hard_black",
        "traditional_baseline_scales": [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25],
        "traditional_baseline_quality_min": quality_min,
        "traditional_baseline_quality_max": quality_max,
        "tx_bits_budget": int(tx_bits_budget),
    }


def build_jpeg_ldpc_summary_rows(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["channel"]), record["snr"])].append(dict(record))

    summary_rows: List[Dict[str, object]] = []
    for (channel, snr), items in sorted(
        grouped.items(),
        key=lambda pair: (pair[0][0], 1e9 if pair[0][1] is None else float(pair[0][1])),
    ):
        success_items = [item for item in items if int(item.get("frame_failed", 0)) == 0]
        metric_items = items
        row: Dict[str, object] = {
            "channel": channel,
            "snr": snr,
            "count": len(metric_items),
            "total_count": len(items),
            "success_count": len(success_items),
        }
        for key in (
            "psnr",
            "ssim",
            "lpips",
            "ber",
            "ser",
            "d_sem",
            "ca_loss",
            "prior_acc",
            "ser_before",
            "ser_after",
            "ser_rel_improve",
            "fix_rate",
            "harm_rate",
            "prior_on",
        ):
            mean_v, std_v = _safe_mean_std(item.get(key) for item in metric_items)
            row[f"{key}_mean"] = mean_v
            row[f"{key}_std"] = std_v
        quality_mean, _ = _safe_mean_std(item.get("jpeg_quality") for item in metric_items)
        rate_mean, _ = _safe_mean_std(item.get("ldpc_rate") for item in metric_items)
        source_bits_mean, _ = _safe_mean_std(item.get("source_bits") for item in metric_items)
        coded_bits_mean, _ = _safe_mean_std(item.get("coded_bits") for item in metric_items)
        avg_rate_bpp_mean, _ = _safe_mean_std(item.get("avg_rate_bpp") for item in metric_items)
        scale_mean, _ = _safe_mean_std(item.get("scale") for item in metric_items)
        frame_success_prob_mean, frame_success_prob_std = _safe_mean_std(
            item.get("frame_success_prob") for item in metric_items
        )
        block_bler_mean, block_bler_std = _safe_mean_std(item.get("block_bler") for item in metric_items)
        frame_failed_rate, _ = _safe_mean_std(item.get("frame_failed") for item in items)
        row["jpeg_quality"] = int(round(quality_mean)) if not math.isnan(quality_mean) else ""
        row["ldpc_rate"] = rate_mean
        row["avg_source_bits"] = source_bits_mean
        row["avg_coded_bits"] = coded_bits_mean
        row["avg_rate_bpp"] = avg_rate_bpp_mean
        row["scale"] = scale_mean
        row["frame_success_prob_mean"] = frame_success_prob_mean
        row["frame_success_prob_std"] = frame_success_prob_std
        row["block_bler_mean"] = block_bler_mean
        row["block_bler_std"] = block_bler_std
        row["frame_failed_rate"] = frame_failed_rate
        summary_rows.append(row)
    return summary_rows


def run_jpeg_ldpc_dense_eval(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    snr_list: Optional[Sequence[Optional[int]]] = None,
    tx_bits_budget: int = JPEG_LDPC_TX_BITS_BUDGET,
    save_all_reconstructions: bool = False,
    codec: str = "jpeg",
    method_name: Optional[str] = None,
    code_rates: Optional[Sequence[float]] = None,
) -> Dict[str, Path]:
    import torch

    from gdun_visualize_16x16 import (
        LPIPSEvaluator,
        calculate_psnr,
        calculate_ssim,
        load_and_preprocess_image,
        run_traditional_5g_baseline,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = output_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    if snr_list is None:
        snr_list = dense_snr_list()

    codec_name = str(codec).strip().lower()
    if method_name is None:
        method_name = "BPG+LDPC" if codec_name == "bpg" else "JPEG+LDPC"

    config = build_jpeg_ldpc_runtime_config(codec=codec_name, tx_bits_budget=tx_bits_budget, code_rates=code_rates)
    dataset_dir = Path(dataset_dir)
    image_paths = _image_paths(dataset_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_eval = LPIPSEvaluator(device)

    records: List[Dict[str, object]] = []
    for image_index, image_path in enumerate(image_paths, start=1):
        print(
            f"[{method_name.lower().replace(' ', '_')}] image={image_index}/{len(image_paths)} "
            f"name={image_path.name} tx_bits={int(tx_bits_budget)}",
            flush=True,
        )
        img = load_and_preprocess_image(str(image_path), int(config["img_size"]))
        img_batch = img.unsqueeze(0).to(device)
        for snr in snr_list:
            recon, meta = run_traditional_5g_baseline(
                img_batch=img_batch,
                snr_db=snr,
                tx_bits_budget=int(tx_bits_budget),
                config=config,
            )
            recon = recon.clamp(0.0, 1.0)
            psnr = calculate_psnr(recon, img_batch)
            ssim = calculate_ssim(recon, img_batch)
            lpips = lpips_eval(recon, img_batch)
            frame_failed = int(bool(torch.count_nonzero(recon).item() == 0))
            records.append(
                {
                    "channel": "awgn",
                    "image": image_path.name,
                    "snr": snr,
                    "psnr": psnr,
                    "ssim": ssim,
                    "lpips": lpips,
                    "ber": float("nan"),
                    "ser": float("nan"),
                    "d_sem": float("nan"),
                    "ca_loss": float("nan"),
                    "prior_acc": float("nan"),
                    "ser_before": float("nan"),
                    "ser_after": float("nan"),
                    "ser_rel_improve": float("nan"),
                    "fix_rate": float("nan"),
                    "harm_rate": float("nan"),
                    "prior_on": float("nan"),
                    "jpeg_quality": int(meta.get("quality", 0)),
                    "codec": codec_name,
                    "ldpc_rate": float(meta.get("channel_code_rate", float("nan"))),
                    "source_bits": int(meta.get("source_bits", 0)),
                    "coded_bits": int(tx_bits_budget),
                    "avg_rate_bpp": float(tx_bits_budget) / float(config["img_size"] * config["img_size"]),
                    "scale": float(meta.get("scale", float("nan"))),
                    "frame_success_prob": float(meta.get("frame_success_prob", float("nan"))),
                    "block_bler": float(meta.get("block_bler", float("nan"))),
                    "frame_failed": frame_failed,
                }
            )
            if save_all_reconstructions or snr in (None, 0, 5, 10, 15):
                snr_label = "clean" if snr is None else f"{int(snr):02d}dB"
                _save_tensor_image(recon.squeeze(0), recon_dir / f"{image_path.stem}_{snr_label}.png")

    raw_csv = output_dir / "metrics_raw.csv"
    with raw_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "image",
                "snr",
                "psnr",
                "ssim",
                "lpips",
                "ber",
                "ser",
                "codec",
                "jpeg_quality",
                "ldpc_rate",
                "source_bits",
                "coded_bits",
                "avg_rate_bpp",
                "scale",
                "frame_success_prob",
                "block_bler",
                "frame_failed",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "method": method_name,
                    "image": record["image"],
                    "snr": "" if record["snr"] is None else f"{int(record['snr'])}dB",
                    "psnr": record["psnr"],
                    "ssim": record["ssim"],
                    "lpips": record["lpips"],
                    "ber": "N/A",
                    "ser": "N/A",
                    "codec": record["codec"],
                    "jpeg_quality": record["jpeg_quality"],
                    "ldpc_rate": record["ldpc_rate"],
                    "source_bits": record["source_bits"],
                    "coded_bits": record["coded_bits"],
                    "avg_rate_bpp": record["avg_rate_bpp"],
                    "scale": record["scale"],
                    "frame_success_prob": record["frame_success_prob"],
                    "block_bler": record["block_bler"],
                    "frame_failed": record["frame_failed"],
                }
            )

    summary_rows = build_jpeg_ldpc_summary_rows(records)
    summary_csv = output_dir / "metrics_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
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
                "ber_mean",
                "ber_std",
                "ser_mean",
                "ser_std",
                "d_sem_mean",
                "d_sem_std",
                "ca_loss_mean",
                "ca_loss_std",
                "prior_acc_mean",
                "prior_acc_std",
                "ser_before_mean",
                "ser_before_std",
                "ser_after_mean",
                "ser_after_std",
                "ser_rel_improve_mean",
                "ser_rel_improve_std",
                "fix_rate_mean",
                "fix_rate_std",
                "harm_rate_mean",
                "harm_rate_std",
                "prior_on_mean",
                "prior_on_std",
                "avg_rate_bpp",
                "avg_source_bits",
                "avg_coded_bits",
                "frame_success_prob_mean",
                "frame_success_prob_std",
                "block_bler_mean",
                "block_bler_std",
                "jpeg_quality",
                "scale",
                "ldpc_rate",
                "frame_failed_rate",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            out_row = dict(row)
            if out_row["snr"] is None:
                out_row["snr"] = ""
            writer.writerow(out_row)

    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "snr_list": list(snr_list),
                "tx_bits_budget": int(tx_bits_budget),
                "codec": codec_name,
                "method_name": method_name,
                "config": config,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "raw_csv": raw_csv,
        "summary_csv": summary_csv,
        "reconstructions": recon_dir,
        "config_json": output_dir / "run_config.json",
    }


def _frame_success_probability(
    source_bits: int,
    channel_code_rate: float,
    block_bler: float,
    block_bits: int,
) -> tuple:
    info_bits_per_block = max(1, int(math.floor(float(channel_code_rate) * float(block_bits))))
    n_blocks = int(math.ceil(float(source_bits) / float(info_bits_per_block)))
    frame_success_prob = float(max(0.0, 1.0 - float(block_bler)) ** max(n_blocks, 0))
    return float(min(1.0, max(0.0, frame_success_prob))), int(n_blocks)


def _prune_source_candidates(candidates: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_bits = sorted(candidates, key=lambda item: (int(item["source_bits"]), -float(item["source_psnr"])))
    best_psnr = -1.0
    kept: List[Dict[str, object]] = []
    for item in by_bits:
        source_psnr = float(item["source_psnr"])
        if source_psnr > best_psnr + 1e-6:
            kept.append(dict(item))
            best_psnr = source_psnr
    return kept


def run_bpg_ldpc_joint_eval(
    output_dir: Path = RAW_METRICS_ROOT / "bpg_ldpc_bpp025_ldpc_opt_kodak24_20260531_dense",
    dataset_dir: Path = KODAK24_DIR,
    snr_list: Optional[Sequence[int]] = None,
    tx_bits_budget: int = tx_bits_budget_from_bpp(DEFAULT_IMG_SIZE, 0.25),
    save_all_reconstructions: bool = False,
    code_rates: Optional[Sequence[float]] = None,
    scales: Optional[Sequence[float]] = None,
    method_name: str = "BPG+LDPC@0.25bpp",
) -> Dict[str, Path]:
    import torch
    from PIL import Image

    from gdun_visualize_16x16 import (
        LPIPSEvaluator,
        _best_bpg_under_budget,
        _decode_bpg_bytes,
        _deterministic_unit_uniform_from_tensor,
        _encode_bpg_bytes,
        _estimate_block_bler_awgn,
        _pil_rgb_to_tensor,
        _sanitize_code_rates,
        _tensor_to_pil_rgb,
        calculate_psnr,
        calculate_ssim,
        load_and_preprocess_image,
    )

    if snr_list is None:
        snr_list = list(range(16))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = output_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    config = build_jpeg_ldpc_runtime_config(
        codec="bpg",
        tx_bits_budget=tx_bits_budget,
        code_rates=code_rates,
        img_size=DEFAULT_IMG_SIZE,
    )
    config["traditional_baseline_scales"] = list(scales) if scales is not None else [1.0]
    rates = _sanitize_code_rates(config.get("traditional_baseline_code_rates", []))
    max_source_bits_budget = int(max(0, math.floor(float(tx_bits_budget) * max(rates))))
    block_bits = int(max(128, int(config.get("traditional_baseline_block_bits", 6144))))
    impl_gap_db = float(config.get("traditional_baseline_impl_gap_db", 2.0))
    modulation = str(config.get("traditional_baseline_modulation", "bpsk")).lower()
    scales = list(config.get("traditional_baseline_scales", [1.0, 0.75, 0.5, 0.25]))
    q_min = int(config.get("traditional_baseline_quality_min", 0))
    q_max = int(config.get("traditional_baseline_quality_max", 51))

    dataset_dir = Path(dataset_dir)
    image_paths = _image_paths(dataset_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_eval = LPIPSEvaluator(device)
    records: List[Dict[str, object]] = []

    for image_index, image_path in enumerate(image_paths, start=1):
        print(
            f"[bpg_ldpc_joint] source cache image={image_index}/{len(image_paths)} "
            f"name={image_path.name} max_source_bits={max_source_bits_budget}",
            flush=True,
        )
        img = load_and_preprocess_image(str(image_path), int(config["img_size"]))
        img_batch_cpu = img.unsqueeze(0)
        img_batch = img_batch_cpu.to(device)
        base = _tensor_to_pil_rgb(img_batch_cpu)
        w0, h0 = base.size

        source_candidates: List[Dict[str, object]] = []
        for scale in scales:
            scale = float(scale)
            if scale <= 0.0:
                continue
            if abs(scale - 1.0) < 1e-9:
                source_pil = base
            else:
                ws = max(8, int(round(w0 * scale)))
                hs = max(8, int(round(h0 * scale)))
                source_pil = base.resize((ws, hs), Image.BICUBIC)
            feasible_at_scale = 0
            first_q, first_data, first_bits = _best_bpg_under_budget(
                source_pil,
                max_source_bits_budget,
                q_min=q_min,
                q_max=q_max,
            )
            if first_data is None or first_q is None:
                print(
                    f"[bpg_ldpc_joint] image={image_index}/{len(image_paths)} "
                    f"scale={scale:.3f} feasible=0",
                    flush=True,
                )
                continue
            for quality in range(int(first_q), q_max + 1):
                if int(quality) == int(first_q):
                    data = first_data
                    source_bits = int(first_bits)
                else:
                    data = _encode_bpg_bytes(source_pil, quality)
                    source_bits = int(len(data) * 8)
                if source_bits > max_source_bits_budget:
                    continue
                rec_pil = _decode_bpg_bytes(data)
                if rec_pil.size != (w0, h0):
                    rec_pil = rec_pil.resize((w0, h0), Image.BICUBIC)
                rec_cpu = _pil_rgb_to_tensor(rec_pil).unsqueeze(0)
                source_candidates.append(
                    {
                        "quality": int(quality),
                        "scale": float(scale),
                        "source_bits": int(source_bits),
                        "source_psnr": float(calculate_psnr(rec_cpu.to(device), img_batch)),
                        "recon": rec_cpu,
                    }
                )
                feasible_at_scale += 1
            print(
                f"[bpg_ldpc_joint] image={image_index}/{len(image_paths)} "
                f"scale={scale:.3f} feasible={feasible_at_scale}",
                flush=True,
            )

        source_candidates = _prune_source_candidates(source_candidates)
        print(
            f"[bpg_ldpc_joint] channel metrics image={image_index}/{len(image_paths)} "
            f"name={image_path.name} candidates={len(source_candidates)}",
            flush=True,
        )
        outage_u = _deterministic_unit_uniform_from_tensor(img_batch_cpu)
        black_recon_cpu = torch.zeros_like(img_batch_cpu)
        black_psnr = float(calculate_psnr(black_recon_cpu.to(device), img_batch))

        for snr in snr_list:
            chosen = None
            best_score = None
            chosen_rate = 0.0
            chosen_bler = 1.0
            chosen_success_prob = 0.0
            chosen_n_blocks = 0
            chosen_budget = 0

            for channel_code_rate in rates:
                block_bler = _estimate_block_bler_awgn(
                    snr_db=int(snr),
                    modulation=modulation,
                    code_rate=float(channel_code_rate),
                    block_bits=block_bits,
                    impl_gap_db=impl_gap_db,
                )
                source_bits_budget = int(max(0, math.floor(float(tx_bits_budget) * float(channel_code_rate))))
                for item in source_candidates:
                    source_bits = int(item["source_bits"])
                    if source_bits > source_bits_budget:
                        continue
                    frame_success_prob, n_blocks = _frame_success_probability(
                        source_bits=source_bits,
                        channel_code_rate=float(channel_code_rate),
                        block_bler=float(block_bler),
                        block_bits=block_bits,
                    )
                    success = outage_u <= frame_success_prob
                    source_psnr = float(item["source_psnr"])
                    realized_psnr = source_psnr if success else black_psnr
                    score = (
                        float(realized_psnr),
                        1 if success else 0,
                        float(frame_success_prob),
                        float(source_psnr),
                        float(source_bits),
                    )
                    if best_score is None or score > best_score:
                        best_score = score
                        chosen = item
                        chosen_rate = float(channel_code_rate)
                        chosen_bler = float(block_bler)
                        chosen_success_prob = float(frame_success_prob)
                        chosen_n_blocks = int(n_blocks)
                        chosen_budget = int(source_bits_budget)

            if chosen is None:
                recon_cpu = black_recon_cpu
                quality = 0
                scale = 0.0
                source_bits = 0
                frame_success_prob = 0.0
                block_bler = 1.0
                channel_code_rate = 0.0
                n_blocks = 0
                frame_failed = 1
            else:
                quality = int(chosen["quality"])
                scale = float(chosen["scale"])
                source_bits = int(chosen["source_bits"])
                frame_success_prob = float(chosen_success_prob)
                block_bler = float(chosen_bler)
                channel_code_rate = float(chosen_rate)
                n_blocks = int(chosen_n_blocks)
                frame_failed = int(outage_u > frame_success_prob)
                recon_cpu = black_recon_cpu if frame_failed else chosen["recon"]

            recon = recon_cpu.to(device).clamp(0.0, 1.0)
            psnr = calculate_psnr(recon, img_batch)
            ssim = calculate_ssim(recon, img_batch)
            lpips = lpips_eval(recon, img_batch)
            records.append(
                {
                    "channel": "awgn",
                    "image": image_path.name,
                    "snr": int(snr),
                    "psnr": float(psnr),
                    "ssim": float(ssim),
                    "lpips": float(lpips),
                    "ber": float("nan"),
                    "ser": float("nan"),
                    "d_sem": float("nan"),
                    "ca_loss": float("nan"),
                    "prior_acc": float("nan"),
                    "ser_before": float("nan"),
                    "ser_after": float("nan"),
                    "ser_rel_improve": float("nan"),
                    "fix_rate": float("nan"),
                    "harm_rate": float("nan"),
                    "prior_on": float("nan"),
                    "jpeg_quality": int(quality),
                    "codec": "bpg",
                    "ldpc_rate": float(channel_code_rate),
                    "source_bits": int(source_bits),
                    "source_bits_budget": int(chosen_budget),
                    "coded_bits": int(tx_bits_budget),
                    "avg_rate_bpp": float(tx_bits_budget) / float(int(config["img_size"]) * int(config["img_size"])),
                    "scale": float(scale),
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
        "ber",
        "ser",
        "codec",
        "jpeg_quality",
        "scale",
        "ldpc_rate",
        "source_bits",
        "source_bits_budget",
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
            writer.writerow(
                {
                    "method": method_name,
                    "image": record["image"],
                    "snr": f"{int(record['snr'])}dB",
                    "psnr": record["psnr"],
                    "ssim": record["ssim"],
                    "lpips": record["lpips"],
                    "ber": "N/A",
                    "ser": "N/A",
                    "codec": record["codec"],
                    "jpeg_quality": record["jpeg_quality"],
                    "scale": record["scale"],
                    "ldpc_rate": record["ldpc_rate"],
                    "source_bits": record["source_bits"],
                    "source_bits_budget": record["source_bits_budget"],
                    "coded_bits": record["coded_bits"],
                    "avg_rate_bpp": record["avg_rate_bpp"],
                    "frame_success_prob": record["frame_success_prob"],
                    "block_bler": record["block_bler"],
                    "n_blocks": record["n_blocks"],
                    "frame_failed": record["frame_failed"],
                }
            )

    summary_rows = build_jpeg_ldpc_summary_rows(records)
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
        "ber_mean",
        "ber_std",
        "ser_mean",
        "ser_std",
        "d_sem_mean",
        "d_sem_std",
        "ca_loss_mean",
        "ca_loss_std",
        "prior_acc_mean",
        "prior_acc_std",
        "ser_before_mean",
        "ser_before_std",
        "ser_after_mean",
        "ser_after_std",
        "ser_rel_improve_mean",
        "ser_rel_improve_std",
        "fix_rate_mean",
        "fix_rate_std",
        "harm_rate_mean",
        "harm_rate_std",
        "prior_on_mean",
        "prior_on_std",
        "avg_rate_bpp",
        "avg_source_bits",
        "avg_coded_bits",
        "frame_success_prob_mean",
        "frame_success_prob_std",
        "block_bler_mean",
        "block_bler_std",
        "jpeg_quality",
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
                "dataset_dir": str(dataset_dir),
                "snr_list": list(snr_list),
                "tx_bits_budget": int(tx_bits_budget),
                "codec": "bpg",
                "method_name": method_name,
                "config": config,
                "ldpc_policy": "joint deterministic MCS/source optimization over all configured LDPC rates and cached BPG candidates",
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


def run_bpg_ldpc_dense_eval(
    output_dir: Path = DEFAULT_BPG_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    snr_list: Optional[Sequence[Optional[int]]] = None,
    tx_bits_budget: int = JPEG_LDPC_BPP1_TX_BITS_BUDGET,
    save_all_reconstructions: bool = False,
    code_rates: Optional[Sequence[float]] = None,
) -> Dict[str, Path]:
    return run_jpeg_ldpc_dense_eval(
        output_dir=output_dir,
        dataset_dir=dataset_dir,
        snr_list=snr_list,
        tx_bits_budget=tx_bits_budget,
        save_all_reconstructions=save_all_reconstructions,
        codec="bpg",
        method_name="BPG+LDPC",
        code_rates=code_rates,
    )


if __name__ == "__main__":
    outputs = run_jpeg_ldpc_dense_eval()
    for key, path in outputs.items():
        print(f"[paper_jpeg_ldpc_dense_eval] {key}={path}")

