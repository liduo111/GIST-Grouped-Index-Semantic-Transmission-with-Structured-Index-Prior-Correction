import csv
import json
import math
import sys
from argparse import ArgumentParser
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Sequence

from paper_ieee_jscc.experiments.baseline_code._paths import (
    KODAK24_DIR,
    RAW_METRICS_ROOT,
    WORKSPACE_ROOT,
    dense_snr_list,
)
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


WITT_REPO_ROOT = WORKSPACE_ROOT / "_external" / "WITT"
DEFAULT_WITT_CHECKPOINT = (
    WORKSPACE_ROOT
    / "_external"
    / "WITT_pretrained_try2"
    / "awgn"
    / "DIV2K"
    / "WITT_AWGN_DIV2K_random_snr_psnr_C96.model"
)
DEFAULT_WITT_OUTPUT_DIR = RAW_METRICS_ROOT / "witt_kodak24_20260329_dense"
DEFAULT_WITT_CLEAN_PROMPT_SNR = 13
DEFAULT_WITT_IMG_SIZE = 256
DEFAULT_WITT_C = 96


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


def _image_paths(dataset_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        paths.extend(dataset_dir.glob(pattern))
    return sorted(paths)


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


def build_witt_args(snr_values: Sequence[int], c: int = DEFAULT_WITT_C) -> Namespace:
    return Namespace(
        training=False,
        trainset="DIV2K",
        testset="kodak",
        distortion_metric="MSE",
        model="WITT",
        channel_type="awgn",
        C=int(c),
        multiple_snr=",".join(str(int(item)) for item in snr_values),
    )


def build_witt_config(args: Namespace, img_size: int = DEFAULT_WITT_IMG_SIZE):
    import torch
    import torch.nn as nn

    class Config:
        pass

    cfg = Config()
    cfg.seed = 1024
    cfg.pass_channel = True
    cfg.CUDA = torch.cuda.is_available()
    cfg.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg.norm = False
    cfg.logger = None
    cfg.image_dims = (3, int(img_size), int(img_size))
    cfg.batch_size = 1
    cfg.downsample = 4
    cfg.encoder_kwargs = dict(
        img_size=(cfg.image_dims[1], cfg.image_dims[2]),
        patch_size=2,
        in_chans=3,
        embed_dims=[128, 192, 256, 320],
        depths=[2, 2, 6, 2],
        num_heads=[4, 6, 8, 10],
        C=args.C,
        window_size=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
    )
    cfg.decoder_kwargs = dict(
        img_size=(cfg.image_dims[1], cfg.image_dims[2]),
        embed_dims=[320, 256, 192, 128],
        depths=[2, 6, 2, 2],
        num_heads=[10, 8, 6, 4],
        C=args.C,
        window_size=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
    )
    return cfg


def build_witt_summary_rows(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["channel"]), record["snr"])].append(dict(record))

    summary_rows: List[Dict[str, object]] = []
    for (channel, snr), items in sorted(
        grouped.items(),
        key=lambda pair: (pair[0][0], 1e9 if pair[0][1] is None else float(pair[0][1])),
    ):
        row: Dict[str, object] = {"channel": channel, "snr": snr, "count": len(items)}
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
            "cbr",
            "channel_uses_per_pixel",
            "effective_bpp_proxy",
            "inference_time_ms",
        ):
            mean_v, std_v = _safe_mean_std(item.get(key) for item in items)
            row[f"{key}_mean"] = mean_v
            row[f"{key}_std"] = std_v
        summary_rows.append(row)
    return summary_rows


def _ensure_witt_repo_on_syspath() -> None:
    repo = str(WITT_REPO_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)


def _infer_c_from_checkpoint(checkpoint_path: Path) -> int:
    import re

    match = re.search(r"_C(\d+)(?:\.|_|$)", Path(checkpoint_path).name)
    if match:
        return int(match.group(1))
    return DEFAULT_WITT_C


def _load_witt_model(checkpoint_path: Path, snr_values: Sequence[int], img_size: int, c: int):
    import torch

    _ensure_witt_repo_on_syspath()
    from net.network import WITT

    args = build_witt_args([int(item) for item in snr_values], c=int(c))
    cfg = build_witt_config(args, img_size=img_size)
    model = WITT(args, cfg)
    state_dict = torch.load(str(checkpoint_path), map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model = model.to(cfg.device)
    model.eval()
    return model, args, cfg


def run_witt_dense_eval(
    output_dir: Path = DEFAULT_WITT_OUTPUT_DIR,
    dataset_dir: Path = KODAK24_DIR,
    checkpoint_path: Path = DEFAULT_WITT_CHECKPOINT,
    snr_list: Optional[Sequence[Optional[int]]] = None,
    clean_prompt_snr: int = DEFAULT_WITT_CLEAN_PROMPT_SNR,
    img_size: int = DEFAULT_WITT_IMG_SIZE,
    c: Optional[int] = None,
    save_all_reconstructions: bool = False,
) -> Dict[str, Path]:
    import torch

    from gdun_visualize_16x16 import (
        LPIPSEvaluator,
        calculate_psnr,
        calculate_ssim,
        load_and_preprocess_image,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = output_dir / "reconstructions"
    recon_dir.mkdir(parents=True, exist_ok=True)

    if snr_list is None:
        snr_list = dense_snr_list()
    dense_only = [int(item) for item in snr_list if item is not None]
    if not dense_only:
        dense_only = list(range(16))

    c_value = int(_infer_c_from_checkpoint(checkpoint_path) if c is None else c)
    model, args, cfg = _load_witt_model(
        checkpoint_path=Path(checkpoint_path),
        snr_values=dense_only,
        img_size=img_size,
        c=c_value,
    )
    device = cfg.device
    lpips_eval = LPIPSEvaluator(device)

    dataset_dir = Path(dataset_dir)
    image_paths = _image_paths(dataset_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_dir}")

    records: List[Dict[str, object]] = []
    original_pass_channel = bool(model.pass_channel)
    for image_path in image_paths:
        img = load_and_preprocess_image(str(image_path), img_size)
        img_batch = img.unsqueeze(0).to(device)
        for snr in snr_list:
            prompt_snr = int(clean_prompt_snr if snr is None else snr)
            model.pass_channel = bool(snr is not None)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            with torch.no_grad():
                recon, cbr, used_snr, mse, loss = model(img_batch, prompt_snr)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_time_ms = (perf_counter() - started) * 1000.0

            recon = recon.clamp(0.0, 1.0)
            cbr_value = float(cbr)
            channel_uses_per_pixel = cbr_value * 3.0
            effective_bpp_proxy = cbr_value * 6.0
            record = {
                "channel": "awgn",
                "image_id": image_path.name,
                "snr": snr,
                "psnr": calculate_psnr(recon, img_batch),
                "ssim": calculate_ssim(recon, img_batch),
                "lpips": lpips_eval(recon, img_batch),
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
                "cbr": cbr_value,
                "channel_uses_per_pixel": channel_uses_per_pixel,
                "effective_bpp_proxy": effective_bpp_proxy,
                "prompt_snr_db": int(prompt_snr),
                "channel_noise_enabled": int(snr is not None),
                "used_snr_db": float(used_snr),
                "mse255": float(mse.detach().item()),
                "loss": float(loss.detach().item()),
                "inference_time_ms": float(inference_time_ms),
            }
            records.append(record)
            if save_all_reconstructions or snr in (None, 0, 5, 10, 15):
                snr_label = "clean" if snr is None else f"{int(snr):02d}dB"
                _save_tensor_image(recon.squeeze(0), recon_dir / f"{image_path.stem}_{snr_label}.png")
    model.pass_channel = original_pass_channel

    raw_csv = output_dir / "metrics_raw.csv"
    with raw_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "dataset",
                "image_id",
                "snr",
                "psnr",
                "ssim",
                "lpips",
                "ber",
                "ser",
                "cbr",
                "channel_uses_per_pixel",
                "effective_bpp_proxy",
                "prompt_snr_db",
                "channel_noise_enabled",
                "used_snr_db",
                "mse255",
                "loss",
                "inference_time_ms",
                "checkpoint",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "method": "WITT",
                    "dataset": "Kodak24",
                    "image_id": record["image_id"],
                    "snr": "clean" if record["snr"] is None else f"{int(record['snr'])}dB",
                    "psnr": record["psnr"],
                    "ssim": record["ssim"],
                    "lpips": record["lpips"],
                    "ber": "N/A",
                    "ser": "N/A",
                    "cbr": record["cbr"],
                    "channel_uses_per_pixel": record["channel_uses_per_pixel"],
                    "effective_bpp_proxy": record["effective_bpp_proxy"],
                    "prompt_snr_db": record["prompt_snr_db"],
                    "channel_noise_enabled": record["channel_noise_enabled"],
                    "used_snr_db": record["used_snr_db"],
                    "mse255": record["mse255"],
                    "loss": record["loss"],
                    "inference_time_ms": record["inference_time_ms"],
                    "checkpoint": str(checkpoint_path),
                }
            )

    summary_rows = build_witt_summary_rows(records)
    summary_csv = output_dir / "metrics_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "channel",
                "snr",
                "count",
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
                "cbr_mean",
                "cbr_std",
                "channel_uses_per_pixel_mean",
                "channel_uses_per_pixel_std",
                "effective_bpp_proxy_mean",
                "effective_bpp_proxy_std",
                "inference_time_ms_mean",
                "inference_time_ms_std",
                "checkpoint",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            out_row = dict(row)
            if out_row["snr"] is None:
                out_row["snr"] = ""
            out_row["checkpoint"] = str(checkpoint_path)
            writer.writerow(out_row)

    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "checkpoint_path": str(checkpoint_path),
                "snr_list": list(snr_list),
                "clean_prompt_snr": int(clean_prompt_snr),
                "img_size": int(img_size),
                "C": int(c_value),
                "repo_root": str(WITT_REPO_ROOT),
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


def _parse_snr_list(raw: str, include_clean: bool) -> List[Optional[int]]:
    values: List[Optional[int]] = []
    for part in str(raw).split(","):
        text = part.strip().lower()
        if not text:
            continue
        if text == "clean":
            values.append(None)
        else:
            values.append(int(text.replace("db", "")))
    if include_clean and None not in values:
        values.append(None)
    return values


def _build_arg_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Evaluate official WITT checkpoint on Kodak24 dense SNR sweep.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_WITT_OUTPUT_DIR)
    parser.add_argument("--dataset_dir", type=Path, default=KODAK24_DIR)
    parser.add_argument("--checkpoint_path", type=Path, default=DEFAULT_WITT_CHECKPOINT)
    parser.add_argument("--snr_list", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    parser.add_argument("--include_clean", action="store_true")
    parser.add_argument("--clean_prompt_snr", type=int, default=DEFAULT_WITT_CLEAN_PROMPT_SNR)
    parser.add_argument("--img_size", type=int, default=DEFAULT_WITT_IMG_SIZE)
    parser.add_argument("--c", type=int, default=None)
    parser.add_argument("--save_all_reconstructions", action="store_true")
    return parser


if __name__ == "__main__":
    cli_args = _build_arg_parser().parse_args()
    outputs = run_witt_dense_eval(
        output_dir=cli_args.output_dir,
        dataset_dir=cli_args.dataset_dir,
        checkpoint_path=cli_args.checkpoint_path,
        snr_list=_parse_snr_list(cli_args.snr_list, include_clean=bool(cli_args.include_clean)),
        clean_prompt_snr=cli_args.clean_prompt_snr,
        img_size=cli_args.img_size,
        c=cli_args.c,
        save_all_reconstructions=cli_args.save_all_reconstructions,
    )
    for key, path in outputs.items():
        print(f"[paper_witt_dense_eval] {key}={path}")

