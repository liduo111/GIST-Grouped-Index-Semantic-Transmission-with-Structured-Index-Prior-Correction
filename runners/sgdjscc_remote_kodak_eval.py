import csv
import json
import math
import os
import random
import shutil
import string
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision import utils as vutils

SGDJSCC_REPO = Path(os.environ.get("SGDJSCC_REPO", Path.cwd())).resolve()
SGDJSCC_PYDEPS = Path(os.environ.get("SGDJSCC_PYDEPS", SGDJSCC_REPO.parent / "pydeps")).resolve()
if SGDJSCC_PYDEPS.is_dir() and str(SGDJSCC_PYDEPS) not in sys.path:
    sys.path.insert(0, str(SGDJSCC_PYDEPS))
if str(SGDJSCC_REPO) not in sys.path:
    sys.path.insert(0, str(SGDJSCC_REPO))

import inference_one as io
from models.test_advanced_network.autoencoderkl import AutoencoderKL
from models.test_advanced_network.mask_diffusion import MDTv2
from models.test_advanced_network.mask_diffusion_controlnet import MDTv2_ControlNet
from utils.loss_function import LPIPS, PSNR, SSIM
from utils.utils import CropLongSide, image_caption, generate_canny, logger_setup, merge_image_v2, split_image_v2


SNR_LIST = [0, 5, 10, 15]
HYPER_PARAMETER = {
    0: (0.20, 0.25),
    5: (0.20, 0.25),
    10: (0.20, 0.25),
    15: (0.20, 0.25),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ImagePathDataset(Dataset):
    def __init__(self, image_paths: list[Path], transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, 0


def parse_bool_env(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def parse_snr_list(value: str | None) -> list[int]:
    if not value:
        return list(SNR_LIST)
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def required_path_env(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return Path(value).resolve()


def build_config(
    model_root: Path,
    fid_root: Path,
    canny_cr,
    test_num: int,
    use_semantic: bool,
    use_text: bool,
    use_controlnet: bool,
    use_jscc_feature: bool,
    diffusion_step: int,
    guidance_scale: float,
):
    canny_value = "none" if str(canny_cr).lower() == "none" else float(canny_cr)
    return OmegaConf.create(
        {
            "dataset": "kodak",
            "model": {
                "model_root": str(model_root),
                "condition_setting": {
                    "use_semantic": bool(use_semantic),
                    "use_text": bool(use_text),
                    "use_controlnet": bool(use_controlnet),
                    "use_jscc_feature": bool(use_jscc_feature),
                    "use_gt_text": False,
                },
                "diffusion": {
                    "step_style": "continuous",
                    "diffusion_step": int(diffusion_step),
                    "guidance_scale": float(guidance_scale),
                    "controlnet_scale": 0.20,
                    "cfg_method": "pcs_1.0",
                    "server_name": "autodl",
                },
            },
            "transmission": {
                "canny_cr": canny_value,
                "channel": "AWGN",
                "mask_method": os.environ.get("SGDJSCC_MASK_METHOD", "none"),
                "use_gt_csi": False,
            },
            "dataset_config": {
                "dataset_root": "",
                "fid_root": str(fid_root),
                "use_sam_canny": False,
                "batch_size": 1,
                "num_workers": 0,
                "test_num": int(test_num),
            },
        }
    )


def collect_image_paths(image_root: Path) -> list[Path]:
    suffixes = {".png", ".jpg", ".jpeg", ".bmp"}
    direct = [p for p in image_root.iterdir() if p.is_file() and p.suffix.lower() in suffixes]
    if direct:
        return sorted(direct)
    return sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def prepare_dataloader(repo_root: Path, test_num: int, full_view_mode: bool, dataset_root: Path | None) -> DataLoader:
    preprocess_steps = []
    if not full_view_mode:
        preprocess_steps.append(CropLongSide())
    preprocess_steps.extend([transforms.Resize((128, 128)), transforms.ToTensor()])
    trans = transforms.Compose(preprocess_steps)
    if dataset_root is None:
        dataset_test = datasets.ImageFolder(str(repo_root / "assets"), transform=trans)
    else:
        dataset_test = ImagePathDataset(collect_image_paths(dataset_root), transform=trans)
    if len(dataset_test) < test_num:
        raise RuntimeError(f"Expected at least {test_num} images, found {len(dataset_test)}")
    return DataLoader(dataset_test, batch_size=1, shuffle=False, num_workers=0)


def build_original_size_lookup(repo_root: Path, dataset_root: Path | None) -> dict[str, tuple[int, int]]:
    lookup: dict[str, tuple[int, int]] = {}
    if dataset_root is None:
        image_paths = sorted((repo_root / "assets" / "kodak").glob("*.png"))
    else:
        image_paths = collect_image_paths(dataset_root)
    for image_path in sorted(image_paths):
        lookup[image_path.name] = Image.open(image_path).size
    return lookup


def patch_diffusion_scheduler(local_scheduler_dir: Path) -> None:
    from diffusers import DDPMScheduler
    import models.test_advanced_network.diffusion_element_wise as diffusion_element_wise

    if getattr(diffusion_element_wise.DiffusionGenerator, "_local_scheduler_patched", False):
        return

    def _patched_init(self, model, vae, text_embed, device, model_dtype=torch.float32):
        self.model = model
        self.vae = vae
        self.device = device
        self.model_dtype = model_dtype
        self.text_embed = text_embed
        self.scheduler = DDPMScheduler.from_pretrained(str(local_scheduler_dir))
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)

    diffusion_element_wise.DiffusionGenerator.__init__ = _patched_init
    diffusion_element_wise.DiffusionGenerator._local_scheduler_patched = True


def load_pipeline(
    model_root: Path,
    device: torch.device,
    scheduler_root: Path,
    use_text: bool,
    use_controlnet: bool,
    use_canny: bool,
    clip_download_root: Path | None,
):
    model = io.JSCC_model()
    model.to(device)
    model.load_state_dict(torch.load(model_root / "JSCC_model.pth", map_location=device))
    print("loaded_jscc_model", flush=True)

    caption_model = None
    if use_text:
        from transformers import AutoProcessor, Blip2ForConditionalGeneration

        processor = AutoProcessor.from_pretrained("Salesforce/blip2-opt-2.7b-coco", local_files_only=True)
        caption_model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-opt-2.7b-coco",
            torch_dtype=torch.float16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        caption_model.processor = processor
        caption_model.to(device)
        print("loaded_blip2", flush=True)

    canny_net = None
    if use_canny:
        from models.test_advanced_network.muge_model import Mymodel as MugeModel

        canny_net = MugeModel(encoder_weights=None)
        canny_net.load_state_dict(torch.load(model_root / "muge-epoch-19-checkpoint.pth", map_location=device)["state_dict"])
        canny_net.to(device)
        print("loaded_muge", flush=True)

    denoiser = MDTv2(depth=12, hidden_size=512, patch_size=1, num_heads=8)
    denoiser.load_state_dict(torch.load(model_root / "diffusion_backbone.pth", map_location=device)["model_ema"])
    if use_controlnet:
        denoiser = MDTv2_ControlNet(base_model=denoiser, copy_blocks_num=6, hidden_size=512)
        denoiser.load_state_dict(torch.load(model_root / "diffusion_controlnet.pth", map_location=device)["model_ema"])
    denoiser.to(device)
    print("loaded_diffusion", flush=True)

    clip_kwargs = {"device": device}
    if clip_download_root is not None:
        clip_download_root.mkdir(parents=True, exist_ok=True)
        clip_kwargs["download_root"] = str(clip_download_root)
    clip_model, _ = __import__("clip").load("ViT-L/14", **clip_kwargs)
    print("loaded_clip", flush=True)

    ddconfig = {
        "double_z": True,
        "z_channels": 16,
        "resolution": 128,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
    }
    vae = AutoencoderKL(ddconfig, 16)
    vae.load_state_dict(model.vae.state_dict(), False)
    vae.to(device)
    print("loaded_vae", flush=True)

    patch_diffusion_scheduler(local_scheduler_dir=scheduler_root)
    from models.test_advanced_network.diffusion_element_wise import DiffusionGenerator

    sem_pipeline = DiffusionGenerator(denoiser, vae, clip_model, device, torch.float32)
    print("loaded_sem_pipeline", flush=True)
    return model, caption_model, canny_net, sem_pipeline


def patch_channel_repeat(model, repeat: int) -> None:
    repeat = int(repeat)
    if repeat <= 1:
        return
    original_channel = model.channel

    def repeated_channel(encode_features):
        return torch.stack([original_channel(encode_features) for _ in range(repeat)], dim=0).mean(dim=0)

    model.channel = repeated_channel


def evaluate_snr(
    repo_root: Path,
    output_root: Path,
    dataloader: DataLoader,
    config,
    model,
    caption_model,
    canny_net,
    sem_pipeline,
    device: torch.device,
    snr_db: int,
    original_sizes: dict[str, tuple[int, int]],
    save_fullres_images: bool,
):
    model.eval()
    criteria = [("lpips", LPIPS()), ("psnr", PSNR()), ("ssim", SSIM())]
    rows = []
    image_dir = output_root / "image" / f"{snr_db:02d}dB"
    image_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for idx, (origin_img, _) in enumerate(dataloader, start=1):
            h_bar_data, meta = split_image_v2(origin_img)
            h_bar_data = h_bar_data.to(device)
            labels = image_caption(caption_model, h_bar_data, device) if caption_model is not None else [[""] * h_bar_data.shape[0]]
            if canny_net is not None:
                canny_data, canny_uncertainty = generate_canny(h_bar_data, canny_net, device)
                canny_data = canny_data.to(device)
                canny_uncertainty = canny_uncertainty.to(device)
            else:
                canny_data = torch.zeros(h_bar_data.shape[0], 1, h_bar_data.shape[2], h_bar_data.shape[3], device=device)
                canny_uncertainty = torch.zeros_like(canny_data)
            model_output, caption_text = model(
                h_bar_data,
                pipe=sem_pipeline,
                gt_text=labels,
                canny_data=canny_data,
                canny_uncertainty=canny_uncertainty,
                use_semantic=config.model.condition_setting.use_semantic,
                use_controlnet=config.model.condition_setting.use_controlnet,
                use_text=config.model.condition_setting.use_text,
                use_gt_text=config.model.condition_setting.use_gt_text,
                canny_cr=config.transmission.canny_cr,
                use_jscc_feature=config.model.condition_setting.use_jscc_feature,
                use_gt_csi=config.transmission.use_gt_csi,
                controlnet_scale=config.model.diffusion.controlnet_scale,
                mask_method=config.transmission.mask_method,
                diffusion_step=config.model.diffusion.diffusion_step,
                step_style=config.model.diffusion.step_style,
                cfg_method=config.model.diffusion.cfg_method,
                guidance_scale=config.model.diffusion.guidance_scale,
            )
            reconstructed = merge_image_v2(model_output, meta)
            image_path = image_dir / f"kodim{idx:02d}.png"
            vutils.save_image(reconstructed, image_path)

            fullres_path = ""
            if save_fullres_images:
                fullres_dir = output_root / "image_fullres" / f"{snr_db:02d}dB"
                fullres_dir.mkdir(parents=True, exist_ok=True)
                image_name = f"kodim{idx:02d}.png"
                target_size = original_sizes.get(image_name)
                if target_size is None:
                    raise KeyError(f"Missing original size for {image_name}")
                recon_img = Image.open(image_path).convert("RGB")
                if recon_img.size != target_size:
                    recon_img = recon_img.resize(target_size, Image.BICUBIC)
                fullres_path = str(fullres_dir / image_name)
                recon_img.save(fullres_path)

            metric_values = {}
            for name, criterion in criteria:
                metric_values[name] = float(criterion(h_bar_data, model_output).item())

            rows.append(
                {
                    "snr_db": snr_db,
                    "image_index": idx,
                    "image_name": f"kodim{idx:02d}.png",
                    "lpips": metric_values["lpips"],
                    "psnr": metric_values["psnr"],
                    "ssim": metric_values["ssim"],
                    "recon_path": str(image_path),
                    "recon_fullres_path": fullres_path,
                }
            )

    return rows


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    set_seed(2025)

    repo_root = Path(os.environ.get("SGDJSCC_REPO", ".")).resolve()
    output_root = Path(os.environ.get("SGDJSCC_OUTPUT_ROOT", repo_root / "results" / "sgdjscc_bpp025_kodak24_20260601")).resolve()
    model_root = Path(os.environ.get("SGDJSCC_MODEL_ROOT", repo_root / "checkpoint")).resolve()
    fid_root = Path(os.environ.get("SGDJSCC_FID_ROOT", output_root / "fid_temp")).resolve()
    scheduler_root = required_path_env("SGDJSCC_SCHEDULER_ROOT")
    clip_download_root_env = os.environ.get("SGDJSCC_CLIP_ROOT")
    clip_download_root = Path(clip_download_root_env).resolve() if clip_download_root_env else None
    dataset_root_env = os.environ.get("SGDJSCC_DATASET_ROOT")
    dataset_root = Path(dataset_root_env).resolve() if dataset_root_env else None
    test_num = int(os.environ.get("SGDJSCC_TEST_NUM", "24"))
    canny_cr = os.environ.get("SGDJSCC_CANNY_CR", "none")
    use_semantic = parse_bool_env("SGDJSCC_USE_SEMANTIC", "1")
    use_text = parse_bool_env("SGDJSCC_USE_TEXT", "0")
    use_controlnet = parse_bool_env("SGDJSCC_USE_CONTROLNET", "0")
    use_jscc_feature = parse_bool_env("SGDJSCC_USE_JSCC_FEATURE", "1")
    use_canny = use_controlnet or str(canny_cr).lower() != "none"
    diffusion_step = int(os.environ.get("SGDJSCC_DIFFUSION_STEP", "50"))
    guidance_scale = float(os.environ.get("SGDJSCC_GUIDANCE_SCALE", "4.0"))
    snr_list = parse_snr_list(os.environ.get("SGDJSCC_SNR_LIST"))
    full_view_mode = os.environ.get("SGDJSCC_FULL_VIEW_MODE", "0") == "1"
    save_fullres_images = os.environ.get("SGDJSCC_SAVE_FULLRES_IMAGES", "0") == "1"
    channel_repeat = int(os.environ.get("SGDJSCC_CHANNEL_REPEAT", "1"))

    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    fid_root.mkdir(parents=True, exist_ok=True)

    logger = logger_setup(str(output_root / "run.log"))
    config = build_config(
        model_root=model_root,
        fid_root=fid_root,
        canny_cr=canny_cr,
        test_num=test_num,
        use_semantic=use_semantic,
        use_text=use_text,
        use_controlnet=use_controlnet,
        use_jscc_feature=use_jscc_feature,
        diffusion_step=diffusion_step,
        guidance_scale=guidance_scale,
    )
    io.config = config
    io.logger = logger
    io.base_root = str(output_root) + "/"
    io.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = io.device

    dataloader = prepare_dataloader(
        repo_root=repo_root,
        test_num=test_num,
        full_view_mode=full_view_mode,
        dataset_root=dataset_root,
    )
    original_sizes = build_original_size_lookup(repo_root=repo_root, dataset_root=dataset_root)
    model, caption_model, canny_net, sem_pipeline = load_pipeline(
        model_root=model_root,
        device=device,
        scheduler_root=scheduler_root,
        use_text=use_text,
        use_controlnet=use_controlnet,
        use_canny=use_canny,
        clip_download_root=clip_download_root,
    )
    patch_channel_repeat(model, channel_repeat)
    io.caption_model = caption_model
    io.canny_net = canny_net

    raw_rows = []
    summary_rows = []
    for snr_db in snr_list:
        model.snr = snr_db
        controlnet_scale, threshold = HYPER_PARAMETER.get(snr_db, (0.20, 0.25))
        config.model.diffusion.controlnet_scale = float(controlnet_scale)
        config.th = float(threshold)
        logger.info("Running SGDJSCC evaluation at %sdB", snr_db)
        snr_rows = evaluate_snr(
            repo_root=repo_root,
            output_root=output_root,
            dataloader=dataloader,
            config=config,
            model=model,
            caption_model=caption_model,
            canny_net=canny_net,
            sem_pipeline=sem_pipeline,
            device=device,
            snr_db=snr_db,
            original_sizes=original_sizes,
            save_fullres_images=save_fullres_images,
        )
        raw_rows.extend(snr_rows)
        summary_rows.append(
            {
                "snr_db": snr_db,
                "count": len(snr_rows),
                "lpips_mean": float(np.mean([row["lpips"] for row in snr_rows])),
                "psnr_mean": float(np.mean([row["psnr"] for row in snr_rows])),
                "ssim_mean": float(np.mean([row["ssim"] for row in snr_rows])),
                "image_dir": str(output_root / "image" / f"{snr_db:02d}dB"),
            }
        )

    write_csv(
        output_root / "metrics_raw.csv",
        raw_rows,
        ["snr_db", "image_index", "image_name", "lpips", "psnr", "ssim", "recon_path", "recon_fullres_path"],
    )
    write_csv(
        output_root / "metrics_summary.csv",
        summary_rows,
        ["snr_db", "count", "lpips_mean", "psnr_mean", "ssim_mean", "image_dir"],
    )

    metadata = {
        "repo_root": str(repo_root),
        "dataset_root": str(dataset_root) if dataset_root is not None else "",
        "model_root": str(model_root),
        "output_root": str(output_root),
        "fid_root": str(fid_root),
        "scheduler_root": str(scheduler_root),
        "clip_download_root": str(clip_download_root) if clip_download_root is not None else "",
        "snr_list": snr_list,
        "canny_cr": canny_cr,
        "effective_bpp": 0.25,
        "mask_method": config.transmission.mask_method,
        "channel_repeat": channel_repeat,
        "use_semantic": use_semantic,
        "use_text": use_text,
        "use_controlnet": use_controlnet,
        "use_canny": use_canny,
        "use_jscc_feature": use_jscc_feature,
        "diffusion_step": diffusion_step,
        "guidance_scale": guidance_scale,
        "full_view_mode": full_view_mode,
        "save_fullres_images": save_fullres_images,
        "device": str(device),
        "test_num": test_num,
    }
    (output_root / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

