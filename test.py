import argparse
import os
import subprocess
import sys
import glob
from os import path as osp

import torch
import numpy as np
import cv2

from models.network_vrt import VRT as net
from utils import utils_video as utils_video
from main_test_vrt import prepare_model_dataset, test_video


def run(cmd):
    print("$ "+" ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True)


def ffprobe_fps(path):
    try:
        # Extract r_frame_rate via ffprobe
        res = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "default=nw=1:nk=1", path
        ], capture_output=True, text=True, check=True)
        rate = res.stdout.strip()
        if "/" in rate:
            num, den = rate.split("/")
            num = float(num)
            den = float(den) if float(den) != 0 else 1.0
            return num/den
        return float(rate)
    except Exception:
        return 30.0


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def build_args(task="008_VRT_videodenoising_DAVIS", sigma=15, tile=(16, 128, 128), tile_overlap=(4, 20, 20)):
    class A: pass
    a = A()
    a.task = task
    a.sigma = int(sigma)
    a.folder_lq = ""
    a.folder_gt = None
    a.tile = list(tile)
    a.tile_overlap = list(tile_overlap)
    a.num_workers = 0
    a.save_result = False
    return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="videoplayback.mp4")
    parser.add_argument("--output", default="results/denoised.mp4")
    parser.add_argument("--workdir", default="work/denoise_run")
    parser.add_argument("--sigma", type=float, default=15.0)
    parser.add_argument("--tile_t", type=int, default=8, help="Temporal tile frames")
    parser.add_argument("--tile_h", type=int, default=128, help="Spatial tile height")
    parser.add_argument("--tile_w", type=int, default=128, help="Spatial tile width")
    parser.add_argument("--tile_overlap_t", type=int, default=2)
    parser.add_argument("--tile_overlap_h", type=int, default=20)
    parser.add_argument("--tile_overlap_w", type=int, default=20)
    parser.add_argument("--fp16", action="store_true", help="Use half precision on CUDA to reduce memory")
    parser.add_argument("--keep_frames", action="store_true")
    parser.add_argument("--verbose_ffmpeg", action="store_true")
    args_cli = parser.parse_args()

    inp = osp.abspath(args_cli.input)
    outp = osp.abspath(args_cli.output)
    workdir = osp.abspath(args_cli.workdir)
    frames_dir = osp.join(workdir, "frames")
    out_frames_dir = osp.join(workdir, "frames_denoised")
    ensure_dir(frames_dir)
    ensure_dir(out_frames_dir)
    ensure_dir(osp.dirname(outp))

    # 1) Extract frames with NVIDIA decoding (if available)
    fps = ffprobe_fps(inp)
    print(f"Detected FPS: {fps:.3f}")
    ffmpeg_log = "verbose" if args_cli.verbose_ffmpeg else "info"
    gpu_extract_cmd = [
        "ffmpeg", "-v", ffmpeg_log,
        "-y",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-i", inp,
        "-vf", "hwdownload,format=rgb24",
        "-fps_mode", "passthrough",
        osp.join(frames_dir, "%08d.png")
    ]
    cpu_extract_cmd = [
        "ffmpeg", "-v", ffmpeg_log,
        "-y",
        "-i", inp,
        "-fps_mode", "passthrough",
        osp.join(frames_dir, "%08d.png")
    ]
    try:
        run(gpu_extract_cmd)
    except subprocess.CalledProcessError:
        print("GPU extraction failed, falling back to CPU extraction...", flush=True)
        run(cpu_extract_cmd)

    # 2) Load model on CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = build_args(
        sigma=args_cli.sigma,
        tile=(args_cli.tile_t, args_cli.tile_h, args_cli.tile_w),
        tile_overlap=(args_cli.tile_overlap_t, args_cli.tile_overlap_h, args_cli.tile_overlap_w),
    )
    model = prepare_model_dataset(a).to(device)
    model.eval()

    # 3) Build input tensor with noise-level channel
    frame_paths = sorted(glob.glob(osp.join(frames_dir, "*.png")))
    assert frame_paths, f"No frames extracted in {frames_dir}"
    print(f"Total frames: {len(frame_paths)}")

    imgs_lq = utils_video.read_img_seq(frame_paths)  # (t,c,h,w), 0..1 float
    t, c, h, w = imgs_lq.shape
    noise_level = torch.ones((t, 1, h, w)) * (args_cli.sigma / 255.0)
    lq = torch.cat([imgs_lq, noise_level], dim=1).unsqueeze(0)  # (1,t,c+1,h,w)
    lq = lq.to(device)

    # 4) Inference with tiling and frame-by-frame progress logs
    with torch.no_grad():
        use_amp = args_cli.fp16 and device.type == "cuda"
        if use_amp:
            from torch.cuda.amp import autocast
            with autocast():
                out = test_video(lq, model, a)  # (1,t,c,h,w)
        else:
            out = test_video(lq, model, a)  # (1,t,c,h,w)

    out = out.squeeze(0).detach().float().cpu().clamp_(0, 1).numpy()  # (t,c,h,w)
    # 5) Save frames and log progress
    for i in range(out.shape[0]):
        img = out[i]
        if img.ndim == 3:
            img = np.transpose(img[[2, 1, 0], :, :], (1, 2, 0))
        img = (img * 255.0).round().astype(np.uint8)
        out_path = osp.join(out_frames_dir, f"{i+1:08d}.png")
        cv2.imwrite(out_path, img)
        print(f"Saved denoised frame {i+1}/{out.shape[0]} -> {out_path}", flush=True)

    # 6) Re-encode with NVIDIA encoder and verbose logs
    encode_cmd = [
        "ffmpeg", "-v", ffmpeg_log,
        "-y",
        "-framerate", f"{fps}",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
        "-i", osp.join(out_frames_dir, "%08d.png"),
        "-c:v", "h264_nvenc", "-preset", "p7", "-profile:v", "high",
        "-pix_fmt", "yuv420p",
        outp
    ]
    run(encode_cmd)

    if not args_cli.keep_frames:
        try:
            for p in glob.glob(osp.join(frames_dir, "*.png")):
                os.remove(p)
            for p in glob.glob(osp.join(out_frames_dir, "*.png")):
                os.remove(p)
        except Exception:
            pass

    print(f"Done. Output: {outp}")


if __name__ == "__main__":
    main()
