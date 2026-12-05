import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(parent_dir)

import numpy as np
import torch
import torchvision
from tqdm import tqdm
from diffusers import AutoencoderKL, DDIMScheduler
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline
from einops import repeat
from omegaconf import OmegaConf
from PIL import Image
import cv2
from torchvision import transforms
from transformers import CLIPVisionModelWithProjection
import warnings

from configs.prompts.test_cases import TestCasesDict
from src.models.pose_guider import PoseGuider
from src.models.unet_2d_condition import UNet2DConditionModel
from src.models.unet_3d import UNet3DConditionModel
# from src.pipelines.pipeline_parsing2vid_long import Parsing2VideoPipeline
from src.pipelines.pipeline_parsing2vid_long_test import Parsing2VideoPipeline
from src.utils.util import get_fps, read_frames, save_videos_grid, save_videos_grid_cv
from src.models.adapter import VAEAdatper
from FaRL import facer


parsing_name = 'parsing.png'
panc_name = 'parsing_align_no_contour'
test_folder = 'data/videos/test'
output_folder = 'output/test_no_adapter_slide_window'
limit = 100

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default='./configs/inference/inference_stage2.yaml')
    parser.add_argument("--reference_img", default='data/jpgs/Clip+oUWL1Wtn440+P0+C0+F913-1057/00000000.jpg')
    parser.add_argument("--target_video", default='data/videos/Clip+oUWL1Wtn440+P0+C0+F913-1057.mp4')
    parser.add_argument("-W", type=int, default=512)
    parser.add_argument("-H", type=int, default=512)
    parser.add_argument("-L", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=float, default=3.5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--fps", type=int)
    args = parser.parse_args()

    return args

def only_one_face(faces):
    if faces['rects'].size(0) == 1:
        return faces
    max = 0
    max_id = -1
    for i in range(faces['rects'].size(0)):
        x1, y1, x2, y2 = faces['rects'][i]
        # print(x1, y1, x2, y2)
        area = (x2 - x1) * (y2 - y1)
        if area > max:
            max = area
            max_id = i
    for key, value in faces.items():
        faces[key] = value[max_id].unsqueeze(0)

def get_reference_parsing(jpg_path, save_folder, face_detector, face_parser, face_aligner, device):
    print('get reference parsings')

    image = facer.hwc2bchw(facer.read_hwc(jpg_path)).to(device=device)  # image: 1 x 3 x h x w
    with torch.inference_mode():
        faces = face_detector(image)
    if faces['rects'].size(0) == 0:
        raise ValueError(f'{jpg_path} has no face')
    only_one_face(faces)
    with torch.inference_mode():
        parsings = face_parser(image, faces)
        alignments = face_aligner(image, faces)
    seg_logits = parsings['seg']['logits']
    seg_probs = seg_logits.softmax(dim=1)  # nfaces x nclasses x h x w
    n_classes = seg_probs.size(1)
    vis_seg_probs = seg_probs.argmax(dim=1).float()/n_classes*255
    vis_img = vis_seg_probs.sum(0, keepdim=True)
    # save parsing
    parse_img = facer.get_bhw(vis_img)
    pimage = Image.fromarray(parse_img.cpu().numpy())
    pimage.save(os.path.join(save_folder, parsing_name))

def get_target_parsing(jpg_path, idx, save_folder, face_detector, face_parser, face_aligner, device):
    # print(f'get {jpg_path} parsings')

    image = facer.hwc2bchw(facer.read_hwc(jpg_path)).to(device=device)  # image: 1 x 3 x h x w
    with torch.inference_mode():
        faces = face_detector(image)
    if faces['rects'].size(0) == 0:
        warnings.warn(f'{jpg_path} has no face', Warning)
        return
        # raise ValueError(f'{jpg_path} has no face')
    only_one_face(faces)
    with torch.inference_mode():
        parsings = face_parser(image, faces)
        alignments = face_aligner(image, faces)
    seg_logits = parsings['seg']['logits']
    seg_probs = seg_logits.softmax(dim=1)  # nfaces x nclasses x h x w
    n_classes = seg_probs.size(1)
    vis_seg_probs = seg_probs.argmax(dim=1).float()/n_classes*255
    vis_img = vis_seg_probs.sum(0, keepdim=True)
    # save parsing_align_no_contour
    parse_img = facer.get_bhw_no_contour(vis_img)
    img = parse_img
    for pts in alignments['alignment']:
        img = facer.draw_landmarks_only_eyes(img, None, pts.cpu().numpy())
    pimage = Image.fromarray(img)
    os.makedirs(os.path.join(save_folder, panc_name), exist_ok=True)
    pimage.save(os.path.join(save_folder, panc_name, str(idx).zfill(4) + '.png'))

def read_frames(video_path, save_folder, limit=10000000000):
    os.makedirs(save_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    idx = 0
    is_limited = False
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        save_path = os.path.join(save_folder, str(idx).zfill(4) + '.png')
        cv2.imwrite(save_path, frame)
        idx += 1
        if idx >= limit:
            is_limited = True
            break
    cap.release()
    limit_str = f'limited by {limit}' if is_limited else 'full frames'
    print(f'read {idx} frames, {limit_str}')
    return fps

def main():
    args = parse_args()
    config = OmegaConf.load(args.config)

    if config.weight_dtype == "fp16":
        weight_dtype = torch.float16
    else:
        weight_dtype = torch.float32

    vae = AutoencoderKL.from_pretrained(
        config.pretrained_vae_path,
    ).to("cuda", dtype=weight_dtype)

    reference_unet = UNet2DConditionModel.from_pretrained(
        config.pretrained_base_model_path,
        subfolder="unet",
    ).to(dtype=weight_dtype, device="cuda")

    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        config.pretrained_base_model_path,
        config.motion_module_path,
        subfolder="unet",
        unet_additional_kwargs=config.unet_additional_kwargs,
    ).to(dtype=weight_dtype, device="cuda")

    pose_guider = PoseGuider(320, block_out_channels=(16, 32, 96, 256)).to(
        dtype=weight_dtype, device="cuda"
    )

    # 使用 pipeline_parsing2vid_adapter.Parsing2VideoPipeline 时需要 adapter
    adapter = VAEAdatper(config.pretrained_vae_path, weight_dtype).to(
        dtype=weight_dtype, device="cuda"
    )

    image_enc = CLIPVisionModelWithProjection.from_pretrained(
        config.image_encoder_path
    ).to(dtype=weight_dtype, device="cuda")

    sched_kwargs = OmegaConf.to_container(config.noise_scheduler_kwargs)
    scheduler = DDIMScheduler(**sched_kwargs)

    generator = torch.manual_seed(args.seed)

    width, height = args.W, args.H

    # load pretrained weights
    denoising_unet.load_state_dict(
        torch.load(config.denoising_unet_path, map_location="cpu"),
        strict=False,
    )
    reference_unet.load_state_dict(
        torch.load(config.reference_unet_path, map_location="cpu"),
    )
    pose_guider.load_state_dict(
        torch.load(config.pose_guider_path, map_location="cpu"),
    )
    # 使用 pipeline_parsing2vid_adapter.Parsing2VideoPipeline 时需要 adapter
    adapter.load_state_dict(
        torch.load(config.adapter_path, map_location="cpu")
    )

    pipe = Parsing2VideoPipeline(
        vae=vae,
        image_encoder=image_enc,
        reference_unet=reference_unet,
        denoising_unet=denoising_unet,
        pose_guider=pose_guider,
        scheduler=scheduler,
    )
    pipe = pipe.to("cuda", dtype=weight_dtype)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    face_detector = facer.face_detector('retinaface/mobilenet', device=device)
    face_parser = facer.face_parser('farl/lapa/448', device=device) # optional "farl/celebm/448"
    face_aligner = facer.face_aligner('farl/wflw/448', device=device)

    names = sorted(os.listdir(test_folder))
    print(f'{test_folder} has {len(names)} videos, only process {limit} videos')
    names = names[:limit]
    for name_idx, name in enumerate(names):
        if os.path.exists(os.path.join(output_folder, name.split('.')[0])):
            print(f'{name} has been processed, skip')
            continue
        print(f'start process {name}')
        save_dir = os.path.join(output_folder, name.split('.')[0])
        os.makedirs(save_dir, exist_ok=True)
        reference_img_name = sorted(os.listdir(os.path.join('data', 'jpgs', name.split('.')[0])))[0]
        args.reference_img = os.path.join('data', 'jpgs', name.split('.')[0], reference_img_name)
        args.target_video = os.path.join(test_folder, name)
        print(args.reference_img, args.target_video)
        get_reference_parsing(args.reference_img, save_dir, face_detector, face_parser, face_aligner, device)
        fps = read_frames(args.target_video, os.path.join(save_dir, 'pngs'))
        frames = sorted(os.listdir(os.path.join(save_dir, 'pngs')))
        print('get target parsings')
        for idx, frame in enumerate(tqdm(frames)):
            frame_path = os.path.join(save_dir, 'pngs', frame)
            get_target_parsing(frame_path, idx, save_dir, face_detector, face_parser, face_aligner, device)

        # inference
        ref_img_pil = Image.open(args.reference_img)
        ref_pose_pil = Image.open(os.path.join(save_dir, parsing_name))
        tgt_poses_pil = []
        tgt_poses_name = []    # 用来存储姿势图片的名字, 同时也是真实图片的名字, 有些图片可能没有人脸, 所以要记录哪些图片是合法的
        for tgt_pose_img in sorted(os.listdir(os.path.join(save_dir, panc_name))):
            tgt_poses_pil.append(Image.open(os.path.join(save_dir, panc_name, tgt_pose_img)))
            tgt_poses_name.append(tgt_pose_img)
        # 使用 pipeline_parsing2vid_adapter.Parsing2VideoPipeline 时需要 adapter
        video = pipe(
            ref_img_pil,
            ref_pose_pil,
            tgt_poses_pil,
            width,
            height,
            len(tgt_poses_pil),
            args.steps,
            args.cfg,
            generator=generator,
            adapter=adapter
        ).videos

        transform = transforms.Compose([
            transforms.ToTensor()
        ])
        ref_img_tensor = transform(ref_img_pil)
        ref_img_tensor = ref_img_tensor.unsqueeze(1).unsqueeze(0)
        ref_img_tensor = repeat(ref_img_tensor, 'b c f h w -> b c (repeat f) h w', repeat=len(tgt_poses_pil))
        pose_tensor_list = []
        for tgt_pose_pil in tgt_poses_pil:
            pose_tensor_list.append(transform(tgt_pose_pil))
        pose_tensor = torch.stack(pose_tensor_list, dim=0)    # (f, 3, 512, 512)
        pose_tensor = pose_tensor.transpose(0, 1)
        pose_tensor = pose_tensor.unsqueeze(0)
        gt_list = []
        for frame in frames:
            if frame not in tgt_poses_name:
                continue
            gt_img = Image.open(os.path.join(save_dir, 'pngs', frame))
            gt_tensor = transform(gt_img)
            gt_list.append(gt_tensor)
        gt = torch.stack(gt_list, dim=0)
        gt = gt.transpose(0, 1)
        gt = gt.unsqueeze(0)

        print(ref_img_tensor.shape, pose_tensor.shape, video.shape, gt.shape)
        video = torch.cat([ref_img_tensor, gt, video], dim=-1)
        ref_name = 'test'
        pose_name = 'test'
        save_videos_grid_cv(
            video,
            f"{save_dir}/{name}",
            fps=fps if args.fps is None else args.fps,
        )
        print(f'finish {name_idx + 1} / {len(names)}')

if __name__ == "__main__":
    main()
