'''
get_reference_parsing 要修改, 加上面部区域切割, 现在只是 resize 了, 参考 crop
'''


import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List
import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import matplotlib.pyplot as plt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
print(current_dir, parent_dir)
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
cropped_ref_name = 'reference_cropped.png'
cropped_tgt_name = 'target_cropped'
aligned_folder = 'aligned'
landmark_name = 'landmark'
# Clip+ecZ8IuIHjgE+P1+C0+F80466-80676_Clip+eeVtbMO4bp4+P0+C0+F3788-3970
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default='./configs/inference/inference_stage2.yaml')
    # parser.add_argument("--reference_img", default='images/1127/003.jpg')
    # parser.add_argument("--target_video", default='data/videos/1127/004.mp4')
    # parser.add_argument("--reference_img", default='data/jpgs/A_ID_1_blinks_C_000/00000000.jpg')
    # parser.add_argument("--target_video", default='data/videos/test_large/eyes_C.mp4')
    parser.add_argument("--reference_img", default='data/jpgs/Clip+ctTlUlOBXpo+P0+C1+F550-762/00000000.jpg')
    parser.add_argument("--target_video", default='data/videos/test/Clip+ctTlUlOBXpo+P0+C1+F550-762.mp4')
    # parser.add_argument("--reference_img", default='data/jpgs/Clip+dBPBI71L1lk+P1+C0+F14450-14656/00000057.jpg')
    # parser.add_argument("--target_video", default='data/videos/test/Clip+dBPBI71L1lk+P1+C0+F14450-14656.mp4')
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("-W", type=int, default=512)
    parser.add_argument("-H", type=int, default=512)
    parser.add_argument("-L", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=float, default=3.5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--crop", action='store_true', default=True)
    parser.add_argument("--align", action='store_true', default=False)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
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
    # print(faces['rects'].device)
    if faces['rects'].size(0) == 0:
        warnings.warn(f'{jpg_path} has no face', Warning)
        return None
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
    # save parsing
    parse_img = facer.get_bhw(vis_img)
    pimage = Image.fromarray(parse_img.cpu().numpy()).resize((512, 512))
    pimage.save(os.path.join(save_folder, parsing_name))
    torch.cuda.empty_cache()
    return faces

def get_target_parsing(jpg_path, face_detector, face_parser, face_aligner, save_folder, idx, device, align, detector):
    # get landmark
    image = mp.Image.create_from_file(jpg_path)
    detection_result = detector.detect(image)
    annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
    annotated_image = annotated_image[:, :, ::-1]
    pimage = Image.fromarray(annotated_image)
    landmark_save_folder = os.path.join(save_folder, landmark_name)
    os.makedirs(landmark_save_folder, exist_ok=True)
    pimage.save(os.path.join(landmark_save_folder, str(idx).zfill(4) + '.png'))
    # for align
    if not align:
        return None
    image = facer.hwc2bchw(facer.read_hwc(jpg_path)).to(device=device)  # image: 1 x 3 x h x w
    with torch.inference_mode():
        faces = face_detector(image)
    if faces['rects'].size(0) == 0:
        # warnings.warn(f'{jpg_path} has no face', Warning)
        return None
    only_one_face(faces)
    with torch.inference_mode():
        parsings = face_parser(image, faces)
        alignments = face_aligner(image, faces)
    seg_logits = parsings['seg']['logits']
    seg_probs = seg_logits.softmax(dim=1)  # nfaces x nclasses x h x w
    n_classes = seg_probs.size(1)
    vis_seg_probs = seg_probs.argmax(dim=1).float()/n_classes*255
    vis_img = vis_seg_probs.sum(0, keepdim=True)
    parse_img = facer.get_bhw_no_contour(vis_img)
    img = parse_img
    for pts in alignments['alignment']:
        # 之前的不用 color, 新训练的需要
        # img = facer.draw_landmarks_only_eyes(img, None, pts.cpu().numpy(), color=(105, 105, 105))
        img = facer.draw_landmarks_only_eyes(img, None, pts.cpu().numpy())
    pimage = Image.fromarray(img)
    os.makedirs(os.path.join(save_folder, panc_name), exist_ok=True)
    pimage.save(os.path.join(save_folder, panc_name, str(idx).zfill(4) + '.png'))
    torch.cuda.empty_cache()
    del parsings, alignments
    return faces

def read_frames(video_path, save_folder, limit=10000000000):
    os.makedirs(save_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
    return fps, height, width

def crop(img_path, width=512, height=512):
    img = Image.open(img_path)
    img = img.resize((width, height))
    return img

def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    # annotated_image = np.copy(rgb_image)
    annotated_image = np.zeros_like(rgb_image)


    # Loop through the detected faces to visualize.
    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Draw the face landmarks.
        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
        ])

        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=None,
            landmark_drawing_spec=solutions.drawing_utils.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1),
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_tesselation_style())
    return annotated_image

def align(faces_ref, faces_tgt, frames_tgt, tgt_shape, save_folder, face_detector, face_parser, face_aligner, w=512, h=512, device='cuda'):
    print('align')
    points = faces_ref['points']
    x_coords = points[0, :, 0]
    y_coords = points[0, :, 1]
    min_x_r = int(torch.min(x_coords).item())
    max_x_r = int(torch.max(x_coords).item())
    min_y_r = int(torch.min(y_coords).item())
    max_y_r = int(torch.max(y_coords).item())

    x1_r, y1_r, x2_r, y2_r = [int(v) for v in faces_ref['rects'][0]]
    y1_r, y2_r = [max(min(v, h-1), 0) for v in [y1_r, y2_r]]
    x1_r, x2_r = [max(min(v, w-1), 0) for v in [x1_r, x2_r]]

    max_w = 0
    max_h = 0
    sum_w = 0
    sum_h = 0
    x1_t, y1_t, x2_t, y2_t = -1, -1, -1, -1
    num = 0
    for i in range(len(faces_tgt)):
        faces = faces_tgt[i]
        if faces['scores'].item() < 0.95:
            continue
        points = faces['points']
        x_coords = points[0, :, 0]
        y_coords = points[0, :, 1]
        min_x_t = int(torch.min(x_coords).item())
        max_x_t = int(torch.max(x_coords).item())
        min_y_t = int(torch.min(y_coords).item())
        max_y_t = int(torch.max(y_coords).item())
        max_w = max(max_w, max_x_t - min_x_t)
        max_h = max(max_h, max_y_t - min_y_t)
        sum_w += max_x_t - min_x_t
        sum_h += max_y_t - min_y_t
        num += 1

        x1, y1, x2, y2 = [int(v) for v in faces['rects'][0]]
        y1, y2 = [max(min(v, tgt_shape[0]-1), 0) for v in [y1, y2]]
        x1, x2 = [max(min(v, tgt_shape[1]-1), 0) for v in [x1, x2]]
        x1_t = x1 if x1_t == -1 else min(x1_t, x1)
        y1_t = y1 if y1_t == -1 else min(y1_t, y1)
        x2_t = x2 if x2_t == -1 else max(x2_t, x2)
        y2_t = y1 if y2_t == -1 else max(y2_t, y2)

    avg_w_t = sum_w / num
    avt_h_t = sum_h / num
    scale = min((max_x_r - min_x_r) / avg_w_t, (max_y_r - min_y_r) / avt_h_t)
    center_x = int(x1_r + x2_r) / 2
    center_y = int(y1_r + y2_r) / 2
    # center_x = int((x1_t + x2_t) / 2)
    # center_y = int((y1_t + y2_t) / 2)
    print(x1_t, y1_t, x2_t, y2_t)
    print(scale)

    save_aligned_folder = os.path.join(save_folder, aligned_folder)
    os.makedirs(save_aligned_folder, exist_ok=True)
    saved_tgt_folder = os.path.join(save_folder, cropped_tgt_name)
    os.makedirs(saved_tgt_folder, exist_ok=True)
    aligned_num = 0
    base_options = python.BaseOptions(model_asset_path=os.path.join('data_process', 'face_landmarker.task'))
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                        output_face_blendshapes=True,
                                        output_facial_transformation_matrixes=True,
                                        num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)
    for i, frame in enumerate(frames_tgt):
        frame = np.array(frame)
        img_face_region = frame[y1_t:y2_t, x1_t:x2_t]
        img_face_region = np.array(Image.fromarray(img_face_region).resize((int((x2_t - x1_t) * scale), int((y2_t - y1_t) * scale))))
        new_h, new_w = img_face_region.shape[0], img_face_region.shape[1]
        # print(new_h, new_w)
        new_x1 = int(max(0, center_x - new_w // 2))
        new_y1 = int(max(0, center_y - new_h // 2))
        new_x2 = int(new_x1 + new_w)
        new_y2 = int(new_y1 + new_h)

        # print(new_x1, new_y1, new_x2, new_y2)
        # print(img_face_region.shape)
        # print(tgt_shape, int(tgt_shape[0] * scale), int(tgt_shape[1] * scale))
        new_img = np.zeros((int(center_y + tgt_shape[0] * scale), int(center_x + tgt_shape[1] * scale), 3))
        new_img[new_y1:new_y2, new_x1:new_x2] = img_face_region
        new_img = new_img[:h, :w, :]
        new_img_saved_path = os.path.join(saved_tgt_folder, str(i).zfill(4) + '.png')
        Image.fromarray(new_img.astype(np.uint8)).save(new_img_saved_path)
        # get landmark
        image = mp.Image.create_from_file(new_img_saved_path)
        detection_result = detector.detect(image)
        annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
        annotated_image = annotated_image[:, :, ::-1]
        pimage = Image.fromarray(annotated_image)
        pimage.save(os.path.join(save_aligned_folder, str(i).zfill(4) + '.png'))
        aligned_num += 1
        torch.cuda.empty_cache()
    print('aligned: ', aligned_num)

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
    # adapter = VAEAdatper(config.pretrained_vae_path, weight_dtype).to(
    #     dtype=weight_dtype, device="cuda"
    # )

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
    # adapter.load_state_dict(
    #     torch.load(config.adapter_path, map_location="cpu")
    # )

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

    base_options = python.BaseOptions(model_asset_path=os.path.join('data_process', 'face_landmarker.task'))
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                        output_face_blendshapes=True,
                                        output_facial_transformation_matrixes=True,
                                        num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)

    # create save folder
    if args.save_dir == None:
        date_str = datetime.now().strftime("%Y%m%d")
        time_str = datetime.now().strftime("%H%M")
        save_dir_name = f"{time_str}--seed_{args.seed}-{args.W}x{args.H}"
        save_dir = Path(f"output/{date_str}/{save_dir_name}")
        save_dir.mkdir(exist_ok=True, parents=True)
    else:
        save_dir = args.save_dir

    if args.crop:
        img_cropped = crop(args.reference_img, args.width, args.height)
        img_cropped.save(os.path.join(save_dir, cropped_ref_name))
        args.reference_img = os.path.join(save_dir, cropped_ref_name)

    # get imgs and poses
    faces_ref = get_reference_parsing(args.reference_img, save_dir, face_detector, face_parser, face_aligner, device)
    keys_to_keep = ['rects', 'points', 'scores']

    # 使用字典推导式只保留指定的键
    faces_ref = {key: faces_ref[key] for key in keys_to_keep if key in faces_ref}
    faces_ref = {key: tensor.to('cpu') for key, tensor in faces_ref.items()}
    fps, tgt_h, tgt_w = read_frames(args.target_video, os.path.join(save_dir, 'pngs'))
    frames = sorted(os.listdir(os.path.join(save_dir, 'pngs')))
    print('get target parsings')
    faces_tgt = []
    frames_tgt = []
    for idx, frame in enumerate(tqdm(frames)):
        frame_path = os.path.join(save_dir, 'pngs', frame)
        faces = get_target_parsing(frame_path, face_detector, face_parser, face_aligner, save_dir, idx, device, args.align, detector)
        if faces != None:
            faces = {key: faces[key] for key in keys_to_keep if key in faces}
            faces = {key: tensor.to('cpu') for key, tensor in faces.items()}
            faces_tgt.append(faces)
            frames_tgt.append(Image.open(frame_path))
    if args.align and faces_ref != None:
        align(faces_ref, faces_tgt, frames_tgt, [tgt_h, tgt_w], save_dir, face_detector, face_parser, face_aligner, args.width, args.height, device)
    
    del faces_ref, faces_tgt
    # print(gt_list[0].shape)

    # inference
    ref_img_pil = Image.open(args.reference_img)
    ref_img_pil = ref_img_pil.convert("RGB")
    if os.path.exists(os.path.join(save_dir, parsing_name)):
        ref_pose_pil = Image.open(os.path.join(save_dir, parsing_name))
        ref_pose_pil = ref_pose_pil.resize((512, 512))
    else:
        ref_pose_pil = None
    tgt_poses_pil = []
    tgt_poses_name = []    # 用来存储姿势图片的名字, 同时也是真实图片的名字, 有些图片可能没有人脸, 所以要记录哪些图片是合法的
    tgt_pose_folder = landmark_name if not args.align else aligned_folder
    for tgt_pose_img in sorted(os.listdir(os.path.join(save_dir, tgt_pose_folder))):
        # tgt_poses_pil.append(Image.open(os.path.join(save_dir, tgt_pose_folder, tgt_pose_img)))
        # print(os.path.join(save_dir, tgt_pose_folder, tgt_pose_img))
        tgt_poses_pil.append(Image.open(os.path.join(save_dir, tgt_pose_folder, tgt_pose_img)).resize((args.width, args.height)))
        tgt_poses_name.append(tgt_pose_img)
    # 使用 pipeline_parsing2vid_adapter.Parsing2VideoPipeline 时需要 adapter
    print(len(tgt_poses_pil))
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
        # adapter=adapter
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
    
    if args.align:
        gt_tensor = []
        for i, gt_img in enumerate(sorted(os.listdir(os.path.join(save_dir, cropped_tgt_name)))):
            gt_pil = Image.open(os.path.join(save_dir, cropped_tgt_name, gt_img))
            gt_tensor.append(transform(gt_pil))
        gt = torch.stack(gt_tensor, dim=0)
        gt = gt.transpose(0, 1)
        gt = gt.unsqueeze(0)
        gt = gt[:, :, :ref_img_tensor.shape[2], :, :]
    else:
        gt = torch.zeros_like(pose_tensor)

    if args.align:
        gt_all_tensor = []
        for name in sorted(os.listdir(os.path.join(save_dir, panc_name))):
            gt_all_pil = Image.open(os.path.join(save_dir, 'pngs', name)).resize((args.width, args.height))
            gt_all_tensor.append(transform(gt_all_pil))
        gt_all = torch.stack(gt_all_tensor, dim=0)
        gt_all = gt_all.transpose(0, 1)
        gt_all = gt_all.unsqueeze(0)
        gt_all = gt_all[:, :, :ref_img_tensor.shape[2], :, :]
    else:
        gt_all = torch.zeros_like(pose_tensor)

    # print(ref_img_tensor.shape, gt_all.shape, gt.shape, video.shape)
    if args.align:
        video = torch.cat([ref_img_tensor, gt_all, gt, pose_tensor, video], dim=-1)
    else:
        video = torch.cat([ref_img_tensor, pose_tensor, video], dim=-1)
    ref_name = 'test'
    pose_name = 'test'
    save_videos_grid_cv(
        video,
        f"{save_dir}/result.mp4",
        fps=fps if args.fps is None else args.fps,
    )
    print(f'finish to {save_dir}')

if __name__ == "__main__":
    main()
