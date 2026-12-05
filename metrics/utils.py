import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np
import os
import os
import numpy as np
import torch
import cv2
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr


def compute_lpips(video1_path, video2_path, lpips_fn, device):
    total = 0

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    if not (cap1.isOpened() and cap2.isOpened()):
        print('lpips open failed')
        return -1

    total_frames_1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames_1 != total_frames_2:
        print(f'lpips frames in {video1_path} not equal with {video2_path}')
        return -1

    total_frames = 0
    while(True):
        # print(total_frames)
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        # 读取完了所有帧
        if total_frames == total_frames_1:
            break
        if not ret1:
            print(f'lpips frame {total_frames} of {video1_path} open failed')
            break
        if not ret2:
            print(f'lpips frame {total_frames} of {video2_path} open failed')
            break
        total_frames += 1
        frame1 = (frame1 / 255)[..., ::-1]
        frame1 = torch.FloatTensor(frame1.astype('float32')).permute(2,0,1).unsqueeze(0).to(device)
        frame2 = (frame2 / 255)[..., ::-1]
        frame2 = torch.FloatTensor(frame2.astype('float32')).permute(2,0,1).unsqueeze(0).to(device)
        with torch.no_grad():
            score = lpips_fn(frame1, frame2)
            score.cpu()
        total += score.item()
    cap1.release()
    cap2.release()

    total = total / total_frames
    return total

def compute_lpips_4_bilayer(video1_path, video2_path, lpips_fn, limit=50):
    total = 0

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    if not (cap1.isOpened() and cap2.isOpened()):
        print('open failed')
        return -1

    total_frames_1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames_1 < limit or total_frames_2 < limit:
        print(f'frames not enough ({total_frames_1}, {total_frames_2})')
        return -1
    
    for i in range(limit):
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not (ret1 and ret2):
            print(f'frame {i} open failed')
            break

        threshold_min = 240
        threshold_max = 255
        gray_image = np.mean(frame1, axis=2)
        mask = np.where((gray_image >= threshold_min) & (gray_image <= threshold_max), 0, 1)

        frame1 = (frame1 / 255)[..., ::-1] * mask[:, :, np.newaxis]
        frame1 = torch.FloatTensor(frame1.astype('float32')).permute(2,0,1).unsqueeze(0)
        frame2 = (frame2 / 255)[..., ::-1] * mask[:, :, np.newaxis]
        frame2 = torch.FloatTensor(frame2.astype('float32')).permute(2,0,1).unsqueeze(0)
        with torch.no_grad():
            score = lpips_fn(frame1, frame2)
            score.cpu()
        total += score.item()
    cap1.release()
    cap2.release()

    total = total / limit
    return total

def compute_ssim_psnr(video1_path, video2_path):
    total_ssim = 0
    total_psnr = 0
    # total_lpips = 0

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    if not (cap1.isOpened() and cap2.isOpened()):
        print('ssim psnr open failed')
        return -1

    total_frames_1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames_1 != total_frames_2:
        print(f'ssim psnr frames in {video1_path} not equal with {video2_path}')
        return -1
    total_frames = 0    
    while(True):
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        # 读取完了所有帧
        if total_frames == total_frames_1:
            break
        if not ret1:
            print(f'ssim psnr frame {total_frames} of {video1_path} open failed')
            break
        if not ret2:
            print(f'ssim psnr frame {total_frames} of {video2_path} open failed')
            break
        total_frames += 1
        frame1 = frame1.astype(np.float64) / 255.0
        frame2 = frame2.astype(np.float64) / 255.0
        total_ssim += compare_ssim(frame1, frame2, multichannel=True, channel_axis=2, data_range=1)
        total_psnr += compare_psnr(frame1, frame2)
    
    cap1.release()
    cap2.release()

    total_ssim = total_ssim / total_frames
    total_psnr = total_psnr / total_frames

    return total_ssim, total_psnr

def compute_ssim_psnr_4_bilayer(video1_path, video2_path, limit=50):
    total_ssim = 0
    total_psnr = 0
    # total_lpips = 0

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    if not (cap1.isOpened() and cap2.isOpened()):
        print('open failed')
        return -1

    total_frames_1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames_1 < limit or total_frames_2 < limit:
        print(f'frames not enough ({total_frames_1}, {total_frames_2})')
        return -1
    
    for i in range(limit):
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not (ret1 and ret2):
            print(f'frame {i} open failed')
            break

        threshold_min = 240
        threshold_max = 255
        gray_image = np.mean(frame1, axis=2)
        mask = np.where((gray_image >= threshold_min) & (gray_image <= threshold_max), 0, 1)

        frame1 = (frame1 / 255)[..., ::-1] * mask[:, :, np.newaxis]
        frame2 = (frame2 / 255)[..., ::-1] * mask[:, :, np.newaxis]
        total_ssim += compare_ssim(frame1, frame2, multichannel=True)
        total_psnr += compare_psnr(frame1, frame2)
    
    cap1.release()
    cap2.release()

    total_ssim = total_ssim / limit
    total_psnr = total_psnr / limit

    return total_ssim, total_psnr