import random
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor
import os
import numpy as np
import cv2

class ImageDataset(Dataset):
    def __init__(
        self,
        img_size,    # (512, 512)
        img_scale=(1.0, 1.0),    # (0.9, 1.0)
        img_ratio=(0.9, 1.0),
        drop_ratio=0.1,
        sample_margin=30,
        folder='data', 
        limit=10000
    ):
        super().__init__()

        self.img_size = img_size
        self.img_scale = img_scale
        self.img_ratio = img_ratio
        self.sample_margin = sample_margin
        self.folder = folder
        self.imgs_folder = os.path.join(folder, 'jpgs')
        self.landmark_folder = os.path.join(folder, 'landmark_98')
        self.masks_folder = os.path.join(folder, 'parsings')    # 得到 mask 的图片文件夹, 且需要检查动作文件的数量

        self.clip_image_processor = CLIPImageProcessor()

        self.transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.img_size,
                    scale=self.img_scale,
                    ratio=self.img_ratio,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        self.cond_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    self.img_size,
                    scale=self.img_scale,
                    ratio=self.img_ratio,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
            ]
        )

        self.drop_ratio = drop_ratio

        # data
        names = sorted(os.listdir(self.imgs_folder))[:limit]
        landmark = []
        valid_names = []
        for name in names:
            _landmark = sorted(os.listdir(os.path.join(self.landmark_folder, name)))
            _masks = sorted(os.listdir(os.path.join(self.masks_folder, name)))
            if len(_landmark) == len(_masks) and len(_landmark) > 0:
                landmark.append(_landmark)
                valid_names.append(name)
        self.names = valid_names
        self.landmark = landmark

        print(f'prepare dataset finish, {len(self.names)} names, {len(self.landmark)} parsings')

    def augmentation(self, image, transform, state=None):
        if state is not None:
            torch.set_rng_state(state)
        return transform(image)

    def __getitem__(self, index):
        video_name = self.names[index]    # Clip+_-91nXXjrVo+P0+C0+F1537-1825
        imgs_path = os.path.join(self.imgs_folder, video_name)    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825
        landmark_path = os.path.join(self.landmark_folder, video_name)    # data/parsing_align_no_contour/Clip+_-91nXXjrVo+P0+C0+F1537-1825
        landmark_names = self.landmark[index]    # [00000000.png, 00000001.png ......]
        video_length = len(landmark_names)    # 有些帧没有 parsing, 所以用从 parsings 中抽

        margin = min(self.sample_margin, video_length)
        ref_img_idx = random.randint(0, video_length - 1)
        if ref_img_idx + margin < video_length:
            tgt_img_idx = random.randint(ref_img_idx + margin, video_length - 1)
        elif ref_img_idx - margin > 0:
            tgt_img_idx = random.randint(0, ref_img_idx - margin)
        else:
            tgt_img_idx = random.randint(0, video_length - 1)

        ref_img_path = os.path.join(imgs_path, landmark_names[ref_img_idx].split('.')[0] + '.jpg')    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825/00000000.jpg
        ref_img_pil = Image.open(ref_img_path)
        tgt_img_path = os.path.join(imgs_path, landmark_names[tgt_img_idx].split('.')[0] + '.jpg')    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825/00000030.jpg
        tgt_img_pil = Image.open(tgt_img_path)        
        
        # 参考图像姿势要得到 mask, 所以在 parsings 文件夹中获得
        ref_pose_path = os.path.join(self.masks_folder, video_name, 
                                     landmark_names[ref_img_idx])    # data/parsings/Clip+_-91nXXjrVo+P0+C0+F1537-1825/00000000.png
        ref_pose_pil = Image.open(ref_pose_path)
        tgt_pose_path = os.path.join(landmark_path, landmark_names[tgt_img_idx])    # data/parsing_align_no_contour/Clip+_-91nXXjrVo+P0+C0+F1537-1825/00000030.png
        # tgt_pose_pil = Image.open(tgt_pose_path)




        # random resize
        tgt_img = Image.open(tgt_pose_path)
        # print(tgt_pose_path)
        tgt_img = np.array(tgt_img)
        # tgt_img = random_resize(tgt_img)
        tgt_pose_pil = Image.fromarray(tgt_img)
        # tgt_pose_pil.save('resized.png')





        state = torch.get_rng_state()
        tgt_img = self.augmentation(tgt_img_pil, self.transform, state)
        tgt_pose_img = self.augmentation(tgt_pose_pil, self.cond_transform, state)
        ref_img = self.augmentation(ref_img_pil, self.transform, state)
        ref_pose_img = self.augmentation(ref_pose_pil, self.cond_transform, state)

        mask = torch.where(ref_pose_img == 0, 0, 1)[0]
        mask_np = mask.numpy()[:, :, np.newaxis]
        ref_img_np = np.array(ref_img_pil)
        # print(mask_np.shape, ref_img_np.shape)
        foreground = ref_img_np * mask_np
        background = ref_img_np * (1 - mask_np)
        clip_image_f = self.clip_image_processor(
            images=foreground, return_tensors="pt"
        ).pixel_values[0]
        clip_image_b = self.clip_image_processor(
            images=background, return_tensors="pt"
        ).pixel_values[0]

        sample = dict(
            tgt_img=tgt_img,
            tgt_pose=tgt_pose_img,
            ref_img=ref_img,
            ref_pose=ref_pose_img,
            clip_image_f=clip_image_f,
            clip_image_b=clip_image_b,
        )

        return sample

    def __len__(self):
        return len(self.names)