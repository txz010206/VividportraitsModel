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
        img_w,
        img_h,
        img_scale=(1.0, 1.0),    # (0.9, 1.0)
        img_ratio=(0.9, 1.0),
        drop_ratio=0.1,
        samples=8,
        folder='data', 
        limit=[0, 10000],
        device=torch.device('cuda')
    ):
        super().__init__()
        self.img_w = img_w
        self.img_h = img_h
        self.img_scale = img_scale
        self.img_ratio = img_ratio
        self.samples = samples
        self.folder = folder
        self.device = device
        self.imgs_folder = os.path.join(folder, 'jpgs')

        self.clip_image_processor = CLIPImageProcessor()

        self.transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    (self.img_w, self.img_h),
                    scale=self.img_scale,
                    ratio=self.img_ratio,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        self.drop_ratio = drop_ratio

        # data
        names = sorted(os.listdir(self.imgs_folder))[limit[0]:limit[1]]
        self.names = []
        for name in names:
            if len(os.listdir(os.path.join(self.imgs_folder, name))) >= samples:
                # self.names.append(os.listdir(os.path.join(self.imgs_folder, name)))
                self.names.append(name)
        print('e_id dataset prepare finish, {} names valid'.format(len(self.names)))

    def get_name(self, name: str):
        if name.startswith('A'):
            names = name.split('_')
            return names[1] + names[2]
        else:
            return name.split('+')[1]

    def __getitem__(self, index):
        video_name1 = self.names[index]    # Clip+_-91nXXjrVo+P0+C0+F1537-1825
        imgs_path1 = os.path.join(self.imgs_folder, video_name1)    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825
        imgs_names1 = sorted(os.listdir(imgs_path1))

        idxs1 = np.linspace(
            0, len(imgs_names1) - 1, self.samples, dtype=int
        ).tolist()

        images1 = []
        for idx in idxs1:
            path = os.path.join(imgs_path1, imgs_names1[idx])    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825/00000000.jpg
            pil = Image.open(path)
            img = self.transform(pil).to(self.device)
            images1.append(img)
        
        video_name2 = ''
        while True:
            index2 = random.randint(0, len(self.names) - 1)
            video_name2 = self.names[index2]
            if self.get_name(video_name1) != self.get_name(video_name2):
                break
        imgs_path2 = os.path.join(self.imgs_folder, video_name2)    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825
        imgs_names2 = sorted(os.listdir(imgs_path2))

        idxs2 = np.linspace(
            0, len(imgs_names2) - 1, self.samples, dtype=int
        ).tolist()

        images2 = []
        for idx in idxs2:
            path = os.path.join(imgs_path2, imgs_names2[idx])    # data/jpgs/Clip+_-91nXXjrVo+P0+C0+F1537-1825/00000000.jpg
            pil = Image.open(path)
            img = self.transform(pil).to(self.device)
            images2.append(img)


        sample = dict(
            images1=images1,
            images2=images2,
        )

        return sample

    def __len__(self):
        return len(self.names)