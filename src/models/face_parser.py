import os
import sys
import cv2
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mtcnn import MTCNN


current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))  # 根据需要调整层级
print(parent_dir)
sys.path.append(parent_dir)
from Deep3dRecon.Deep3DFaceRecon_pytorch.options.test_options import TestOptions
from Deep3dRecon.Deep3DFaceRecon_pytorch.models import create_model
from Deep3dRecon.Deep3DFaceRecon_pytorch.util.preprocess import align_img
from Deep3dRecon.Deep3DFaceRecon_pytorch.util.load_mats import load_lm3d



class FaceParser(nn.Module):
    def __init__(self, device):
        super(FaceParser, self).__init__()
        self.detector = MTCNN()
        motion_opt = TestOptions().parse()
        self.motion_model = create_model(motion_opt)
        self.motion_model.setup(motion_opt)
        self.motion_model.device = device
        self.motion_model.eval()
        self.lm3d_std = load_lm3d(motion_opt.bfm_folder)

    def forward(self, img_path):
        # get 5 landmarks
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        facial_landmarks = self.detector.detect_faces(img)
        highest_confidence_landmark = max(facial_landmarks, key=lambda x: x['confidence'])
        keypoints = highest_confidence_landmark['keypoints']
        
        # get paras
        img = Image.open(img_path).convert('RGB')
        W, H = img.size
        print(W, H)
        lm = np.zeros((5, 2)).astype(np.float32)
        if len(keypoints) != 5:
            print('keypoint shape error')
            return None
        for i, (key, value) in enumerate(keypoints.items()):
            lm[i][0] = value[0]
            lm[i][1] = value[1]
        print(lm)
        new_img = cv2.imread(img_path)
        for x, y in lm:
            cv2.circle(new_img, (int(x), int(y)), radius=5, color=(0, 0, 255), thickness=-1)
        cv2.imwrite('new_img.png', new_img)
        lm = lm.reshape([-1, 2])
        lm[:, -1] = H - 1 - lm[:, -1]
        _, im, lm, _ = align_img(img, lm, self.lm3d_std)
        im = torch.tensor(np.array(im)/255., dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        lm = torch.tensor(lm).unsqueeze(0)
        




# def get_data_path(root='examples'):
    
#     im_path = [os.path.join(root, i) for i in sorted(os.listdir(root)) if i.endswith('png') or i.endswith('jpg')]
#     lm_path = [i.replace('png', 'txt').replace('jpg', 'txt') for i in im_path]
#     lm_path = [os.path.join(i.replace(i.split(os.path.sep)[-1],''),'detections',i.split(os.path.sep)[-1]) for i in lm_path]

#     return im_path, lm_path

# def read_data(im_path, lm_path, lm3d_std, to_tensor=True):
#     # to RGB 
#     im = Image.open(im_path).convert('RGB')
#     W,H = im.size
#     lm = np.loadtxt(lm_path).astype(np.float32)
#     lm = lm.reshape([-1, 2])
#     lm[:, -1] = H - 1 - lm[:, -1]
#     _, im, lm, _ = align_img(im, lm, lm3d_std)
#     if to_tensor:
#         im = torch.tensor(np.array(im)/255., dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
#         lm = torch.tensor(lm).unsqueeze(0)
#     return im, lm

# def main(rank, opt, name='examples'):
#     device = torch.device(rank)
#     torch.cuda.set_device(device)
#     model = create_model(opt)
#     model.setup(opt)
#     model.device = device
#     model.parallelize()
#     model.eval()
#     visualizer = MyVisualizer(opt)

#     im_path, lm_path = get_data_path(name)
#     lm3d_std = load_lm3d(opt.bfm_folder) 

#     for i in range(len(im_path)):
#         print(i, im_path[i])
#         img_name = im_path[i].split(os.path.sep)[-1].replace('.png','').replace('.jpg','')
#         if not os.path.isfile(lm_path[i]):
#             print("%s is not found !!!"%lm_path[i])
#             continue
#         im_tensor, lm_tensor = read_data(im_path[i], lm_path[i], lm3d_std)
#         data = {
#             'imgs': im_tensor,
#             'lms': lm_tensor
#         }
#         model.set_input(data)  # unpack data from data loader
#         model.test()           # run inference
#         visuals = model.get_current_visuals()  # get image results
#         visualizer.display_current_results(visuals, 0, opt.epoch, dataset=name.split(os.path.sep)[-1], 
#             save_results=True, count=i, name=img_name, add_image=False)

#         model.save_mesh(os.path.join(visualizer.img_dir, name.split(os.path.sep)[-1], 'epoch_%s_%06d'%(opt.epoch, 0),img_name+'.obj')) # save reconstruction meshes
#         model.save_coeff(os.path.join(visualizer.img_dir, name.split(os.path.sep)[-1], 'epoch_%s_%06d'%(opt.epoch, 0),img_name+'.mat')) # save predicted coefficients

# if __name__ == '__main__':
#     opt = TestOptions().parse()  # get test options
#     main(0, opt,opt.img_folder)




# detector = MTCNN()

# # Get all image files in the current directory
# image_files = [f for f in os.listdir() if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))]

# # Create the detections folder if it doesn't exist
# detections_folder = 'detections'
# if not os.path.exists(detections_folder):
#     os.makedirs(detections_folder)

# # Process each image file
# for image_file in image_files:
#     img = cv2.cvtColor(cv2.imread(image_file), cv2.COLOR_BGR2RGB)
#     facial_landmarks = detector.detect_faces(img)

#     print(f"File: {image_file} Points: {facial_landmarks}")

#     # Find the landmark with the highest confidence
#     highest_confidence_landmark = max(facial_landmarks, key=lambda x: x['confidence'])

#     # Save the keypoints to a file
#     txt_file = os.path.join(detections_folder, os.path.splitext(image_file)[0] + '.txt')
#     with open(txt_file, 'w') as f:
#         keypoints = highest_confidence_landmark['keypoints']
#         for key, value in keypoints.items():
#             f.write(f"{value[0]} {value[1]}\n")

#     print(f"Processed {image_file} and saved keypoints to {txt_file}")