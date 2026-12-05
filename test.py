# import os
# import torch

# from src.models.face_parser import FaceParser





# device = torch.device('cuda')
# faceparser = FaceParser(device)
# img_path = os.path.join('Deep3dRecon', 'Deep3DFaceRecon_pytorch', 'datasets', 'examples', '000006.jpg')
# faceparser(img_path)


from PIL import Image
import os
from tqdm import tqdm
import subprocess
import glob
import shutil


type = 'landmark_same_98'
test_folder = os.path.join('output', type)
save_folder_gt = os.path.join('output', type + '_split', 'gt')
save_folder_gt_id = os.path.join('output', type + '_split', 'gt_id')
save_folder_generated = os.path.join('output', type + '_split', 'generated')
os.makedirs(save_folder_gt, exist_ok=True)
os.makedirs(save_folder_gt_id, exist_ok=True)
os.makedirs(save_folder_generated, exist_ok=True)
print(test_folder, len(os.listdir(test_folder)))
# print(save_folder_gt)
# print(save_folder_generated)

names1 = []
names2 = []
with open(os.path.join('metrics', 'cross_id_list_2.txt')) as f:
    line = f.readline()
    while line:
        line = line.strip()
        name2 = line.split(' ')[0]
        name1 = line.split(' ')[1]
        names1.append(name1)
        names2.append(name2)
        line = f.readline()
f.close()


folders = sorted(os.listdir(test_folder))

for i, folder in enumerate(folders):
    video_name = folder
    video_path = os.path.join(test_folder, folder, 'result.mp4')
    saved_gt = os.path.join(save_folder_gt, video_name + '.mp4')
    saved_gt_id = os.path.join(save_folder_gt_id, video_name + '.mp4')
    saved_generated = os.path.join(save_folder_generated, video_name + '.mp4')
    # print(video_path, saved_gt, saved_generated)

    command = [
        'ffmpeg',
        '-i', video_path,
        '-vf', 'crop=in_w/3:in_h:0:0',
        '-c:a', 'copy',
        saved_gt_id
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        print(f"Successfully split {video_name} gt")
        # print("STDOUT:")
        # print(result.stdout)
        # print("STDERR:")
        # print(result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Error creating video from {video_name}: {e}")
        print("STDOUT:")
        print(e.stdout)
        print("STDERR:")
        print(e.stderr)

    command = [
        'ffmpeg',
        '-i', video_path,
        '-vf', 'crop=in_w/3:in_h:in_w/3*2:0',
        '-c:a', 'copy',
        saved_generated
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        print(f"Successfully split {video_name} generated")
        # print("STDOUT:")
        # print(result.stdout)
        # print("STDERR:")
        # print(result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Error creating video from {video_name}: {e}")
        print("STDOUT:")
        print(e.stdout)
        print("STDERR:")
        print(e.stderr)

    # command = [
    #     'ffmpeg',
    #     '-i', video_path,
    #     '-vf', 'crop=in_w/4:in_h:in_w/4*1:0',
    #     '-c:a', 'copy',
    #     saved_gt
    # ]
    # try:
    #     result = subprocess.run(command, capture_output=True, text=True, check=True)
    #     print(f"Successfully split {video_name} gt")
    #     # print("STDOUT:")
    #     # print(result.stdout)
    #     # print("STDERR:")
    #     # print(result.stderr)
    # except subprocess.CalledProcessError as e:
    #     print(f"Error creating video from {video_name}: {e}")
    #     print("STDOUT:")
    #     print(e.stdout)
    #     print("STDERR:")
    #     print(e.stderr)

    # gt_name = ''
    # for name_idx in range(len(names1)):
    #     # print(name1.split('.')[0] + '_' + name2, video_name)
    #     if names1[name_idx].split('.')[0] + '_' + names2[name_idx].split('.')[0] == video_name:
    #         gt_name = names2[name_idx]
    #         break
    # print(gt_name)
    shutil.copy(os.path.join('data', 'videos', 'test_more', video_name + '.mp4'), saved_gt)

    print(f'finish {i + 1} / {len(folders)}')