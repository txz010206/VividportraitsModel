from PIL import Image
import os
from tqdm import tqdm
import subprocess
import glob
import random




videos_folder = os.path.join('data', 'videos', 'test_more')
imgs_folder = os.path.join('images', 'others_3')
save_folder = os.path.join('output', 'sameid_3_diffvid')
os.makedirs(save_folder,exist_ok=True)

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '1'
python_path = '/home/tianxuze/.conda/envs/referencenet2/bin/python'

imgs = sorted(os.listdir(imgs_folder))
videos = sorted(os.listdir(videos_folder))
num = 10

generated = 0
for img in imgs:
    print('start generate {}'.format(img))
    vid_idxs = random_numbers = random.sample(range(0, len(videos)), num)
    for i, idx in enumerate(vid_idxs):
        video = videos[idx]
        video_path = os.path.join(videos_folder, video)
        img_path = os.path.join(imgs_folder, img)
        save_dir = os.path.join(save_folder, img.split('.')[0] + '_' + video.split('.')[0])
        if os.path.exists(save_dir):
            print('{} exists, skip'.format(save_dir))
            generated += 1
            continue
        os.makedirs(save_dir, exist_ok=True)

        print(f'start generate {video_path} to {save_dir}')

        command = [
            python_path, 'scripts/inference_stage2.py',
            '--reference_img', img_path,
            '--target_video', video_path,
            '--save_dir', save_dir,
            '--crop',
            '--align'
        ]
        try:
            result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            print(f"Successfully generate {img_path}, {video_path}")
            # print("STDOUT:")
            # print(result.stdout)
            # print("STDERR:")
            # print(result.stderr)
        except subprocess.CalledProcessError as e:
            print(f"Error generate {img_path}, {video_path}: {e}")
            print("STDOUT:")
            print(e.stdout)
            print("STDERR:")
            print(e.stderr)
        generated += 1
        print(f'finish {img} {video}, {i + 1} / {num}, total: {generated}')