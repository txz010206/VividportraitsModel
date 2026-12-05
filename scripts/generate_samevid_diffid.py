from PIL import Image
import os
from tqdm import tqdm
import subprocess
import glob
import random




videos_folder = os.path.join('data', 'videos', 'camera_1013')
imgs_folder = os.path.join('images', '1012')
save_folder = os.path.join('output', 'samevid_camera_1013_diffid')
os.makedirs(save_folder,exist_ok=True)

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '1'
python_path = '/home/tianxuze/.conda/envs/referencenet2/bin/python'

imgs = sorted(os.listdir(imgs_folder))
videos = sorted(os.listdir(videos_folder))
num = 10
generated = 0

print('videos {}, imgs {}'.format(len(videos), len(imgs)))

for video in videos:
    # if video != 'f.mp4':
    #     continue
    print('start generate {}'.format(video))
    # img_idxs =  random.sample(range(0, 32), num)
    img_idxs =  range(len(imgs))
    for i, idx in enumerate(img_idxs):
        img = imgs[idx]
        # generate
        video_path = os.path.join(videos_folder, video)
        img_path = os.path.join(imgs_folder, img)
        save_dir = os.path.join(save_folder, video.split('.')[0] + '_' + img.split('.')[0])
        if os.path.exists(os.path.join(save_dir, 'result.mp4')):
            print('{} exists, skip'.format(save_dir))
            generated += 1
            continue
        os.makedirs(save_dir, exist_ok=True)

        print(f'start generate {img_path} to {save_dir}')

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
        print(f'finish {video} {img}, {i + 1} / {len(img_idxs)}, total: {generated}')