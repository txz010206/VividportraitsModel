from PIL import Image
import os
from tqdm import tqdm
import subprocess
import glob


videos_folder = os.path.join('data', 'videos', 'test')
video_names = sorted(os.listdir(videos_folder))
limit = 100

if len(video_names) < limit:
    raise ValueError(f'limit({limit}) > video nums({len(video_names)})')

print(f'{len(video_names)} videos, only process {limit} videos')
video_names = video_names[:limit]

save_folder = os.path.join('output', 'landmark_same_98')
os.makedirs(save_folder,exist_ok=True)

env = {'CUDA_VISIBLE_DEVICES': '0'}
python_path = '/home/tianxuze/.conda/envs/referencenet4/bin/python'

for i, name in enumerate(video_names):
    reference_img = os.path.join('data', 'jpgs', name.split('.')[0], '00000000.jpg')
    target_video = os.path.join(videos_folder, name)
    save_dir = os.path.join(save_folder, name.split('.')[0])
    os.makedirs(save_dir, exist_ok=True)

    command = [
        python_path, 'scripts/landmark/inference_stage2_98.py',
        '--reference_img', reference_img,
        '--target_video', target_video,
        '--save_dir', save_dir,
    ]
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
        print(f"Successfully generate {name}")
        # print("STDOUT:")
        # print(result.stdout)
        # print("STDERR:")
        # print(result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Error generate {name}: {e}")
        print("STDOUT:")
        print(e.stdout)
        print("STDERR:")
        print(e.stderr)
    
    print(f'finish {i + 1} / {limit}')