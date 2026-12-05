from PIL import Image
import os
from tqdm import tqdm
import subprocess
import glob




txt_file = os.path.join('metrics', 'list.txt')
imgs_folder = os.path.join('images', 'others_new')
save_folder = os.path.join('output', 'others_new_list_eye')
os.makedirs(save_folder,exist_ok=True)

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '7'
python_path = '/home/tianxuze/.conda/envs/referencenet2/bin/python'

lines = []
with open(txt_file, 'r') as f:
    line = f.readline()
    while line:
        line = line.strip()
        lines.append(line)
        line = f.readline()
f.close()
imgs = sorted(os.listdir(imgs_folder))

sum = 0
for line in lines:
    video_name = line
    if video_name != 'Clip+cwbaSkIYy3I+P0+C1+F17373-17564.mp4':
        continue
    video_path = os.path.join('data', 'videos', 'test_more', video_name)
    for img in imgs:
        img_path = os.path.join(imgs_folder, img)
        save_dir = os.path.join(save_folder, img.split('.')[0] + '_' + video_name.split('.')[0])
        if os.path.exists(save_dir):
            print('{} exists, skip'.format(save_dir))
            sum += 1
            continue
        os.makedirs(save_dir, exist_ok=True)

        print(f'start process {img_path} and {video_path} to {save_dir}')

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

        sum += 1
        print('finish {} / {}'.format(sum, len(imgs) * len(lines)))