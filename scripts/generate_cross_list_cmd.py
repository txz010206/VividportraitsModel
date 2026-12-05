from PIL import Image
import os
from tqdm import tqdm
import subprocess
import glob




txt_file = 'metrics/cross_id_list_2.txt'

save_folder = os.path.join('output', 'landmark_cross_98')
os.makedirs(save_folder, exist_ok=True)

env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '1'
python_path = '/home/tianxuze/.conda/envs/referencenet4/bin/python'

with open(txt_file, 'r') as f:
    line = f.readline()
    sum = 0
    while line:
        line = line.strip()
        name2 = line.split(' ')[0]
        name1 = line.split(' ')[1]

        reference_img = os.path.join('data', 'jpgs', name1.split('.')[0], '00000000.jpg')
        target_video = os.path.join('data', 'videos', 'test_more', name2)
        save_dir = os.path.join(save_folder, name1.split('.')[0] + '_' + name2.split('.')[0])
        if os.path.exists(save_dir):
            print('{} exists, skip'.format(save_dir))
            sum += 1
            line = f.readline()
            continue
        os.makedirs(save_dir, exist_ok=True)

        print(f'start process {reference_img} and {target_video} to {save_dir}')

        command = [
            python_path, 'scripts/landmark/inference_stage2_98.py',
            '--reference_img', reference_img,
            '--target_video', target_video,
            '--save_dir', save_dir,
        ]
        try:
            result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            print(f"Successfully generate {name1}, {name2}")
            # print("STDOUT:")
            # print(result.stdout)
            # print("STDERR:")
            # print(result.stderr)
        except subprocess.CalledProcessError as e:
            print(f"Error generate {name1}, {name2}: {e}")
            print("STDOUT:")
            print(e.stdout)
            print("STDERR:")
            print(e.stderr)
        
        sum += 1
        print(f'finish {sum }')
        line = f.readline()