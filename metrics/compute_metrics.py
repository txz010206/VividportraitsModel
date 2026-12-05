import os
from utils import compute_ssim_psnr, compute_lpips
import lpips
import glob



class ScalarMetric(object):
    def __init__(self):
        self.value = 0.0
        self.num_observations = 0.0
        self.aggregated_value = 0.0
        self.reset()

    def reset(self):
        self.value = []
        self.num_observations = 0.0
        self.aggregated_value = 0.0

    def __repr__(self):
        return str(self.peek())

    def update(self, x):
        self.aggregated_value += x
        self.num_observations += 1

    def peek(self):
        return self.aggregated_value / (
            self.num_observations if self.num_observations > 0 else 1
        )

if __name__ == "__main__":
    limit = 500
    save_folder = 'landmark_same_98_split'
    videos1_path = os.path.join('output', save_folder, 'generated')
    videos2_path = os.path.join('output', save_folder, 'gt')
    video_extension = '.mp4'
    videos1 = sorted(glob.glob(os.path.join(videos1_path, f'*{video_extension}'), recursive=True))[:limit]
    videos2 = sorted(glob.glob(os.path.join(videos2_path, f'*{video_extension}'), recursive=True))[:limit]
    # videos1 = sorted(os.listdir(videos1_path))
    # videos2 = sorted(os.listdir(videos2_path))

    SSIM = ScalarMetric()
    PSNR = ScalarMetric()
    LPIPS = ScalarMetric()

    device = 'cuda'
    lpips_fn = lpips.LPIPS(net='alex').to(device)
    for i, (video1, video2) in enumerate(zip(videos1, videos2)):
        name = video1.split(os.path.sep)[-1]
        if video1.split(os.path.sep)[-1] != video2.split(os.path.sep)[-1]:
            print(video1, video2)
            raise ValueError(f'videos in {videos1_path} and {videos2_path} not equal')
        print(f'start compute {name}')
        lpips_ = compute_lpips(video1, video2, lpips_fn, device)
        LPIPS.update(lpips_)
        ssim, psnr = compute_ssim_psnr(video1, video2)
        SSIM.update(ssim)
        PSNR.update(psnr)
        print(lpips_, ssim, psnr, f'{i + 1} / {len(videos1)}')
    

    print('SSIM:', SSIM.peek())
    print('PSNR:', PSNR.peek())
    print('LPIPS:', LPIPS.peek())


'''
landmark_same_68_split:
SSIM: 0.6587176916340323
PSNR: 19.91536586102416
LPIPS: 0.16412256210885143

landmark_same_98_split:
SSIM: 0.6748369753283631
PSNR: 20.394209133296854
LPIPS: 0.15273937569961837
'''