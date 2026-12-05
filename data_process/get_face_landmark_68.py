import os
import cv2
import dlib
import numpy as np
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")


pred_types = {'face': ((0, 17), (0.682, 0.780, 0.909, 0.5)),
              'eyebrow1': ((17, 22), (1.0, 0.498, 0.055, 0.4)),
              'eyebrow2': ((22, 27), (1.0, 0.498, 0.055, 0.4)),
              'nose': ((27, 31), (0.345, 0.239, 0.443, 0.4)),
              'nostril': ((31, 36), (0.345, 0.239, 0.443, 0.4)),
              'eye1': ((36, 42), (0.596, 0.875, 0.541, 0.3)),
              'eye2': ((42, 48), (0.596, 0.875, 0.541, 0.3)),
              'lips': ((48, 60), (0.596, 0.875, 0.541, 0.3)),
              'teeth': ((60, 68), (0.596, 0.875, 0.541, 0.4))
              }

def draw_line(img, shape, i):
    cv2.line(img, pt1=(shape.part(i).x, shape.part(i).y), pt2=(shape.part(i + 1).x, shape.part(i + 1).y),
             color=(0, 255, 0), thickness=1, lineType=cv2.LINE_AA)


def draw_line_circle(img, shape, i, start, end):
    cv2.line(img, pt1=(shape.part(i).x, shape.part(i).y), pt2=(shape.part(i + 1).x, shape.part(i + 1).y),
             color=(0, 255, 0), thickness=1, lineType=cv2.LINE_AA)

    cv2.line(img, pt1=(shape.part(start).x, shape.part(start).y), pt2=(shape.part(end).x, shape.part(end).y),
             color=(0, 255, 0), thickness=1, lineType=cv2.LINE_AA)

def dlib_face_keypoint_detector(img_path, save_path, detector, predictor):

    img = cv2.imread(img_path)
    # print("Processing file: {}".format(img_path))
    dets = detector(img, 1)
    # print("Number of faces detected: {}".format(len(dets)))
    new_img = np.zeros_like(img)
    for k, d in enumerate(dets):
        # x1 = d.left()
        # y1 = d.top()
        # x2 = d.right()
        # y2 = d.bottom()
        # print("Detection {}: Left: {} Top: {} Right: {} Bottom: {}".format(k, x1, y1, x2, y2))
        # cv2.rectangle(img, (x1, y1), (x2, y2), color=(0, 255, 255), thickness=1, lineType=cv2.LINE_AA)
        shape = predictor(img, d)
        # print(shape.num_parts) 
        # print(shape.rect)  
        # print(
        #     shape.parts())  
        # print("Part 0: {}, Part 1: {} ...".format(shape.part(0), shape.part(1)))

        # 绘制所有的关键点
        for i, point in enumerate(shape.parts()):
            x = point.x
            y = point.y
            cv2.circle(new_img, (x, y), 1, color=(255, 0, 255), thickness=1, lineType=cv2.LINE_AA)
            # cv2.putText(img, str(i + 1), (x, y), fontFace=cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            #             fontScale=0.3, color=(255, 255, 0))

            # 连接关键点
            # if i + 1 < 17:  # face
            #     draw_line(img, shape, i)
            # elif 17 < i + 1 < 22:  # eyebrow1
            #     draw_line(img, shape, i)
            # elif 22 < i + 1 < 27:  # eyebrow2
            #     draw_line(img, shape, i)
            # elif 27 < i + 1 < 31:  # nose
            #     draw_line(img, shape, i)
            # elif 31 < i + 1 < 36:  # nostril
            #     draw_line(img, shape, i)
            # elif 36 < i + 1 < 42:  # eye1
            #     draw_line_circle(img, shape, i, 36, 42 - 1)
            # elif 42 < i + 1 < 48:  # eye2
            #     draw_line_circle(img, shape, i, 42, 48 - 1)
            # elif 48 < i + 1 < 60:  # lips
            #     draw_line_circle(img, shape, i, 48, 60 - 1)
            # elif 60 < i + 1 < 68:  # teeth
            #     draw_line_circle(img, shape, i, 60, 68 - 1)

    cv2.imwrite(save_path, new_img)


if __name__ == '__main__':
    model_path = os.path.join('DLib', 'shape_predictor_68_face_landmarks.dat')
    # 检测人脸框
    detector = dlib.get_frontal_face_detector()
    predictor_path = model_path
    # 检测人脸关键点
    predictor = dlib.shape_predictor(predictor_path)

    # generate
    data_folder = 'data'
    jpgs_folder = os.path.join(data_folder, 'jpgs')
    video_names = sorted(os.listdir(jpgs_folder))
    ext = '.png'
    idx_list = list(range(len(video_names)))
    # idx_list = idx_list[::-1]
    for i in idx_list:
        video_name = video_names[i]

        save_folder = os.path.join(data_folder, 'landmark_68', video_name)
        if os.path.exists(save_folder):
            print(f'{save_folder} has been processed, continue ...')
            continue
        os.makedirs(save_folder, exist_ok=True)

        video_path = os.path.join(jpgs_folder, video_name)
        jpgs = sorted(os.listdir(video_path))
        print(f'start parsing {video_name}, save to {save_folder}, {i + 1} / {len(video_names)}')
        for jpg in jpgs:
            jpg_path = os.path.join(video_path, jpg)
            save_path = os.path.join(save_folder, jpg.split('.')[0] + ext)
            dlib_face_keypoint_detector(jpg_path, save_path, detector, predictor)
