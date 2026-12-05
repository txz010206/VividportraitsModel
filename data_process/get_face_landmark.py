import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import matplotlib.pyplot as plt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import cv2
import os
from tqdm import tqdm


def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    # annotated_image = np.copy(rgb_image)
    annotated_image = np.zeros_like(rgb_image)


    # Loop through the detected faces to visualize.
    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Draw the face landmarks.
        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
        ])

        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=None,
            landmark_drawing_spec=solutions.drawing_utils.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=1),
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_tesselation_style())
        # solutions.drawing_utils.draw_landmarks(
        #     image=annotated_image,
        #     landmark_list=face_landmarks_proto,
        #     connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
        #     landmark_drawing_spec=None,
        #     connection_drawing_spec=mp.solutions.drawing_styles
        #     .get_default_face_mesh_tesselation_style())
        # solutions.drawing_utils.draw_landmarks(
        #     image=annotated_image,
        #     landmark_list=face_landmarks_proto,
        #     connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
        #     landmark_drawing_spec=None,
        #     connection_drawing_spec=mp.solutions.drawing_styles
        #     .get_default_face_mesh_contours_style())
        # solutions.drawing_utils.draw_landmarks(
        #     image=annotated_image,
        #     landmark_list=face_landmarks_proto,
        #     connections=mp.solutions.face_mesh.FACEMESH_IRISES,
        #     landmark_drawing_spec=None,
        #     connection_drawing_spec=mp.solutions.drawing_styles
        #     .get_default_face_mesh_iris_connections_style())
    return annotated_image

if __name__ == '__main__':
    # create detector
    base_options = python.BaseOptions(model_asset_path=os.path.join('data_process', 'face_landmarker.task'))
    options = vision.FaceLandmarkerOptions(base_options=base_options,
                                        output_face_blendshapes=True,
                                        output_facial_transformation_matrixes=True,
                                        num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)

    # generate
    data_folder = 'data'
    jpgs_folder = os.path.join(data_folder, 'jpgs')
    video_names = sorted(os.listdir(jpgs_folder))
    ext = '.png'
    idx_list = list(range(len(video_names)))
    # idx_list = idx_list[::-1]
    for i in idx_list:
        video_name = video_names[i]

        save_folder = os.path.join(data_folder, 'landmark', video_name)
        if os.path.exists(save_folder):
            print(f'{save_folder} has been processed, continue ...')
            continue
        os.makedirs(save_folder, exist_ok=True)

        video_path = os.path.join(jpgs_folder, video_name)
        jpgs = sorted(os.listdir(video_path))
        print(f'start parsing {video_name}, save to {save_folder}, {i + 1} / {len(video_names)}')
        for jpg in tqdm(jpgs):
            jpg_path = os.path.join(video_path, jpg)
            save_path = os.path.join(save_folder, jpg.split('.')[0] + ext)

            # Load the input image.
            image = mp.Image.create_from_file(jpg_path)
            # Detect face landmarks from the input image.
            detection_result = detector.detect(image)
            # Process the detection result. In this case, visualize it.
            annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
            # print(annotated_image.shape)
            cv2.imwrite(save_path, annotated_image[:, :, ::-1])