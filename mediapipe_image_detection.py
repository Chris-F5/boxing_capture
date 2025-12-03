import mediapipe as mp
import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe import solutions
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
import pickle

def draw_landmarks_on_image(rgb_image, detection_result):
  pose_landmarks_list = detection_result.pose_landmarks
  annotated_image = np.copy(rgb_image)

  # Loop through the detected poses to visualize.
  for idx in range(len(pose_landmarks_list)):
    pose_landmarks = pose_landmarks_list[idx]

    # Draw the pose landmarks.
    pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    pose_landmarks_proto.landmark.extend([
      landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarks
    ])
    solutions.drawing_utils.draw_landmarks(
      annotated_image,
      pose_landmarks_proto,
      solutions.pose.POSE_CONNECTIONS,
      solutions.drawing_styles.get_default_pose_landmarks_style())
  return annotated_image

#image = cv2.imread('image.jpg')
#cv2.imwrite('output.png', image)

#model_path = '/home/chris/r/boxing_cap/pose_landmarker_lite.task'
model_path = '/home/chris/r/boxing_cap/pose_landmarker_full.task'
image_path = './anthony_joshua.png'
output_pkl_path = './output.pkl'

# IMAGE MODEL
# options https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python#configuration_options

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE)

with PoseLandmarker.create_from_options(options) as landmarker:
    image = mp.Image.create_from_file(image_path)
    detection_result = landmarker.detect(image)
    with open(output_pkl_path, 'wb') as f:
        pickle.dump(detection_result, f)
    annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
    cv2.imwrite('output.png', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
    #cv2_imshow(cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

print("DONE")
