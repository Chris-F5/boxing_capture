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

#model_path = '/home/chris/r/boxing_cap/pose_landmarker_lite.task'
model_path = '/home/chris/r/boxing_cap/pose_landmarker_full.task'
video_path = '/home/chris/r/boxing_cap/anthony_joshua.mp4'
output_path = './output.mp4'
pose_path = './anthony_joshua.pkl'

with open(pose_path, 'rb') as f:
    pose = pickle.load(f)

# options https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python#configuration_options

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

# Create a pose landmarker instance with the live stream mode:
latest_result = None
def print_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result
    print('pose landmarker result: {}'.format(result))

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

with PoseLandmarker.create_from_options(options) as landmarker:
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print(f"Webcam {cam_port} is not available.")
        exit(1)

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))


    while True:
        ret, frame = cam.read()
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        timestamp_ms = cam.get(cv2.CAP_PROP_POS_MSEC)
        print(timestamp_ms)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

        landmarker.detect_async(mp_image, int(timestamp_ms))
        #pose_landmarker_result = landmarker.detect_for_video(mp_image, int(timestamp_ms))
        if latest_result != None:
            annotated_image = draw_landmarks_on_image(mp_image.numpy_view(), latest_result)
        else:
            annotated_image = mp_image.numpy_view()
        annotated_image = draw_landmarks_on_image(annotated_image, pose)
        #cv2.imshow('MJPEG Capture', annotated_image)

    cam.release()

print("DONE")
