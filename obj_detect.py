from xarm.wrapper import XArmAPI  
import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time


# -------------------------------
# Robot Initialization
# -------------------------------
arm = XArmAPI('192.168.1.235')

arm.motion_enable(enable=True)
arm.set_mode(0)
arm.set_state(0)
arm.set_gripper_enable(True)

print("Current robot pose:", arm.get_position())

# -------------------------------
# Parameters
# -------------------------------
CHESSBOARD_SIZE = (7, 9)
OUTPUT_DIRECTORY = '/home/robot/Code/camera_calibratin/obj_detect'
ROBOT_POSE_FILE = '/home/robot/Code/camera_calibratin/robot_poses_obj_detect.txt'
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
SETTLE_TIME = 1.5      # seconds to wait after robot movement
DETECT_TIMEOUT = 8.0   # max time to wait for chessboard per pose

# Create output folder
os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)


# -------------------------------
# Load robot poses
# -------------------------------
poses = []
with open(ROBOT_POSE_FILE, 'r') as f:
    for line in f:
        nums = line.strip().split()
        if len(nums) == 6:
            pose = list(map(float, nums))
            poses.append(pose)

print(f"Loaded {len(poses)} robot poses.")


# -------------------------------
# Start RealSense
# -------------------------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, IMAGE_WIDTH, IMAGE_HEIGHT, rs.format.bgr8, 30)
pipeline.start(config)


try:
    for idx, pose in enumerate(poses):

        print(f"\n---- Moving to pose {idx+1}/{len(poses)} ----")
        print("Pose:", pose)

        # Move robot (blocking)
        code = arm.set_position(*pose, speed=70, mvacc=1000, wait=True)
        if code != 0:
            print("Robot move error:", code)
            continue

        # Let vibrations settle
        time.sleep(SETTLE_TIME)


        start_time = time.time()
        chessboard_found = False

        while time.time() - start_time < DETECT_TIMEOUT:

            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

           
            cv2.imshow("Calibration", frame)
            cv2.waitKey(1)

            img_path = os.path.join(
                OUTPUT_DIRECTORY, f"object_pos{idx}.jpg"
            )
            cv2.imwrite(img_path, frame)
            break


finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print(f"\nFinished. Total images captured: {idx}")