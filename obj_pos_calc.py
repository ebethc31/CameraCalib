import numpy as np

# -----------------------------------------------------------
# 1. INPUTS YOU MUST FILL IN
# -----------------------------------------------------------

# Bounding box distances you provided
top_px     = 150
bottom_px  = 106
left_px    = 318
right_px   = 202

# Image dimensions
img_w = 640
img_h = 480

# ---- Camera intrinsics (example values, replace!) ----
fx = 605.49938   # focal length in x (pixels)
fy = 605.49938   # focal length in y (pixels)
cx = img_w / 2   # principal point x
cy = img_h / 2   # principal point y

H_real = 0.29  # Real object height in meters (e.g., 15 cm)
# ---- Depth estimate (meters) from camera to object ----
bbox_height = img_h - top_px - bottom_px
Z = (fy * H_real) / bbox_height
print("Estimated Z from object size:", Z)


# ---- Hand-eye calibration (camera → robot) ----
R_cam_to_robot = np.array([
    [ 0.98843447,  0.09635366, -0.11710369],
    [-0.11950864,  0.97028885, -0.21037404],
    [ 0.09335409,  0.22193585,  0.97058204]
])

t_cam_to_robot = np.array([0.156585, 0.05842639, -0.01422406])  

# ---- Robot TCP position in robot frame ----
TCP_robot = np.array([0.0, 0.0, 0.0])  # meters


# -----------------------------------------------------------
# 2. COMPUTE BOUNDING BOX CENTER IN PIXELS
# -----------------------------------------------------------
bbox_width  = img_w - left_px - right_px
bbox_height = img_h - top_px - bottom_px

x_center = left_px + bbox_width / 2
y_center = top_px + bbox_height / 2

print("Bounding box center (px):", x_center, y_center)


# -----------------------------------------------------------
# 3. BACK-PROJECT PIXELS → CAMERA COORDINATES
# -----------------------------------------------------------
Xc = (x_center - cx) * Z / fx
Yc = (y_center - cy) * Z / fy
Zc = Z

P_camera = np.array([Xc, Yc, Zc])
print("Object in CAMERA frame:", P_camera)


# -----------------------------------------------------------
# 4. TRANSFORM CAMERA → ROBOT COORDINATES
# -----------------------------------------------------------
P_robot = R_cam_to_robot @ P_camera + t_cam_to_robot
print("Object in ROBOT frame:", P_robot)


# -----------------------------------------------------------
# 5. TCP → OBJECT DISTANCE
# -----------------------------------------------------------
distance_vector = P_robot - TCP_robot
distance = np.linalg.norm(distance_vector)

print("Vector from TCP to object:", distance_vector)
print("Distance (m):", distance)
