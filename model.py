import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# --- 1. Frame Drawing Function (Same) ---
def draw_frame(ax, T, label, scale=0.1, color=('r', 'g', 'b'), fontsize=14):
    """Draws a 3D coordinate frame (X, Y, Z axes) based on a 4x4 T matrix."""
    origin = T[:3, 3]
    x_vec, y_vec, z_vec = T[:3, 0], T[:3, 1], T[:3, 2]

    ax.quiver(origin[0], origin[1], origin[2], x_vec[0], x_vec[1], x_vec[2],
              length=scale, color=color[0], arrow_length_ratio=0.15, linewidth=2)
    ax.quiver(origin[0], origin[1], origin[2], y_vec[0], y_vec[1], y_vec[2],
              length=scale, color=color[1], arrow_length_ratio=0.15, linewidth=2)
    ax.quiver(origin[0], origin[1], origin[2], z_vec[0], z_vec[1], z_vec[2],
              length=scale, color=color[2], arrow_length_ratio=0.15, linewidth=2)
              
    ax.text(origin[0] + scale, origin[1] + scale, origin[2] + scale,
            label, color='k', fontsize=fontsize, fontweight='bold')

# --- 2. D-H and Transformation Functions (Same) ---
def dh_transform(theta, d, alpha, a):
    """Computes the 4x4 Homogeneous Transformation Matrix T_i-1_i using Standard D-H."""
    T = np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha),  np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta),  np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0,              np.sin(alpha),                  np.cos(alpha),                 d],
        [0,              0,                              0,                             1]
    ])
    return T

def Tl(x, y, z):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T

# --- 3. UFACTORY xArm 850 Kinematics (Same) ---
DH_PARAMS = [
    [0,   0.364,  90,  0.0  ], # J1
    [90,  0.0,   180,  0.390], # J2
    [90,  0.0,   -90,  0.150], # J3
    [0,   0.426,  -90,  0.0  ], # J4
    [0,   0.0,    90,  0.0  ], # J5
    [0,   0.090,  0,    0.0  ]  # J6 (TCP)
]
q = np.deg2rad([90, 0, 0, 0, 0, 0]) 

T_frames = [np.eye(4)] 
current_T = np.eye(4)
for i in range(6):
    T_i_1_i = dh_transform(q[i] + np.deg2rad(DH_PARAMS[i][0]), DH_PARAMS[i][1], np.deg2rad(DH_PARAMS[i][2]), DH_PARAMS[i][3])
    current_T = current_T @ T_i_1_i
    T_frames.append(current_T)

T_W_TCP = T_frames[6]

# Tool Frames (Gripper and Camera) - Same
T_TCP_G = Tl(0.0, 0.0, 0.1)
T_W_G = T_W_TCP @ T_TCP_G

R_y_90 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]) 
T_TCP_C = np.eye(4)
T_TCP_C[:3, :3] = R_y_90
T_TCP_C[:3, 3] = [0.0, 0.05, 0.05]
T_W_C = T_W_TCP @ T_TCP_C

# --- 4. Checkerboard Frame and Plane Visualization (MODIFIED) ---

# 4.1 Define Checkerboard Dimensions and Position
CB_SIZE_X = 0.1524  # Width of the checkerboard (along its X-axis) in meters
CB_SIZE_Y = 0.22098  # Height of the checkerboard (along its Y-axis) in meters
CB_Z_HEIGHT = 0.00 # Height off the ground (for visualization)

# 4.2 Define the Geometric Center of the Board in World Frame
# This is where the board is physically located in the workspace
CB_GEOMETRIC_CENTER = [0.6, 0.0, 0.0]



# --- Calculate the origin for the Top-Left Frame (Same) ---
CB_SIZE_X = 0.3  # Width of the checkerboard (along its X-axis) in meters
CB_SIZE_Y = 0.3  # Height of the checkerboard (along its Y-axis) in meters
CB_ORIGIN_X = CB_GEOMETRIC_CENTER[0] - (CB_SIZE_X / 2)
CB_ORIGIN_Y = CB_GEOMETRIC_CENTER[1] + (CB_SIZE_Y / 2)
CB_ORIGIN_Z = CB_GEOMETRIC_CENTER[2]

# --- APPLY 180 DEGREE ROTATION ABOUT X-AXIS HERE (Flips Z Downwards) ---
# 1. Define the Rotation Matrix R_x_180
R_x_180 = np.array([
    [1, 0, 0],
    [0, -1, 0],
    [0, 0, -1]
])

# 2. Initialize T_W_CB and apply the rotation and translation
T_W_CB = np.eye(4)
T_W_CB[:3, :3] = R_x_180  # <-- Rotation applied
T_W_CB[:3, 3] = [CB_ORIGIN_X, CB_ORIGIN_Y, CB_ORIGIN_Z] # <-- Translation applied

# 4.3 Function to generate the checkerboard surface coordinates
# NOTE: The coordinates must be adjusted to account for the flipped Y-axis,
# so the Y coordinates now go from 0 to size_y (positive direction is 'into' the board).
def create_checkerboard_plane(T_W_CB, size_x, size_y):
    # Vertices relative to the TOP-LEFT origin (0, 0)
    # X-axis goes from 0 to size_x
    # Y-axis now goes from 0 to size_y (into the board, as the frame is flipped)
    x = np.linspace(0, size_x, 2)
    y = np.linspace(0, size_y, 2)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X) + CB_Z_HEIGHT # Z height remains small, positive

    # Transform the local vertices to World coordinates
    coords_local = np.vstack([X.flatten(), Y.flatten(), Z.flatten(), np.ones(4)])
    coords_world = T_W_CB @ coords_local
    
    X_world = coords_world[0].reshape(X.shape)
    Y_world = coords_world[1].reshape(Y.shape)
    Z_world = coords_world[2].reshape(Z.shape)
    
    return X_world, Y_world, Z_world

# --- 5. Plotting ---


X_cb, Y_cb, Z_cb = create_checkerboard_plane(T_W_CB, CB_SIZE_X, CB_SIZE_Y)

fig = plt.figure(figsize=(15, 12))
ax = fig.add_subplot(111, projection='3d')
axis_scale = 0.15 
label_fontsize = 14 

# Draw the Checkerboard Plane
ax.plot_surface(X_cb, Y_cb, Z_cb, color='silver', alpha=0.5, 
                edgecolor='black', linewidth=1.5, label='Checkerboard Plane')
# Draw the Checkerboard Frame: Now clearly originating from the top-left corner
draw_frame(ax, T_W_CB, label='{CB}', scale=axis_scale * 0.8, color=('darkred', 'darkgreen', 'darkblue'), fontsize=label_fontsize)

# Draw the Robot Frames
draw_frame(ax, T_frames[0], label='{B}', scale=axis_scale * 1.5, color=('r', 'g', 'b'), fontsize=label_fontsize)
draw_frame(ax, T_W_TCP, label='{T}', scale=axis_scale, color=('r', 'g', 'b'), fontsize=label_fontsize)
draw_frame(ax, T_W_C, label='{Camera}', scale=axis_scale * 0.7, color=('blue', 'green', 'red'), fontsize=label_fontsize * 0.8)

# Draw Intermediate Frames (J1 to J5)
#or i in range(1, 6):
 #  draw_frame(ax, T_frames[i], label=f'{{J{i}}}', scale=axis_scale * 0.5, color=('gray', 'gray', 'gray'), fontsize=label_fontsize * 0.7)

# Plot the Serial Kinematic Chain (Links)
points = [T[:3, 3] for T in T_frames]
link_coords = np.array(points)

ax.plot(link_coords[:, 0], link_coords[:, 1], link_coords[:, 2],
        'k-', linewidth=5, label='xArm 850 Links')

# --- 6. Customizing the Plot ---

ax.set_xlabel('X (m)', fontsize=18)
ax.set_ylabel('Y (m)', fontsize=18)
ax.set_zlabel('Z (m)', fontsize=18)
ax.set_title('Hand-Eye Calibration Setup: Checkerboard Top-Left Origin', fontsize=22, fontweight='bold')

max_range = 1.0 
ax.set_xlim([-max_range, max_range])
ax.set_ylim([-max_range, max_range])
ax.set_zlim([0, max_range]) 

ax.set_box_aspect([1, 1, 1])
ax.legend(fontsize=12)
plt.show()