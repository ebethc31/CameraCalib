import pyrealsense2 as rs

# 1. Create a pipeline
pipeline = rs.pipeline()

# 2. Start the pipeline and configure the stream(s)
# Note: Resolution affects the principal point (cx, cy) and focal length (fx, fy) values
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(config)

# 3. Get the stream profile and then the intrinsics
color_stream_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
intrinsics = color_stream_profile.get_intrinsics()

# 4. Access the intrinsic parameters
print(f"Width: {intrinsics.width}")
print(f"Height: {intrinsics.height}")
print(f"Principal Point (cx, cy): ({intrinsics.ppx}, {intrinsics.ppy})")
print(f"Focal Length (fx, fy): ({intrinsics.fx}, {intrinsics.fy})")
print(f"Distortion Model: {intrinsics.model}")
print(f"Distortion Coefficients: {intrinsics.coeffs}")

# 5. Stop the pipeline
pipeline.stop()
