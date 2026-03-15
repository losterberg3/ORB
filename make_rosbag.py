import rclpy
import rosbag2_py
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, CompressedImage, PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from rclpy.serialization import serialize_message
from std_msgs.msg import Header
import pandas as pd
import numpy as np
import os
import cv2
import bisect
import shutil

# --- CONFIG ---
CSV_PATH = os.path.abspath('/home/larsosterberg/msl/orb_ws/src/ORB_SLAM3/t6_orb.csv')
RGB_DIR = os.path.abspath('/home/larsosterberg/msl/orb_ws/euroc/ORBSLAM_DATA6/rgb')
DEPTH_DIR = os.path.abspath('/home/larsosterberg/msl/orb_ws/euroc/ORBSLAM_DATA6/depth')
OUTPUT_BAG_NAME = os.path.abspath('/home/larsosterberg/msl/orb_ws/src/ORB_SLAM3/t6_orb')

def create_synchronized_bag():
    # 1. Load SLAM/Splat Data
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return
    
    print(f"Loading CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    
    # 2. Pre-index available images (30 FPS source)
    print("Indexing RGB images for nearest-neighbor matching...")
    # Get all .png files and convert their filenames to floats for comparison
    image_files = sorted([f for f in os.listdir(RGB_DIR) if f.endswith('.png')])
    if not image_files:
        print(f"Error: No images found in {RGB_DIR}")
        return
    
    image_ts_list = [float(f.replace('.png', '')) for f in image_files]

    # 3. Setup ROS Bag Writer
    if os.path.exists(OUTPUT_BAG_NAME):
        shutil.rmtree(OUTPUT_BAG_NAME)

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=OUTPUT_BAG_NAME, storage_id='sqlite3'), 
                rosbag2_py.ConverterOptions('', ''))

    topics = [
        ('/camera/color/image_raw/compressed', 'sensor_msgs/msg/CompressedImage'),
        ('/camera/aligned_depth_to_color/image_raw', 'sensor_msgs/msg/Image'),
        ('/visual_slam/tracking/odometry', 'geometry_msgs/msg/PoseStamped'),
        ('/visual_slam/mapping/point_cloud', 'sensor_msgs/msg/PointCloud2')
    ]
    
    for name, type_name in topics:
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=type_name, serialization_format='cdr'))

    # 4. Process by Timestamps in CSV
    pose_df = df[df['type'] == 'P'].copy()
    print(f"Starting synchronization for {len(pose_df)} poses...")

    for idx, p in pose_df.iterrows():
        # Target timestamp from your 1 FPS reconstruction
        ts_float = float(p['timestamp'])
        
        # --- NEAREST NEIGHBOR SEARCH ---
        # Find the image timestamp closest to ts_float
        pos = bisect.bisect_left(image_ts_list, ts_float)
        if pos == 0:
            best_ts = image_ts_list[0]
            best_idx = 0
        elif pos == len(image_ts_list):
            best_ts = image_ts_list[-1]
            best_idx = len(image_ts_list) - 1
        else:
            before = image_ts_list[pos - 1]
            after = image_ts_list[pos]
            if (ts_float - before) < (after - ts_float):
                best_ts = before
                best_idx = pos - 1
            else:
                best_ts = after
                best_idx = pos
        
        # Check if the match is reasonably close (e.g., within 0.1s)
        if abs(ts_float - best_ts) > 0.1:
            print(f"Warning: Large gap ({abs(ts_float - best_ts):.4f}s) for CSV TS {ts_float}")

        actual_filename = image_files[best_idx]
        
        # Define ROS timestamp (ns) and Header
        ts_ns = int(ts_float * 1e9)
        header = Header()
        header.stamp.sec = int(ts_float)
        header.stamp.nanosec = int((ts_float - int(ts_float)) * 1e9)
        header.frame_id = "world"

        # A. LOAD RGB
        rgb_path = os.path.join(RGB_DIR, actual_filename)
        cv_img = cv2.imread(rgb_path)
        if cv_img is not None:
            comp_msg = CompressedImage()
            comp_msg.header = header
            comp_msg.format = "jpeg"
            comp_msg.data = np.array(cv2.imencode('.jpg', cv_img)[1]).tobytes()
            writer.write('/camera/color/image_raw/compressed', serialize_message(comp_msg), ts_ns)

        # B. LOAD DEPTH
        depth_path = os.path.join(DEPTH_DIR, actual_filename)
        if os.path.exists(depth_path):
            depth_cv = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if depth_cv is not None:
                depth_msg = Image()
                depth_msg.header = header
                depth_msg.height, depth_msg.width = depth_cv.shape
                depth_msg.encoding = "16UC1"
                depth_msg.step = depth_msg.width * 2
                depth_msg.data = depth_cv.tobytes()
                writer.write('/camera/aligned_depth_to_color/image_raw', serialize_message(depth_msg), ts_ns)

        # C. POSE
        pose = PoseStamped()
        pose.header = header
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = float(p['x']), float(p['y']), float(p['z'])
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = \
            float(p['qx']), float(p['qy']), float(p['qz']), float(p['qw'])
        writer.write('/visual_slam/tracking/odometry', serialize_message(pose), ts_ns)

        # D. POINT CLOUD
        # Match all 'M' points for this specific exact timestamp in CSV
        m_rows = df[(df['timestamp'] == p['timestamp']) & (df['type'] == 'M')]
        if not m_rows.empty:
            pts = m_rows[['x', 'y', 'z']].values.astype(np.float32)
            cloud_msg = pc2.create_cloud_xyz32(header, pts)
            writer.write('/visual_slam/mapping/point_cloud', serialize_message(cloud_msg), ts_ns)

        if idx % 50 == 0:
            print(f"Processed {idx} frames... (Mapped {ts_float} -> {actual_filename})")

    print(f"Process complete. Bag created: {OUTPUT_BAG_NAME}")

if __name__ == "__main__":
    create_synchronized_bag()