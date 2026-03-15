import cv2
import numpy as np
import os
import glob

# --- 1. SETUP PATHS ---
base_path = "/home/larsosterberg/msl/orb_ws/euroc/mav0/"
cam0_path = os.path.join(base_path, "cam0/data/")
cam1_path = os.path.join(base_path, "cam1/data/")
dep0_path = os.path.join(base_path, "dep0/data/")
os.makedirs(dep0_path, exist_ok=True)

# --- 2. CAMERA CALIBRATION (From your YAML) ---
width, height = 752, 480
K1 = np.array([[458.654, 0, 367.215], [0, 457.296, 248.375], [0, 0, 1]])
D1 = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05])

K2 = np.array([[457.587, 0, 379.999], [0, 456.134, 255.238], [0, 0, 1]])
D2 = np.array([-0.28368365, 0.07451284, -0.00010473, -3.55590700e-05])

# Rotation and Translation from Camera 1 to Camera 2
R = np.array([[0.999997256, -0.002317135, -0.000343393],
              [0.002312067, 0.999898048, -0.014090668],
              [0.000376008, 0.014089835, 0.999900662]])
T = np.array([0.110074137, -0.000156612, 0.000889382])

# --- 3. RECTIFICATION SETUP ---
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (width, height), R, T)
map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (width, height), cv2.CV_32FC1)
map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (width, height), cv2.CV_32FC1)

# --- 4. STEREO MATCHER & WLS FILTER SETUP ---
blockSize = 11
left_matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64, 
    blockSize=blockSize,
    P1=8 * 1 * blockSize**2,
    P2=32 * 1 * blockSize**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2
)

# Right matcher is required for the WLS filter to check for consistency
right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)

# WLS Filter parameters: Lambda controls smoothness, Sigma controls edge sensitivity
wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=left_matcher)
wls_filter.setLambda(8000.0)
wls_filter.setSigmaColor(1.5)

# --- 5. PROCESS LOOP ---
left_images = sorted(glob.glob(os.path.join(cam0_path, "*.png")))
baseline = T[0] 
fx = P1[0, 0]   

print(f"Generating Filtered Depth for {len(left_images)} frames...")

for l_path in left_images:
    filename = os.path.basename(l_path)
    r_path = os.path.join(cam1_path, filename)
    if not os.path.exists(r_path): continue

    # Load and Rectify
    imgL = cv2.remap(cv2.imread(l_path, 0), map1x, map1y, cv2.INTER_LINEAR)
    imgR = cv2.remap(cv2.imread(r_path, 0), map2x, map2y, cv2.INTER_LINEAR)

    # Compute disparities
    disparity_left = left_matcher.compute(imgL, imgR)
    disparity_right = right_matcher.compute(imgR, imgL)
    
    # Apply WLS Filter
    filtered_disp = wls_filter.filter(disparity_left, imgL, disparity_map_right=disparity_right)
    
    # Convert to float and scale back (OpenCV scales by 16 internally)
    final_disp = filtered_disp.astype(np.float32) / 16.0
    
    # Calculate Depth
    final_disp[final_disp <= 0] = 0.1 # Avoid div by zero
    depth = (fx * baseline) / final_disp
    
    # Clean up outliers
    depth[depth > 10] = 0
    depth[depth < 0] = 0
    
    # Save as 16-bit PNG (mm)
    cv2.imwrite(os.path.join(dep0_path, filename), (depth * 1000).astype(np.uint16))

print(f"Done! Check the results in {dep0_path}")