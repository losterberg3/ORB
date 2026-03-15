#!/bin/bash

LD_PRELOAD=$HOME/msl/orb_ws/src/ORB_SLAM3/Thirdparty/DBoW2/lib/libDBoW2.so \
xvfb-run -a -s "-screen 0 1024x768x24" \
./Examples/RGB-D-Inertial/rgbd_inertial \
Vocabulary/ORBvoc.txt \
Examples/RGB-D-Inertial/RealSense_D455.yaml \
~/msl/orb_ws/euroc/ORBSLAM_DATA6 \
~/msl/orb_ws/euroc/ORBSLAM_DATA6/imu.txt
