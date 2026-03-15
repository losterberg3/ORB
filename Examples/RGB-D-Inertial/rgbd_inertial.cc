#include<iostream>
#include<algorithm>
#include<fstream>
#include<iomanip>
#include<chrono>
#include <ctime>
#include <sstream>
#include <opencv2/core/core.hpp>
#include<System.h>
#include "ImuTypes.h"

using namespace std;

// Updated for RGB-D association file
void LoadImages(const string &strPathRGB, const string &strPathD, const string &strPathAssoc,
                vector<string> &vstrImageRGB, vector<string> &vstrImageD, vector<double> &vTimeStamps);

// Updated for your IMU text format
void LoadIMU(const string &strImuPath, vector<double> &vTimeStamps, vector<cv::Point3f> &vAcc, vector<cv::Point3f> &vGyro);

int main(int argc, char **argv)
{
    if(argc < 5)
    {
        cerr << endl << "Usage: ./rgbd_inertial path_to_vocabulary path_to_settings path_to_sequence_folder path_to_imu_file" << endl;
        return 1;
    }

    // Load Data
    vector<string> vstrImageRGB;
    vector<string> vstrImageD;
    vector<double> vTimestampsCam;
    vector<cv::Point3f> vAcc, vGyro;
    vector<double> vTimestampsImu;

    string pathSeq(argv[3]);
    string pathImu(argv[4]);
    string pathAssoc = pathSeq + "/associations.txt";
    string pathRGB = pathSeq + "/rgb";
    string pathD = pathSeq + "/depth";

    cout << "Loading data..." << endl;
    LoadImages(pathRGB, pathD, pathAssoc, vstrImageRGB, vstrImageD, vTimestampsCam);
    LoadIMU(pathImu, vTimestampsImu, vAcc, vGyro);

    if(vstrImageRGB.empty() || vTimestampsImu.empty())
    {
        cerr << "ERROR: Failed to load images or IMU." << endl;
        return 1;
    }

    // Create SLAM system
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::IMU_RGBD, true);

    int nImages = vstrImageRGB.size();
    int first_imu = 0;
    while(vTimestampsImu[first_imu] <= vTimestampsCam[0])
        first_imu++;
    first_imu--; 

    vector<ORB_SLAM3::IMU::Point> vImuMeas;
    cv::Mat imRGB, imD;

    cout << "Start processing sequence..." << endl;

    for(int ni=0; ni<nImages; ni++)
    {
        imRGB = cv::imread(vstrImageRGB[ni], cv::IMREAD_UNCHANGED);
        imD = cv::imread(vstrImageD[ni], cv::IMREAD_UNCHANGED);
        double tframe = vTimestampsCam[ni];

        if(imRGB.empty() || imD.empty()) {
            cerr << "Failed to load image at: " << vstrImageRGB[ni] << endl;
            continue;
        }

        // Gather IMU measurements since last frame
        vImuMeas.clear();
        while(vTimestampsImu[first_imu] <= tframe)
        {
            vImuMeas.push_back(ORB_SLAM3::IMU::Point(vAcc[first_imu].x, vAcc[first_imu].y, vAcc[first_imu].z,
                                                     vGyro[first_imu].x, vGyro[first_imu].y, vGyro[first_imu].z,
                                                     vTimestampsImu[first_imu]));
            first_imu++;
        }

        // --- TRACKING ---
        SLAM.TrackRGBD(imRGB, imD, tframe, vImuMeas);
    }

    SLAM.Shutdown();
    SLAM.SaveTrajectoryTUM("CameraTrajectory.txt");

    return 0;
}

void LoadImages(const string &strPathRGB, const string &strPathD, const string &strPathAssoc,
                vector<string> &vstrImageRGB, vector<string> &vstrImageD, vector<double> &vTimeStamps)
{
    ifstream f;
    f.open(strPathAssoc.c_str());
    while(!f.eof())
    {
        string s;
        getline(f,s);
        if(!s.empty())
        {
            stringstream ss;
            ss << s;
            double t;
            string sRGB, sD;
            ss >> t >> sRGB >> t >> sD; // Assumes: timestamp path_rgb timestamp path_depth
            vTimeStamps.push_back(t);
            vstrImageRGB.push_back(strPathRGB + "/../" + sRGB);
            vstrImageD.push_back(strPathD + "/../" + sD);
        }
    }
}

void LoadIMU(const string &strImuPath, vector<double> &vTimeStamps, vector<cv::Point3f> &vAcc, vector<cv::Point3f> &vGyro)
{
    ifstream f;
    f.open(strImuPath.c_str());
    while(!f.eof())
    {
        string s;
        getline(f,s);
        if(!s.empty() && s[0] != '#')
        {
            stringstream ss;
            ss << s;
            double t, gx, gy, gz, ax, ay, az;
            ss >> t >> gx >> gy >> gz >> ax >> ay >> az;
            vTimeStamps.push_back(t);
            vAcc.push_back(cv::Point3f(ax, ay, az));
            vGyro.push_back(cv::Point3f(gx, gy, gz));
        }
    }
}