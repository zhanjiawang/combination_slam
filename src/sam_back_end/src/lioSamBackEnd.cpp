#include <cmath>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include "Scancontext.h"
#include "sam_back_end/save_map.h"
#include "utility.h"

std::string m_package_path;
std::string program_path;

using namespace gtsam;

using symbol_shorthand::B;  // Bias  (ax,ay,az,gx,gy,gz)
using symbol_shorthand::G;  // GPS pose
using symbol_shorthand::V;  // Vel   (xdot,ydot,zdot)
using symbol_shorthand::X;  // Pose3 (x,y,z,r,p,y)

/*
 * A point cloud type that has 6D pose info ([x,y,z,roll,pitch,yaw] intensity is
 * time stamp)
 */
struct PointXYZIRPYT {
  PCL_ADD_POINT4D
  PCL_ADD_INTENSITY;  // preferred way of adding a XYZ+padding
  float roll;
  float pitch;
  float yaw;
  double time;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW  // make sure our new allocators are aligned
} EIGEN_ALIGN16;  // enforce SSE padding for correct memory alignment

POINT_CLOUD_REGISTER_POINT_STRUCT(
    PointXYZIRPYT,
    (float, x, x)(float, y, y)(float, z, z)(float, intensity, intensity)(
        float, roll, roll)(float, pitch, pitch)(float, yaw, yaw)(double, time,
                                                                 time))

typedef PointXYZIRPYT PointTypePose;

class mapOptimization : public ParamServer {
 public:
  // gtsam
  NonlinearFactorGraph gtSAMgraph;
  Values initialEstimate;
  Values optimizedEstimate;
  ISAM2 *isam;
  Values isamCurrentEstimate;
  Eigen::MatrixXd poseCovariance;

  ros::Publisher pubLaserCloudSurround;
  ros::Publisher pubLaserOdometryGlobal;
  ros::Publisher pubKeyPoses;
  ros::Publisher pubPath;
  ros::Publisher pubGnssPose;

  ros::Publisher pubHistoryKeyFrames;
  ros::Publisher pubIcpKeyFrames;
  ros::Publisher pubRecentKeyFrame;
  ros::Publisher pubLoopConstraintEdge;

  // 注意：Subscriber 必须声明在对应 Synchronizer 之前。
  // C++ 成员按声明逆序析构，Synchronizer 需要先于 Subscriber 析构，
  // 否则 disconnectAll() 会访问已析构 Subscriber 的 boost::mutex。
  shared_ptr<message_filters::Subscriber<nav_msgs::Odometry>> subOdom = nullptr;
  shared_ptr<message_filters::Subscriber<sensor_msgs::PointCloud2>> subCloud =
      nullptr;
  shared_ptr<message_filters::Synchronizer<syncOdomCloudPol>> syncSubOdomCloud =
      nullptr;

  shared_ptr<message_filters::Subscriber<sensor_msgs::NavSatFix>> subFix =
      nullptr;
  shared_ptr<message_filters::Subscriber<geometry_msgs::QuaternionStamped>>
      subHeading = nullptr;
  shared_ptr<message_filters::Synchronizer<syncFixHeadingPol>>
      syncSubFixHeading = nullptr;

  ros::Subscriber subGPS;
  ros::Subscriber subLoop;

  ros::ServiceServer srvSaveMap;

  std::deque<nav_msgs::Odometry> gpsQueue;

  vector<pcl::PointCloud<PointType>::Ptr> fullCloudKeyFrames;

  vector<pcl::PointCloud<PointType>::Ptr> rawCloudKeyFrames;

  pcl::PointCloud<PointType>::Ptr cloudKeyPoses3D;
  pcl::PointCloud<PointTypePose>::Ptr cloudKeyPoses6D;
  pcl::PointCloud<PointTypePose>::Ptr cloudKeyOdoms6D;
  pcl::PointCloud<PointType>::Ptr copy_cloudKeyPoses3D;
  pcl::PointCloud<PointTypePose>::Ptr copy_cloudKeyPoses6D;

  pcl::PointCloud<PointType>::Ptr laserCloudFullLast;
  pcl::PointCloud<PointType>::Ptr laserCloudFullLastDS;

  pcl::PointCloud<PointType>::Ptr laserCloudOri;
  pcl::PointCloud<PointType>::Ptr coeffSel;

  pcl::PointCloud<pcl::PointXYZ>::Ptr laserCloudGnssPose;

  map<int, pair<pcl::PointCloud<PointType>, pcl::PointCloud<PointType>>>
      laserCloudMapContainer;

  pcl::KdTreeFLANN<PointType>::Ptr kdtreeSurroundingKeyPoses;
  pcl::KdTreeFLANN<PointType>::Ptr kdtreeHistoryKeyPoses;

  pcl::VoxelGrid<PointType> downSizeFilterFull;
  pcl::VoxelGrid<PointType> downSizeFilterICP;
  pcl::VoxelGrid<PointType>
      downSizeFilterSurroundingKeyPoses;  // for surrounding key poses of
                                          // scan-to-map optimization

  ros::Time timeLaserInfoStamp;
  double timeLaserInfoCur;

  float poseTobeMapped[6];
  float odomTobeMapped[6];

  std::mutex mtx;
  std::mutex mtxLoopInfo;

  double timeExecuteLoop;
  double timePreviousLoop = 0;

  bool isDegenerate = false;
  cv::Mat matP;

  int laserCloudFullLastDSNum = 0;

  bool aLoopIsClosed = false;
  map<int, int> loopIndexContainer;  // from new to old
  vector<pair<int, int>> loopIndexQueue;
  vector<gtsam::Pose3> loopPoseQueue;
  vector<gtsam::noiseModel::Diagonal::shared_ptr> loopNoiseQueue;
  deque<std_msgs::Float64MultiArray> loopInfoVec;

  nav_msgs::Path globalPath;

  Eigen::Affine3f transPointAssociateToMap;
  Eigen::Affine3f incrementalOdometryAffineFront;
  Eigen::Affine3f incrementalOdometryAffineBack;

  // // loop detector
  SCManager scManager;

  mapOptimization() {
    ISAM2Params parameters;
    parameters.relinearizeThreshold = 0.1;
    parameters.relinearizeSkip = 1;
    isam = new ISAM2(parameters);

    pubKeyPoses = nh.advertise<sensor_msgs::PointCloud2>(
        "sam_back_end/mapping/trajectory", 1);
    pubLaserCloudSurround = nh.advertise<sensor_msgs::PointCloud2>(
        "sam_back_end/mapping/map_global", 1);
    pubLaserOdometryGlobal =
        nh.advertise<nav_msgs::Odometry>("sam_back_end/mapping/odometry", 1);
    pubPath = nh.advertise<nav_msgs::Path>("sam_back_end/mapping/path", 1);
    pubGnssPose =
        nh.advertise<sensor_msgs::PointCloud2>("sam_back_end/gnss_pose", 1);

    subOdom = std::make_shared<message_filters::Subscriber<nav_msgs::Odometry>>(
        nh, odomTopic, 10);
    subCloud =
        std::make_shared<message_filters::Subscriber<sensor_msgs::PointCloud2>>(
            nh, pointCloudTopic, 10);
    syncSubOdomCloud =
        std::make_shared<message_filters::Synchronizer<syncOdomCloudPol>>(
            syncOdomCloudPol(10), *subOdom, *subCloud);
    syncSubOdomCloud->registerCallback(
        boost::bind(&mapOptimization::laserCloudInfoHandler, this, _1, _2));

    subFix =
        std::make_shared<message_filters::Subscriber<sensor_msgs::NavSatFix>>(
            nh, "/fix", 10);
    subHeading = std::make_shared<
        message_filters::Subscriber<geometry_msgs::QuaternionStamped>>(
        nh, "/heading", 10);
    syncSubFixHeading =
        std::make_shared<message_filters::Synchronizer<syncFixHeadingPol>>(
            syncFixHeadingPol(10), *subFix, *subHeading);
    syncSubFixHeading->registerCallback(
        boost::bind(&mapOptimization::gpsHandler, this, _1, _2));

    subLoop = nh.subscribe<std_msgs::Float64MultiArray>(
        "sam_back_end/loop_closure_detection", 1,
        &mapOptimization::loopInfoHandler, this,
        ros::TransportHints().tcpNoDelay());

    srvSaveMap = nh.advertiseService("sam_back_end/save_map",
                                     &mapOptimization::saveMapService, this);

    pubHistoryKeyFrames = nh.advertise<sensor_msgs::PointCloud2>(
        "sam_back_end/mapping/icp_loop_closure_history_cloud", 1);
    pubIcpKeyFrames = nh.advertise<sensor_msgs::PointCloud2>(
        "sam_back_end/mapping/icp_loop_closure_corrected_cloud", 1);
    pubLoopConstraintEdge = nh.advertise<visualization_msgs::MarkerArray>(
        "/sam_back_end/mapping/loop_closure_constraints", 1);

    pubRecentKeyFrame = nh.advertise<sensor_msgs::PointCloud2>(
        "sam_back_end/mapping/cloud_registered", 1);

    downSizeFilterFull.setLeafSize(mappingSurfLeafSize, mappingSurfLeafSize,
                                   mappingSurfLeafSize);
    downSizeFilterICP.setLeafSize(loopingSurfLeafSize, loopingSurfLeafSize,
                                  loopingSurfLeafSize);
    downSizeFilterSurroundingKeyPoses.setLeafSize(
        surroundingKeyframeDensity, surroundingKeyframeDensity,
        surroundingKeyframeDensity);  // for surrounding key poses of
    // scan-to-map optimization

    allocateMemory();
  }

  void rotationToRPY(Eigen::Matrix3f &rotation, Eigen::Vector3f &rpy) {
    Eigen::Quaternionf quaternion(rotation);

    tf::Quaternion quaternionTf(quaternion.x(), quaternion.y(), quaternion.z(),
                                quaternion.w());
    double quaternionTfRoll, quaternionTfPitch, quaternionTfTYaw;
    tf::Matrix3x3(quaternionTf)
        .getRPY(quaternionTfRoll, quaternionTfPitch, quaternionTfTYaw);
    rpy[0] = quaternionTfRoll;
    rpy[1] = quaternionTfPitch;
    rpy[2] = quaternionTfTYaw;
  }

  void geometryQuaternionToRPY(geometry_msgs::Quaternion &geometryQuaternion,
                               Eigen::Vector3f &rpy) {
    tf::Quaternion quaternionTf;
    tf::quaternionMsgToTF(geometryQuaternion, quaternionTf);
    double quaternionTfRoll, quaternionTfPitch, quaternionTfTYaw;
    tf::Matrix3x3(quaternionTf)
        .getRPY(quaternionTfRoll, quaternionTfPitch, quaternionTfTYaw);
    rpy[0] = quaternionTfRoll;
    rpy[1] = quaternionTfPitch;
    rpy[2] = quaternionTfTYaw;
  }

  void geometryPoseToPose(geometry_msgs::Pose &geometryPose,
                          Eigen::Matrix4f &pose) {
    Eigen::Quaternionf quaternion(
        geometryPose.orientation.w, geometryPose.orientation.x,
        geometryPose.orientation.y, geometryPose.orientation.z);
    Eigen::Matrix3f rotation = quaternion.toRotationMatrix();
    Eigen::Vector3f translation =
        Eigen::Vector3f(geometryPose.position.x, geometryPose.position.y,
                        geometryPose.position.z);
    pose.block<3, 3>(0, 0) = rotation;
    pose.block<3, 1>(0, 3) = translation;
  }

  void pointPoseToPose(PointTypePose &pointPose, Eigen::Matrix4f &pose) {
    tf::Quaternion quaternionTf = tf::createQuaternionFromRPY(
        pointPose.roll, pointPose.pitch, pointPose.yaw);
    Eigen::Quaternionf quaternion(quaternionTf.w(), quaternionTf.x(),
                                  quaternionTf.y(), quaternionTf.z());
    Eigen::Matrix3f rotation = quaternion.toRotationMatrix();
    Eigen::Vector3f translation =
        Eigen::Vector3f(pointPose.x, pointPose.y, pointPose.z);
    pose.block<3, 3>(0, 0) = rotation;
    pose.block<3, 1>(0, 3) = translation;
  }

  //欧拉角和平移向量转变化矩阵
  void EulerTranslation2Matrix(float roll, float pitch, float yaw, float tx,
                               float ty, float tz, Eigen::Matrix4f &pose) {
    Eigen::AngleAxisf rollAngle(roll, Eigen::Vector3f::UnitX());
    Eigen::AngleAxisf pitchAngle(pitch, Eigen::Vector3f::UnitY());
    Eigen::AngleAxisf yawAngle(yaw, Eigen::Vector3f::UnitZ());

    Eigen::Matrix3f rotation =
        (yawAngle * pitchAngle * rollAngle).toRotationMatrix();

    Eigen::Vector3f translation = Eigen::Vector3f(tx, ty, tz);
    pose.block<3, 3>(0, 0) = rotation;
    pose.block<3, 1>(0, 3) = translation;
  }

  gtsam::Pose3 pclPointTogtsamPose3(PointTypePose thisPoint) {
    return gtsam::Pose3(
        gtsam::Rot3::RzRyRx(double(thisPoint.roll), double(thisPoint.pitch),
                            double(thisPoint.yaw)),
        gtsam::Point3(double(thisPoint.x), double(thisPoint.y),
                      double(thisPoint.z)));
  }

  gtsam::Pose3 trans2gtsamPose(float transformIn[]) {
    return gtsam::Pose3(
        gtsam::Rot3::RzRyRx(transformIn[0], transformIn[1], transformIn[2]),
        gtsam::Point3(transformIn[3], transformIn[4], transformIn[5]));
  }

  Eigen::Affine3f pclPointToAffine3f(PointTypePose thisPoint) {
    return pcl::getTransformation(thisPoint.x, thisPoint.y, thisPoint.z,
                                  thisPoint.roll, thisPoint.pitch,
                                  thisPoint.yaw);
  }

  Eigen::Affine3f trans2Affine3f(float transformIn[]) {
    return pcl::getTransformation(transformIn[3], transformIn[4],
                                  transformIn[5], transformIn[0],
                                  transformIn[1], transformIn[2]);
  }

  PointTypePose trans2PointTypePose(float transformIn[]) {
    PointTypePose thisPose6D;
    thisPose6D.x = transformIn[3];
    thisPose6D.y = transformIn[4];
    thisPose6D.z = transformIn[5];
    thisPose6D.roll = transformIn[0];
    thisPose6D.pitch = transformIn[1];
    thisPose6D.yaw = transformIn[2];
    return thisPose6D;
  }

  void allocateMemory() {
    cloudKeyPoses3D.reset(new pcl::PointCloud<PointType>());
    cloudKeyPoses6D.reset(new pcl::PointCloud<PointTypePose>());
    cloudKeyOdoms6D.reset(new pcl::PointCloud<PointTypePose>());
    copy_cloudKeyPoses3D.reset(new pcl::PointCloud<PointType>());
    copy_cloudKeyPoses6D.reset(new pcl::PointCloud<PointTypePose>());
    laserCloudGnssPose.reset(new pcl::PointCloud<pcl::PointXYZ>());

    kdtreeSurroundingKeyPoses.reset(new pcl::KdTreeFLANN<PointType>());
    kdtreeHistoryKeyPoses.reset(new pcl::KdTreeFLANN<PointType>());

    laserCloudFullLast.reset(new pcl::PointCloud<PointType>());
    laserCloudFullLastDS.reset(new pcl::PointCloud<PointType>());

    laserCloudOri.reset(new pcl::PointCloud<PointType>());
    coeffSel.reset(new pcl::PointCloud<PointType>());

    for (int i = 0; i < 6; ++i) {
      poseTobeMapped[i] = 0;
      odomTobeMapped[i] = 0;
    }

    matP = cv::Mat(6, 6, CV_32F, cv::Scalar::all(0));
  }

  void laserCloudInfoHandler(const nav_msgs::OdometryConstPtr &odom_msg,
                             const sensor_msgs::PointCloud2ConstPtr &pcd_msg) {
    // extract time stamp
    timeLaserInfoStamp = pcd_msg->header.stamp;
    timeLaserInfoCur =
        ros::Time::now().toSec();  // pcd_msg->header.stamp.toSec();

    // extract info and feature cloud
    pcl::fromROSMsg(*pcd_msg, *laserCloudFullLast);

    std::lock_guard<std::mutex> lock(mtx);

    static double timeLastProcessing = -1;
    if (timeLaserInfoCur - timeLastProcessing >= mappingProcessInterval) {
      timeLastProcessing = timeLaserInfoCur;

      downsampleCurrentScan();

      if (cloudKeyOdoms6D->size() == 0) {
        Eigen::Vector3f currentOdomRPY = Eigen::Vector3f::Zero();
        geometry_msgs::Quaternion currentOdomGeometryQuaternion =
            odom_msg->pose.pose.orientation;
        geometryQuaternionToRPY(currentOdomGeometryQuaternion, currentOdomRPY);
        poseTobeMapped[0] = currentOdomRPY[0];
        poseTobeMapped[1] = currentOdomRPY[1];
        poseTobeMapped[2] = currentOdomRPY[2];
        poseTobeMapped[3] = odom_msg->pose.pose.position.x;
        poseTobeMapped[4] = odom_msg->pose.pose.position.y;
        poseTobeMapped[5] = odom_msg->pose.pose.position.z;

        odomTobeMapped[0] = currentOdomRPY[0];
        odomTobeMapped[1] = currentOdomRPY[1];
        odomTobeMapped[2] = currentOdomRPY[2];
        odomTobeMapped[3] = odom_msg->pose.pose.position.x;
        odomTobeMapped[4] = odom_msg->pose.pose.position.y;
        odomTobeMapped[5] = odom_msg->pose.pose.position.z;
      } else {
        Eigen::Matrix4f currentOdomPose = Eigen::Matrix4f::Identity();
        geometry_msgs::Pose currentOdomGeometryPose = odom_msg->pose.pose;
        geometryPoseToPose(currentOdomGeometryPose, currentOdomPose);

        Eigen::Vector3f currentOdomRPY = Eigen::Vector3f::Zero();
        geometry_msgs::Quaternion currentOdomGeometryQuaternion =
            odom_msg->pose.pose.orientation;
        geometryQuaternionToRPY(currentOdomGeometryQuaternion, currentOdomRPY);
        odomTobeMapped[0] = currentOdomRPY[0];
        odomTobeMapped[1] = currentOdomRPY[1];
        odomTobeMapped[2] = currentOdomRPY[2];
        odomTobeMapped[3] = odom_msg->pose.pose.position.x;
        odomTobeMapped[4] = odom_msg->pose.pose.position.y;
        odomTobeMapped[5] = odom_msg->pose.pose.position.z;

        Eigen::Matrix4f previousOdomPose = Eigen::Matrix4f::Identity();
        pointPoseToPose(cloudKeyOdoms6D->points.back(), previousOdomPose);

        Eigen::Matrix4f relativeOdomPose =
            currentOdomPose * previousOdomPose.inverse();

        Eigen::Matrix4f previousPosePose = Eigen::Matrix4f::Identity();
        pointPoseToPose(cloudKeyPoses6D->points.back(), previousPosePose);

        Eigen::Matrix4f correctedOdomPose = relativeOdomPose * previousPosePose;

        Eigen::Matrix3f correctedOdomRotation =
            correctedOdomPose.block<3, 3>(0, 0);
        Eigen::Vector3f correctedOdomRPY = Eigen::Vector3f::Zero();
        rotationToRPY(correctedOdomRotation, correctedOdomRPY);

        poseTobeMapped[0] = correctedOdomRPY[0];
        poseTobeMapped[1] = correctedOdomRPY[1];
        poseTobeMapped[2] = correctedOdomRPY[2];
        poseTobeMapped[3] = correctedOdomPose(0, 3);
        poseTobeMapped[4] = correctedOdomPose(1, 3);
        poseTobeMapped[5] = correctedOdomPose(2, 3);
      }

      saveKeyFramesAndFactor();

      correctPoses();

      publishOdometry();

      publishFrames();
    }
  }

  void gpsHandler(
      const sensor_msgs::NavSatFix::ConstPtr &fix_msg,
      const geometry_msgs::QuaternionStamped::ConstPtr &heading_msg) {
    nav_msgs::Odometry msgOdom;
    msgOdom.header.frame_id = mapFrame;
    msgOdom.header.stamp = ros::Time::now();
    msgOdom.pose.covariance[0] = fix_msg->position_covariance[0];
    msgOdom.pose.covariance[7] = fix_msg->position_covariance[4];
    msgOdom.pose.covariance[14] = fix_msg->position_covariance[8];
    if (!gnssInited) {
      gnssGeo.Reset(fix_msg->latitude, fix_msg->longitude, fix_msg->altitude);
      Eigen::Quaternionf initHeading;
      initHeading.w() = heading_msg->quaternion.w;
      initHeading.x() = heading_msg->quaternion.x;
      initHeading.y() = heading_msg->quaternion.y;
      initHeading.z() = heading_msg->quaternion.z;
      axisTransform = initHeading.inverse();
      msgOdom.pose.pose.position.x = 0;
      msgOdom.pose.pose.position.y = 0;
      msgOdom.pose.pose.position.z = 0;
      gnssInited = true;
    } else {
      double x, y, z;
      gnssGeo.Forward(fix_msg->latitude, fix_msg->longitude, fix_msg->altitude,
                      x, y, z);
      Eigen::Vector3f positionBeforeAxisTransform = Eigen::Vector3f(x, y, z);
      Eigen::Vector3f positionafterAxisTransform =
          axisTransform * positionBeforeAxisTransform;
      msgOdom.pose.pose.position.x = positionBeforeAxisTransform[0];
      msgOdom.pose.pose.position.y = positionBeforeAxisTransform[1];
      msgOdom.pose.pose.position.z = positionBeforeAxisTransform[2];
    }
    pcl::PointXYZ pointxyz;
    pointxyz.x = msgOdom.pose.pose.position.x;
    pointxyz.y = msgOdom.pose.pose.position.y;
    pointxyz.z = msgOdom.pose.pose.position.z;
    (*laserCloudGnssPose).push_back(pointxyz);

    sensor_msgs::PointCloud2 laserCloudGnssPoseMsg;
    laserCloudGnssPoseMsg.header.stamp = ros::Time::now();
    pcl::toROSMsg(*laserCloudGnssPose, laserCloudGnssPoseMsg);
    laserCloudGnssPoseMsg.header.frame_id = mapFrame;
    pubGnssPose.publish(laserCloudGnssPoseMsg);

    gpsQueue.push_back(msgOdom);
  }

  pcl::PointCloud<PointType>::Ptr transformPointCloud(
      pcl::PointCloud<PointType>::Ptr cloudIn, PointTypePose *transformIn) {
    pcl::PointCloud<PointType>::Ptr cloudOut(new pcl::PointCloud<PointType>());

    int cloudSize = cloudIn->size();
    cloudOut->resize(cloudSize);

    Eigen::Affine3f transCur = pcl::getTransformation(
        transformIn->x, transformIn->y, transformIn->z, transformIn->roll,
        transformIn->pitch, transformIn->yaw);

#pragma omp parallel for num_threads(numberOfCores)
    for (int i = 0; i < cloudSize; ++i) {
      const auto &pointFrom = cloudIn->points[i];
      cloudOut->points[i].x = transCur(0, 0) * pointFrom.x +
                              transCur(0, 1) * pointFrom.y +
                              transCur(0, 2) * pointFrom.z + transCur(0, 3);
      cloudOut->points[i].y = transCur(1, 0) * pointFrom.x +
                              transCur(1, 1) * pointFrom.y +
                              transCur(1, 2) * pointFrom.z + transCur(1, 3);
      cloudOut->points[i].z = transCur(2, 0) * pointFrom.x +
                              transCur(2, 1) * pointFrom.y +
                              transCur(2, 2) * pointFrom.z + transCur(2, 3);
      cloudOut->points[i].intensity = pointFrom.intensity;
    }
    return cloudOut;
  }

  bool saveMapService(sam_back_end::save_mapRequest &req,
                      sam_back_end::save_mapResponse &res) {
    string saveMapDirectory;

    std::cout << "****************************************************"
              << std::endl;
    std::cout << "Saving map to pcd files ..." << std::endl;
    if (req.destination.empty())
      saveMapDirectory = program_path + "/data/" + savePCDDirectory;
    else
      saveMapDirectory = std::getenv("HOME") + req.destination;
    std::cout << "Save destination: " << saveMapDirectory << std::endl;
    // create directory and remove old files;
    int unused =
        system((std::string("exec rm -rf ") + saveMapDirectory).c_str());
    unused =
        system((std::string("mkdir -p ") + saveMapDirectory + "/Scans/").c_str());
    // save key frame transformations
    pcl::io::savePCDFileBinary(saveMapDirectory + "/trajectory.pcd",
                               *cloudKeyPoses3D);
    pcl::io::savePCDFileBinary(saveMapDirectory + "/transformations.pcd",
                               *cloudKeyPoses6D);
    // extract global point cloud map
    pcl::PointCloud<PointType>::Ptr globalFullCloud(
        new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr globalFullCloudDS(
        new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr globalMapCloud(
        new pcl::PointCloud<PointType>());

    std::string poseName = saveMapDirectory + "/optimized_poses.txt";
    std::ofstream poseFile(poseName);
    if (!poseFile.is_open()) {
      std::cout << "create optimized_poses.txt failed" << std::endl;
      return false;
    }
    for (int i = 0; i < (int)cloudKeyPoses3D->size(); i++) {
      tf::Quaternion quaternion_tf = tf::createQuaternionFromRPY(
          cloudKeyPoses6D->points[i].roll, cloudKeyPoses6D->points[i].pitch,
          cloudKeyPoses6D->points[i].yaw);
      poseFile <<i<<" "<< std::to_string(cloudKeyPoses6D->points[i].x) << " "
               << std::to_string(cloudKeyPoses6D->points[i].y) << " "
               << std::to_string(cloudKeyPoses6D->points[i].z) << " "
               << std::to_string(quaternion_tf.x()) << " "
               << std::to_string(quaternion_tf.y()) << " "
               << std::to_string(quaternion_tf.z()) << " "
               << std::to_string(quaternion_tf.w()) << std::endl;
      std::string pcdName =
          saveMapDirectory + "/Scans/" + std::to_string(i) + ".pcd";
      pcl::io::savePCDFileBinary(pcdName, *rawCloudKeyFrames[i]);
      *globalFullCloud += *transformPointCloud(fullCloudKeyFrames[i],
                                               &cloudKeyPoses6D->points[i]);
      std::cout << "\r" << std::flush << "Processing feature cloud " << i
                << " of " << cloudKeyPoses6D->size() << " ...";
    }
    poseFile.close();

    if (req.resolution != 0) {
      std::cout << "\n\nSave resolution: " << req.resolution << std::endl;
      downSizeFilterFull.setInputCloud(globalFullCloud);
      downSizeFilterFull.setLeafSize(req.resolution, req.resolution,
                                     req.resolution);
      downSizeFilterFull.filter(*globalFullCloudDS);
      pcl::io::savePCDFileBinary(saveMapDirectory + "/FullMap.pcd",
                                 *globalFullCloudDS);
    } else {
      pcl::io::savePCDFileBinary(saveMapDirectory + "/FullMap.pcd",
                                 *globalFullCloud);
    }

    // save global point cloud map
    *globalMapCloud += *globalFullCloud;

    int ret = pcl::io::savePCDFileBinary(saveMapDirectory + "/GlobalMap.pcd",
                                         *globalMapCloud);
    res.success = ret == 0;

    downSizeFilterFull.setLeafSize(mappingSurfLeafSize, mappingSurfLeafSize,
                                   mappingSurfLeafSize);

    std::string scName = saveMapDirectory + "/sc.bin";
    bool sc_save = scManager.savePolarContexts(scName);
    if (!sc_save) {
      std::cout << "Saving scancontex failed\n" << std::endl;
      return false;
    }

    std::cout << "****************************************************"
              << std::endl;
    std::cout << "Saving map to pcd files completed\n" << std::endl;

    return true;
  }

  void visualizeGlobalMapThread() {
    ros::Rate rate(0.2);
    while (ros::ok()) {
      rate.sleep();
      publishGlobalMap();
    }

    if (savePCD == false) return;

    sam_back_end::save_mapRequest req;
    sam_back_end::save_mapResponse res;

    if (!saveMapService(req, res)) {
      std::cout << "Fail to save map" << std::endl;
    }
  }

  void publishGlobalMap() {
    if (pubLaserCloudSurround.getNumSubscribers() == 0) return;

    if (cloudKeyPoses3D->points.empty() == true) return;

    pcl::KdTreeFLANN<PointType>::Ptr kdtreeGlobalMap(
        new pcl::KdTreeFLANN<PointType>());
    ;
    pcl::PointCloud<PointType>::Ptr globalMapKeyPoses(
        new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr globalMapKeyPosesDS(
        new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr globalMapKeyFrames(
        new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr globalMapKeyFramesDS(
        new pcl::PointCloud<PointType>());

    // kd-tree to find near key frames to visualize
    std::vector<int> pointSearchIndGlobalMap;
    std::vector<float> pointSearchSqDisGlobalMap;
    // search near key frames to visualize
    mtx.lock();
    kdtreeGlobalMap->setInputCloud(cloudKeyPoses3D);
    kdtreeGlobalMap->radiusSearch(
        cloudKeyPoses3D->back(), globalMapVisualizationSearchRadius,
        pointSearchIndGlobalMap, pointSearchSqDisGlobalMap, 0);
    mtx.unlock();

    for (int i = 0; i < (int)pointSearchIndGlobalMap.size(); ++i)
      globalMapKeyPoses->push_back(
          cloudKeyPoses3D->points[pointSearchIndGlobalMap[i]]);
    // downsample near selected key frames
    pcl::VoxelGrid<PointType>
        downSizeFilterGlobalMapKeyPoses;  // for global map visualization
    downSizeFilterGlobalMapKeyPoses.setLeafSize(
        globalMapVisualizationPoseDensity, globalMapVisualizationPoseDensity,
        globalMapVisualizationPoseDensity);  // for global map visualization
    downSizeFilterGlobalMapKeyPoses.setInputCloud(globalMapKeyPoses);
    downSizeFilterGlobalMapKeyPoses.filter(*globalMapKeyPosesDS);
    for (auto &pt : globalMapKeyPosesDS->points) {
      kdtreeGlobalMap->nearestKSearch(pt, 1, pointSearchIndGlobalMap,
                                      pointSearchSqDisGlobalMap);
      pt.intensity =
          cloudKeyPoses3D->points[pointSearchIndGlobalMap[0]].intensity;
    }

    // extract visualized and downsampled key frames
    for (int i = 0; i < (int)globalMapKeyPosesDS->size(); ++i) {
      if (pointDistance(globalMapKeyPosesDS->points[i],
                        cloudKeyPoses3D->back()) >
          globalMapVisualizationSearchRadius)
        continue;
      int thisKeyInd = (int)globalMapKeyPosesDS->points[i].intensity;
      *globalMapKeyFrames += *transformPointCloud(
          fullCloudKeyFrames[thisKeyInd], &cloudKeyPoses6D->points[thisKeyInd]);
    }
    // downsample visualized points
    pcl::VoxelGrid<PointType>
        downSizeFilterGlobalMapKeyFrames;  // for global map visualization
    downSizeFilterGlobalMapKeyFrames.setLeafSize(
        globalMapVisualizationLeafSize, globalMapVisualizationLeafSize,
        globalMapVisualizationLeafSize);  // for global map visualization
    downSizeFilterGlobalMapKeyFrames.setInputCloud(globalMapKeyFrames);
    downSizeFilterGlobalMapKeyFrames.filter(*globalMapKeyFramesDS);
    publishCloud(pubLaserCloudSurround, globalMapKeyFramesDS,
                 timeLaserInfoStamp, mapFrame);
  }

  void voxelFilter(pcl::PointCloud<PointType>::Ptr &cloud_in,
                   pcl::PointCloud<PointType>::Ptr &cloud_out, float gridsize) {
    pcl::VoxelGrid<PointType> vox_grid;
    vox_grid.setLeafSize(gridsize, gridsize, gridsize);
    vox_grid.setInputCloud(cloud_in);
    vox_grid.filter(*cloud_out);
  }

  void loopClosureThread() {
    if (loopClosureEnableFlag == false) return;

    ros::Rate rate(loopClosureFrequency);
    while (ros::ok()) {
      rate.sleep();
      performLoopClosure();
      visualizeLoopClosure();
    }
  }

  void loopInfoHandler(const std_msgs::Float64MultiArray::ConstPtr &loopMsg) {
    std::lock_guard<std::mutex> lock(mtxLoopInfo);
    if (loopMsg->data.size() != 2) return;

    loopInfoVec.push_back(*loopMsg);

    while (loopInfoVec.size() > 5) loopInfoVec.pop_front();
  }

  void performLoopClosure() {
    if (cloudKeyPoses3D->points.empty() == true) return;

    mtx.lock();
    *copy_cloudKeyPoses3D = *cloudKeyPoses3D;
    *copy_cloudKeyPoses6D = *cloudKeyPoses6D;
    mtx.unlock();

    timeExecuteLoop = ros::Time::now().toSec();
    if (timePreviousLoop == 0) {
      timePreviousLoop = timeExecuteLoop;
    }
    double timeBeginPreviousLoopDuration = timeExecuteLoop - timePreviousLoop;
    float rectHistoryKeyframeSearchRadius =
        (errorTimeGrowthCoefficient * timeBeginPreviousLoopDuration) <
                historyKeyframeSearchRadius
            ? historyKeyframeSearchRadius
            : (errorTimeGrowthCoefficient * timeBeginPreviousLoopDuration);

    std::cout << "rectHistoryKeyframeSearchRadius: "
              << rectHistoryKeyframeSearchRadius << std::endl;

    clock_t start_loop_time = clock();
    std::vector<int> loopCandidateIndex;
    if (detectLoopClosureCandidate(loopCandidateIndex,
                                   rectHistoryKeyframeSearchRadius) == false) {
      return;
    }
    int loopKeyCur = copy_cloudKeyPoses3D->size() - 1;
    int loopKeyPre = -1;
    double minDist = 10000000;  // init with somthing large
    float minAngle = 0;
    for (int i = 0; i < loopCandidateIndex.size(); i++) {
      auto comapreResult =
          scManager.compareCurrentAndIndexed(loopCandidateIndex[i]);
      double candidateDist = comapreResult.first;
      float candidateYaw = comapreResult.second;
      if (candidateDist < minDist) {
        loopKeyPre = loopCandidateIndex[i];
        minDist = candidateDist;
        minAngle = candidateYaw;
      }
    }

    if (loopKeyPre == -1) /* No loop found */
      return;

    // Scan Context 距离太弱说明不是可靠的历史回访，直接放弃
    if (!std::isfinite(minDist) || minDist > scDistanceThreshold) {
      std::cout << "scan context candidate rejected, distance: " << minDist
                << " > " << scDistanceThreshold << std::endl;
      return;
    }

    float loopCurPoseX = cloudKeyPoses3D->points[loopKeyCur].x;
    float loopCurPoseY = cloudKeyPoses3D->points[loopKeyCur].y;
    float loopCurPoseZ = cloudKeyPoses3D->points[loopKeyCur].z;
    float loopPrePoseX = cloudKeyPoses3D->points[loopKeyPre].x;
    float loopPrePoseY = cloudKeyPoses3D->points[loopKeyPre].y;
    float loopPrePoseZ = cloudKeyPoses3D->points[loopKeyPre].z;
    float distanceLoop = sqrt(pow(loopCurPoseX - loopPrePoseX, 2) +
                              pow(loopCurPoseY - loopPrePoseY, 2) +
                              pow(loopCurPoseZ - loopPrePoseZ, 2));

    if (distanceLoop > rectHistoryKeyframeSearchRadius) {
      return;
    }

    std::cout << "scan context find loop: " << loopKeyCur << " " << loopKeyPre
              << std::endl;

    // extract cloud
    pcl::PointCloud<PointType>::Ptr cureKeyframeCloud(
        new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr prevKeyframeCloud(
        new pcl::PointCloud<PointType>());

    loopFindNearKeyframesDownResolution(cureKeyframeCloud, loopKeyCur,
                                        historyKeyframeSearchNum, false);
    loopFindNearKeyframesDownResolution(prevKeyframeCloud, loopKeyPre,
                                        historyKeyframeSearchNum, true);

    if (cureKeyframeCloud->size() < 500 || prevKeyframeCloud->size() < 1000) {
      return;
    }
    if (pubHistoryKeyFrames.getNumSubscribers() != 0) {
      //发布之前帧
      publishCloud(pubHistoryKeyFrames, prevKeyframeCloud, timeLaserInfoStamp,
                   mapFrame);
    }

    //计算预期变化矩阵：Scan Context 现在用传感器系描述子，minAngle 表示
    //当前帧相对历史帧的传感器朝向差。由此估计当前帧在世界系下的真实朝向
    //R_cur_true = R_pre * Rz(-minAngle)，ICP 需要的是世界系修正量
    //R_guess = R_cur_true * R_cur^T；位置先验取候选关键帧位置。
    Eigen::Matrix3f R_cur =
        pclPointToAffine3f(copy_cloudKeyPoses6D->points[loopKeyCur]).rotation();
    Eigen::Matrix3f R_pre =
        pclPointToAffine3f(copy_cloudKeyPoses6D->points[loopKeyPre]).rotation();
    Eigen::Matrix3f initialRotation =
        R_pre *
        Eigen::AngleAxisf(-minAngle, Eigen::Vector3f::UnitZ())
            .toRotationMatrix() *
        R_cur.transpose();
    Eigen::Matrix4f alignPoseGuess = Eigen::Matrix4f::Identity();
    const Eigen::Vector3f curPos(loopCurPoseX, loopCurPoseY, loopCurPoseZ);
    const Eigen::Vector3f prePos(loopPrePoseX, loopPrePoseY, loopPrePoseZ);
    alignPoseGuess.block<3, 3>(0, 0) = initialRotation;
    alignPoseGuess.block<3, 1>(0, 3) = prePos - initialRotation * curPos;

    // ICP Settings
    static pcl::IterativeClosestPoint<PointType, PointType> icp;
    icp.setMaxCorrespondenceDistance(registrationCorrespondenceDistance);
    icp.setMaximumIterations(100);
    icp.setTransformationEpsilon(1e-6);
    icp.setEuclideanFitnessEpsilon(1e-6);
    icp.setRANSACIterations(0);

    // Align clouds
    icp.setInputSource(cureKeyframeCloud);
    icp.setInputTarget(prevKeyframeCloud);
    pcl::PointCloud<PointType>::Ptr icpAlignCloud(
        new pcl::PointCloud<PointType>());
    icp.align(*icpAlignCloud, alignPoseGuess);

    clock_t end_loop_time = clock();
    std::cout << "loop time: "
              << (double)(end_loop_time - start_loop_time) /
                     (double)CLOCKS_PER_SEC
              << " s" << std::endl;

    std::cout << "loop: " << loopKeyCur << ' ' << loopKeyPre << ' '
              << icp.getFitnessScore() << std::endl;

    if (icp.hasConverged() == false ||
        icp.getFitnessScore() > historyKeyframeFitnessScore) {
      return;
    }

    // publish corrected cloud
    if (pubIcpKeyFrames.getNumSubscribers() != 0) {
      //发布当前帧
      pcl::PointCloud<PointType>::Ptr cureKeyframeCloudAlign(
          new pcl::PointCloud<PointType>());
      pcl::transformPointCloud(*cureKeyframeCloud, *cureKeyframeCloudAlign,
                               icp.getFinalTransformation());
      publishCloud(pubIcpKeyFrames, cureKeyframeCloudAlign, timeLaserInfoStamp,
                   mapFrame);
    }

    // Get pose transformation
    float x, y, z, roll, pitch, yaw;
    Eigen::Affine3f correctionLidarFrame;
    correctionLidarFrame = icp.getFinalTransformation();
    // transform from world origin to wrong pose
    Eigen::Affine3f tWrong =
        pclPointToAffine3f(copy_cloudKeyPoses6D->points[loopKeyCur]);
    // transform from world origin to corrected pose
    Eigen::Affine3f tCorrect =
        correctionLidarFrame *
        tWrong;  // pre-multiplying -> successive rotation about a fixed frame
    pcl::getTranslationAndEulerAngles(tCorrect, x, y, z, roll, pitch, yaw);
    gtsam::Pose3 poseFrom =
        Pose3(Rot3::RzRyRx(roll, pitch, yaw), Point3(x, y, z));
    gtsam::Pose3 poseTo =
        pclPointTogtsamPose3(copy_cloudKeyPoses6D->points[loopKeyPre]);
    gtsam::Vector Vector6(6);
    float noiseScore = icp.getFitnessScore();
    Vector6 << noiseScore, noiseScore, noiseScore, noiseScore, noiseScore,
        noiseScore;
    noiseModel::Diagonal::shared_ptr constraintNoise =
        noiseModel::Diagonal::Variances(Vector6);

    timePreviousLoop = timeExecuteLoop;

    // Add pose constraint
    mtx.lock();
    loopIndexQueue.push_back(make_pair(loopKeyCur, loopKeyPre));
    loopPoseQueue.push_back(poseFrom.between(poseTo));
    loopNoiseQueue.push_back(constraintNoise);
    mtx.unlock();

    // add loop constriant
    loopIndexContainer[loopKeyCur] = loopKeyPre;
  }

  bool detectLoopClosureCandidate(std::vector<int> &loopCandidateIndex,
                                  float &SearchRadius) {
    int loopKeyCur = copy_cloudKeyPoses3D->size() - 1;

    // check loop constraint added before
    auto it = loopIndexContainer.find(loopKeyCur);
    if (it != loopIndexContainer.end()) return false;

    // find the closest history key frame
    std::vector<int> pointSearchIndLoop;
    std::vector<float> pointSearchSqDisLoop;
    kdtreeHistoryKeyPoses->setInputCloud(copy_cloudKeyPoses3D);
    kdtreeHistoryKeyPoses->radiusSearch(copy_cloudKeyPoses3D->back(),
                                        SearchRadius, pointSearchIndLoop,
                                        pointSearchSqDisLoop, 0);

    for (int i = 0; i < (int)pointSearchIndLoop.size(); ++i) {
      int id = pointSearchIndLoop[i];
      if (abs(copy_cloudKeyPoses6D->points[id].time - timeLaserInfoCur) >
          historyKeyframeSearchTimeDiff) {
        loopCandidateIndex.push_back(id);
      }
    }

    if (loopCandidateIndex.size() == 0) return false;

    return true;
  }

  bool detectLoopClosureDistance(int *latestID, int *closestID,
                                 float &SearchRadius) {
    int loopKeyCur = copy_cloudKeyPoses3D->size() - 1;
    int loopKeyPre = -1;

    // check loop constraint added before
    auto it = loopIndexContainer.find(loopKeyCur);
    if (it != loopIndexContainer.end()) return false;

    // find the closest history key frame
    std::vector<int> pointSearchIndLoop;
    std::vector<float> pointSearchSqDisLoop;
    kdtreeHistoryKeyPoses->setInputCloud(copy_cloudKeyPoses3D);
    kdtreeHistoryKeyPoses->radiusSearch(copy_cloudKeyPoses3D->back(),
                                        SearchRadius, pointSearchIndLoop,
                                        pointSearchSqDisLoop, 0);

    for (int i = 0; i < (int)pointSearchIndLoop.size(); ++i) {
      int id = pointSearchIndLoop[i];
      if (abs(copy_cloudKeyPoses6D->points[id].time - timeLaserInfoCur) >
          historyKeyframeSearchTimeDiff) {
        loopKeyPre = id;
        break;
      }
    }

    if (loopKeyPre == -1 || loopKeyCur == loopKeyPre) return false;

    *latestID = loopKeyCur;
    *closestID = loopKeyPre;

    return true;
  }

  bool detectLoopClosureExternal(int *latestID, int *closestID) {
    // this function is not used yet, please ignore it
    int loopKeyCur = -1;
    int loopKeyPre = -1;

    std::lock_guard<std::mutex> lock(mtxLoopInfo);
    if (loopInfoVec.empty()) return false;

    //上一次回环检测信息
    double loopTimeCur = loopInfoVec.front().data[0];
    double loopTimePre = loopInfoVec.front().data[1];
    loopInfoVec.pop_front();

    if (abs(loopTimeCur - loopTimePre) < historyKeyframeSearchTimeDiff)
      return false;

    int cloudSize = copy_cloudKeyPoses6D->size();
    if (cloudSize < 2) return false;

    // latest key
    loopKeyCur = cloudSize - 1;
    for (int i = cloudSize - 1; i >= 0; --i) {
      if (copy_cloudKeyPoses6D->points[i].time >= loopTimeCur)
        loopKeyCur = round(copy_cloudKeyPoses6D->points[i].intensity);
      else
        break;
    }

    // previous key
    loopKeyPre = 0;
    for (int i = 0; i < cloudSize; ++i) {
      if (copy_cloudKeyPoses6D->points[i].time <= loopTimePre)
        loopKeyPre = round(copy_cloudKeyPoses6D->points[i].intensity);
      else
        break;
    }

    if (loopKeyCur == loopKeyPre) return false;

    auto it = loopIndexContainer.find(loopKeyCur);
    if (it != loopIndexContainer.end()) return false;

    *latestID = loopKeyCur;
    *closestID = loopKeyPre;

    return true;
  }

  void loopFindNearKeyframesDownResolution(
      pcl::PointCloud<PointType>::Ptr &nearKeyframes, const int &key,
      const int &searchNum, bool type) {
    // extract near keyframes
    nearKeyframes->clear();
    int cloudSize = copy_cloudKeyPoses6D->size();
    if (type == true) {
      for (int i = -searchNum; i <= searchNum; ++i) {
        int keyNear = key + i;
        if (keyNear < 0 || keyNear >= cloudSize) continue;
        *nearKeyframes +=
            *transformPointCloud(fullCloudKeyFrames[keyNear],
                                 &copy_cloudKeyPoses6D->points[keyNear]);
      }
    } else {
      for (int i = -searchNum; i <= 0; ++i) {
        int keyNear = key + i;
        if (keyNear < 0 || keyNear >= cloudSize) continue;
        *nearKeyframes +=
            *transformPointCloud(fullCloudKeyFrames[keyNear],
                                 &copy_cloudKeyPoses6D->points[keyNear]);
      }
    }

    if (nearKeyframes->empty()) return;

    pcl::PointCloud<PointType>::Ptr nearKeyframesFilter(
        new pcl::PointCloud<PointType>());
    downSizeFilterICP.setInputCloud(nearKeyframes);
    downSizeFilterICP.filter(*nearKeyframesFilter);
    pcl::PointCloud<PointType>::Ptr nearKeyframesFilterRemoveNaN(
        new pcl::PointCloud<PointType>());
    vector<int> indicesNanNearKeyframesFilter;
    pcl::removeNaNFromPointCloud(*nearKeyframesFilter,
                                 *nearKeyframesFilterRemoveNaN,
                                 indicesNanNearKeyframesFilter);

    (*nearKeyframes) = (*nearKeyframesFilterRemoveNaN);
  }

  void loopFindNearKeyframesFullResolution(
      pcl::PointCloud<PointType>::Ptr &nearKeyframes, const int &key,
      const int &searchNum, bool type) {
    // extract near keyframes
    nearKeyframes->clear();
    int cloudSize = cloudKeyPoses6D->size();
    if (type == true) {
      for (int i = -searchNum; i <= searchNum; ++i) {
        int keyNear = key + i;
        if (keyNear < 0 || keyNear >= cloudSize) continue;
        *nearKeyframes += *transformPointCloud(
            rawCloudKeyFrames[keyNear], &cloudKeyPoses6D->points[keyNear]);
      }
    } else {
      for (int i = -searchNum; i <= 0; ++i) {
        int keyNear = key + i;
        if (keyNear < 0 || keyNear >= cloudSize) continue;
        *nearKeyframes += *transformPointCloud(
            rawCloudKeyFrames[keyNear], &cloudKeyPoses6D->points[keyNear]);
      }
    }
  }

  void visualizeLoopClosure() {
    if (loopIndexContainer.empty()) return;

    visualization_msgs::MarkerArray markerArray;
    // loop nodes
    visualization_msgs::Marker markerNode;
    markerNode.header.frame_id = mapFrame;
    markerNode.header.stamp = timeLaserInfoStamp;
    markerNode.action = visualization_msgs::Marker::ADD;
    markerNode.type = visualization_msgs::Marker::SPHERE_LIST;
    markerNode.ns = "loop_nodes";
    markerNode.id = 0;
    markerNode.pose.orientation.w = 1;
    markerNode.scale.x = 0.3;
    markerNode.scale.y = 0.3;
    markerNode.scale.z = 0.3;
    markerNode.color.r = 0;
    markerNode.color.g = 0.8;
    markerNode.color.b = 1;
    markerNode.color.a = 1;
    // loop edges
    visualization_msgs::Marker markerEdge;
    markerEdge.header.frame_id = mapFrame;
    markerEdge.header.stamp = timeLaserInfoStamp;
    markerEdge.action = visualization_msgs::Marker::ADD;
    markerEdge.type = visualization_msgs::Marker::LINE_LIST;
    markerEdge.ns = "loop_edges";
    markerEdge.id = 1;
    markerEdge.pose.orientation.w = 1;
    markerEdge.scale.x = 0.1;
    markerEdge.color.r = 0.9;
    markerEdge.color.g = 0.9;
    markerEdge.color.b = 0;
    markerEdge.color.a = 1;

    for (auto it = loopIndexContainer.begin(); it != loopIndexContainer.end();
         ++it) {
      int key_cur = it->first;
      int key_pre = it->second;
      geometry_msgs::Point p;
      p.x = copy_cloudKeyPoses6D->points[key_cur].x;
      p.y = copy_cloudKeyPoses6D->points[key_cur].y;
      p.z = copy_cloudKeyPoses6D->points[key_cur].z;
      markerNode.points.push_back(p);
      markerEdge.points.push_back(p);
      p.x = copy_cloudKeyPoses6D->points[key_pre].x;
      p.y = copy_cloudKeyPoses6D->points[key_pre].y;
      p.z = copy_cloudKeyPoses6D->points[key_pre].z;
      markerNode.points.push_back(p);
      markerEdge.points.push_back(p);
    }

    markerArray.markers.push_back(markerNode);
    markerArray.markers.push_back(markerEdge);
    pubLoopConstraintEdge.publish(markerArray);
  }

  void downsampleCurrentScan() {
    // Downsample cloud from current scan
    laserCloudFullLastDS->clear();
    downSizeFilterFull.setInputCloud(laserCloudFullLast);
    downSizeFilterFull.filter(*laserCloudFullLastDS);
    laserCloudFullLastDSNum = laserCloudFullLastDS->size();
  }

  bool saveFrame() {
    if (cloudKeyPoses3D->points.empty()) return true;

    if (timeLaserInfoCur - cloudKeyPoses6D->back().time > 1.0) return true;

    Eigen::Affine3f transStart = pclPointToAffine3f(cloudKeyPoses6D->back());
    Eigen::Affine3f transFinal = pcl::getTransformation(
        poseTobeMapped[3], poseTobeMapped[4], poseTobeMapped[5],
        poseTobeMapped[0], poseTobeMapped[1], poseTobeMapped[2]);
    Eigen::Affine3f transBetween = transStart.inverse() * transFinal;
    float x, y, z, roll, pitch, yaw;
    pcl::getTranslationAndEulerAngles(transBetween, x, y, z, roll, pitch, yaw);

    if (abs(roll) < surroundingkeyframeAddingAngleThreshold &&
        abs(pitch) < surroundingkeyframeAddingAngleThreshold &&
        abs(yaw) < surroundingkeyframeAddingAngleThreshold &&
        sqrt(x * x + y * y + z * z) < surroundingkeyframeAddingDistThreshold)
      return false;

    return true;
  }

  void addOdomFactor() {
    if (cloudKeyPoses3D->points.empty()) {
      noiseModel::Diagonal::shared_ptr priorNoise =
          noiseModel::Diagonal::Variances(
              (gtsam::Vector(6) << 1e-2, 1e-2, M_PI * M_PI, 1e8, 1e8, 1e8)
                  .finished());  // rad*rad, meter*meter
      gtSAMgraph.add(
          PriorFactor<Pose3>(0, trans2gtsamPose(poseTobeMapped), priorNoise));
      initialEstimate.insert(0, trans2gtsamPose(poseTobeMapped));
    } else {
      noiseModel::Diagonal::shared_ptr odometryNoise =
          noiseModel::Diagonal::Variances(
              (gtsam::Vector(6) << 1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4)
                  .finished());
      gtsam::Pose3 poseFrom =
          pclPointTogtsamPose3(cloudKeyPoses6D->points.back());
      gtsam::Pose3 poseTo = trans2gtsamPose(poseTobeMapped);
      gtSAMgraph.add(BetweenFactor<Pose3>(
          cloudKeyPoses3D->size() - 1, cloudKeyPoses3D->size(),
          poseFrom.between(poseTo), odometryNoise));
      initialEstimate.insert(cloudKeyPoses3D->size(), poseTo);
    }
  }

  void addGPSFactor() {
    if (gpsQueue.empty()) return;

    // wait for system initialized and settles down
    if (cloudKeyPoses3D->points.empty())
      return;
    else {
      if (pointDistance(cloudKeyPoses3D->front(), cloudKeyPoses3D->back()) <
          5.0)
        return;
    }

    // pose covariance small, no need to correct
    if (poseCovariance(3, 3) < poseCovThreshold &&
        poseCovariance(4, 4) < poseCovThreshold)
      return;

    // last gps position
    static PointType lastGPSPoint;

    while (!gpsQueue.empty()) {
      if (gpsQueue.front().header.stamp.toSec() < timeLaserInfoCur - 0.2) {
        // message too old
        gpsQueue.pop_front();
      } else if (gpsQueue.front().header.stamp.toSec() >
                 timeLaserInfoCur + 0.2) {
        // message too new
        break;
      } else {
        nav_msgs::Odometry thisGPS = gpsQueue.front();
        gpsQueue.pop_front();

        // GPS too noisy, skip
        float noise_x = thisGPS.pose.covariance[0];
        float noise_y = thisGPS.pose.covariance[7];
        float noise_z = thisGPS.pose.covariance[14];
        if (noise_x > gpsCovThreshold || noise_y > gpsCovThreshold) continue;

        float gps_x = thisGPS.pose.pose.position.x;
        float gps_y = thisGPS.pose.pose.position.y;
        float gps_z = thisGPS.pose.pose.position.z;
        if (!useGpsElevation) {
          gps_z = poseTobeMapped[5];
          noise_z = 0.01;
        }

        // GPS not properly initialized (0,0,0)
        if (abs(gps_x) < 1e-6 && abs(gps_y) < 1e-6) continue;

        // Add GPS every a few meters
        PointType curGPSPoint;
        curGPSPoint.x = gps_x;
        curGPSPoint.y = gps_y;
        curGPSPoint.z = gps_z;
        if (pointDistance(curGPSPoint, lastGPSPoint) < 5.0)
          continue;
        else
          lastGPSPoint = curGPSPoint;

        gtsam::Vector Vector3(3);
        Vector3 << max(noise_x, 1.0f), max(noise_y, 1.0f), max(noise_z, 1.0f);
        noiseModel::Diagonal::shared_ptr gps_noise =
            noiseModel::Diagonal::Variances(Vector3);
        gtsam::GPSFactor gps_factor(cloudKeyPoses3D->size(),
                                    gtsam::Point3(gps_x, gps_y, gps_z),
                                    gps_noise);
        gtSAMgraph.add(gps_factor);

        // std::cout<<"add gps factor done"<<std::endl;

        aLoopIsClosed = true;
        break;
      }
    }
  }

  void addLoopFactor() {
    if (loopIndexQueue.empty()) return;

    for (int i = 0; i < (int)loopIndexQueue.size(); ++i) {
      int indexFrom = loopIndexQueue[i].first;
      int indexTo = loopIndexQueue[i].second;
      gtsam::Pose3 poseBetween = loopPoseQueue[i];
      gtsam::noiseModel::Diagonal::shared_ptr noiseBetween = loopNoiseQueue[i];
      gtSAMgraph.add(
          BetweenFactor<Pose3>(indexFrom, indexTo, poseBetween, noiseBetween));
    }

    loopIndexQueue.clear();
    loopPoseQueue.clear();
    loopNoiseQueue.clear();
    aLoopIsClosed = true;
  }

  void saveKeyFramesAndFactor() {
    if (saveFrame() == false) return;

    // odom factor
    addOdomFactor();

    PointTypePose thisOdom6D;
    thisOdom6D.x = odomTobeMapped[3];
    thisOdom6D.y = odomTobeMapped[4];
    thisOdom6D.z = odomTobeMapped[5];
    thisOdom6D.intensity =
        cloudKeyOdoms6D->size();  // this can be used as index
    thisOdom6D.roll = odomTobeMapped[0];
    thisOdom6D.pitch = odomTobeMapped[1];
    thisOdom6D.yaw = odomTobeMapped[2];
    thisOdom6D.time = timeLaserInfoCur;
    cloudKeyOdoms6D->push_back(thisOdom6D);

    // gps factor
    addGPSFactor();

    // loop factor
    addLoopFactor();

    // update iSAM
    isam->update(gtSAMgraph, initialEstimate);
    isam->update();

    if (aLoopIsClosed == true) {
      isam->update();
      isam->update();
      isam->update();
      isam->update();
      isam->update();
    }

    gtSAMgraph.resize(0);
    initialEstimate.clear();

    // save key poses
    PointType thisPose3D;
    PointTypePose thisPose6D;
    Pose3 latestEstimate;

    isamCurrentEstimate = isam->calculateEstimate();
    latestEstimate =
        isamCurrentEstimate.at<Pose3>(isamCurrentEstimate.size() - 1);

    thisPose3D.x = latestEstimate.translation().x();
    thisPose3D.y = latestEstimate.translation().y();
    thisPose3D.z = latestEstimate.translation().z();
    thisPose3D.intensity =
        cloudKeyPoses3D->size();  // this can be used as index
    cloudKeyPoses3D->push_back(thisPose3D);

    thisPose6D.x = thisPose3D.x;
    thisPose6D.y = thisPose3D.y;
    thisPose6D.z = thisPose3D.z;
    thisPose6D.intensity = thisPose3D.intensity;  // this can be used as index
    thisPose6D.roll = latestEstimate.rotation().roll();
    thisPose6D.pitch = latestEstimate.rotation().pitch();
    thisPose6D.yaw = latestEstimate.rotation().yaw();
    thisPose6D.time = timeLaserInfoCur;
    cloudKeyPoses6D->push_back(thisPose6D);

    poseCovariance = isam->marginalCovariance(isamCurrentEstimate.size() - 1);

    // save updated transform
    poseTobeMapped[0] = latestEstimate.rotation().roll();
    poseTobeMapped[1] = latestEstimate.rotation().pitch();
    poseTobeMapped[2] = latestEstimate.rotation().yaw();
    poseTobeMapped[3] = latestEstimate.translation().x();
    poseTobeMapped[4] = latestEstimate.translation().y();
    poseTobeMapped[5] = latestEstimate.translation().z();

    // save all the received edge and surf points
    pcl::PointCloud<PointType>::Ptr thisFullKeyFrame(
        new pcl::PointCloud<PointType>());
    pcl::copyPointCloud(*laserCloudFullLastDS, *thisFullKeyFrame);

    // save key frame cloud
    fullCloudKeyFrames.push_back(thisFullKeyFrame);

    pcl::PointCloud<PointType>::Ptr thisRawKeyFrame(
        new pcl::PointCloud<PointType>());
    pcl::copyPointCloud(*laserCloudFullLast, *thisRawKeyFrame);

    // save key frame cloud，no downsample
    rawCloudKeyFrames.push_back(thisRawKeyFrame);

    if (scantextType == SCInputType::SINGLE_SCAN_FULL) {
      pcl::PointCloud<PointType>::Ptr thisRawKeyFrameCopy(
          new pcl::PointCloud<PointType>());
      pcl::copyPointCloud(*thisRawKeyFrame, *thisRawKeyFrameCopy);
      scManager.makeAndSaveScancontextAndKeys(*thisRawKeyFrameCopy);
    } else if (scantextType == SCInputType::SINGLE_SCAN_FEAT) {
      pcl::PointCloud<PointType>::Ptr thisFullKeyFrameCopy(
          new pcl::PointCloud<PointType>());
      pcl::copyPointCloud(*thisFullKeyFrame, *thisFullKeyFrameCopy);
      scManager.makeAndSaveScancontextAndKeys(*thisFullKeyFrameCopy);
    } else if (scantextType == SCInputType::MULTI_SCAN_FEAT) {
      pcl::PointCloud<PointType>::Ptr multiKeyFrameFeatureCloud(
          new pcl::PointCloud<PointType>());
      loopFindNearKeyframesFullResolution(multiKeyFrameFeatureCloud,
                                          cloudKeyPoses6D->size() - 1,
                                          historyKeyframeSearchNum, false);
      // Scan Context 需要以传感器为中心的坐标（平移不变），
      // 把世界系多帧子图变换回当前关键帧的传感器系
      Eigen::Affine3f currentPose = pclPointToAffine3f(thisPose6D);
      Eigen::Affine3f currentPoseInv = currentPose.inverse();
      pcl::PointCloud<PointType>::Ptr localKeyFrameCloud(
          new pcl::PointCloud<PointType>());
      pcl::transformPointCloud(*multiKeyFrameFeatureCloud, *localKeyFrameCloud,
                               currentPoseInv);
      scManager.makeAndSaveScancontextAndKeys(*localKeyFrameCloud);
    }

    // save path for visualization
    updatePath(thisPose6D);
  }

  void correctPoses() {
    if (cloudKeyPoses3D->points.empty()) return;

    if (aLoopIsClosed == true) {
      // clear map cache
      laserCloudMapContainer.clear();
      // clear path
      globalPath.poses.clear();
      // update key poses
      int numPoses = isamCurrentEstimate.size();
      for (int i = 0; i < numPoses; ++i) {
        cloudKeyPoses3D->points[i].x =
            isamCurrentEstimate.at<Pose3>(i).translation().x();
        cloudKeyPoses3D->points[i].y =
            isamCurrentEstimate.at<Pose3>(i).translation().y();
        cloudKeyPoses3D->points[i].z =
            isamCurrentEstimate.at<Pose3>(i).translation().z();

        cloudKeyPoses6D->points[i].x = cloudKeyPoses3D->points[i].x;
        cloudKeyPoses6D->points[i].y = cloudKeyPoses3D->points[i].y;
        cloudKeyPoses6D->points[i].z = cloudKeyPoses3D->points[i].z;
        cloudKeyPoses6D->points[i].roll =
            isamCurrentEstimate.at<Pose3>(i).rotation().roll();
        cloudKeyPoses6D->points[i].pitch =
            isamCurrentEstimate.at<Pose3>(i).rotation().pitch();
        cloudKeyPoses6D->points[i].yaw =
            isamCurrentEstimate.at<Pose3>(i).rotation().yaw();

        updatePath(cloudKeyPoses6D->points[i]);
      }

      aLoopIsClosed = false;
    }
  }

  void updatePath(const PointTypePose &pose_in) {
    geometry_msgs::PoseStamped pose_stamped;
    pose_stamped.header.stamp = ros::Time().fromSec(pose_in.time);
    pose_stamped.header.frame_id = mapFrame;
    pose_stamped.pose.position.x = pose_in.x;
    pose_stamped.pose.position.y = pose_in.y;
    pose_stamped.pose.position.z = pose_in.z;
    tf::Quaternion q =
        tf::createQuaternionFromRPY(pose_in.roll, pose_in.pitch, pose_in.yaw);
    pose_stamped.pose.orientation.x = q.x();
    pose_stamped.pose.orientation.y = q.y();
    pose_stamped.pose.orientation.z = q.z();
    pose_stamped.pose.orientation.w = q.w();

    globalPath.poses.push_back(pose_stamped);
  }

  void publishOdometry() {
    // Publish odometry for ROS (global)
    nav_msgs::Odometry laserOdometryROS;
    laserOdometryROS.header.stamp = timeLaserInfoStamp;
    laserOdometryROS.header.frame_id = mapFrame;
    laserOdometryROS.pose.pose.position.x = poseTobeMapped[3];
    laserOdometryROS.pose.pose.position.y = poseTobeMapped[4];
    laserOdometryROS.pose.pose.position.z = poseTobeMapped[5];
    laserOdometryROS.pose.pose.orientation =
        tf::createQuaternionMsgFromRollPitchYaw(
            poseTobeMapped[0], poseTobeMapped[1], poseTobeMapped[2]);
    pubLaserOdometryGlobal.publish(laserOdometryROS);
  }

  void publishFrames() {
    if (cloudKeyPoses3D->points.empty()) return;
    // publish key poses
    publishCloud(pubKeyPoses, cloudKeyPoses3D, timeLaserInfoStamp, mapFrame);
    // publish registered key frame
    if (pubRecentKeyFrame.getNumSubscribers() != 0) {
      pcl::PointCloud<PointType>::Ptr cloudOut(
          new pcl::PointCloud<PointType>());
      PointTypePose thisPose6D = trans2PointTypePose(poseTobeMapped);
      *cloudOut += *transformPointCloud(laserCloudFullLastDS, &thisPose6D);
      publishCloud(pubRecentKeyFrame, cloudOut, timeLaserInfoStamp, mapFrame);
    }
    // publish path
    if (pubPath.getNumSubscribers() != 0) {
      globalPath.header.stamp = timeLaserInfoStamp;
      globalPath.header.frame_id = mapFrame;
      pubPath.publish(globalPath);
    }
  }

  bool createDirectoryIfNotExists(const std::string &dir_path) {
    struct stat st;

    // 检查目录是否已存在
    if (stat(dir_path.c_str(), &st) == 0) {
      return S_ISDIR(st.st_mode);
    }

    // 迭代创建目录
    std::string path = dir_path;
    size_t pos = 0;

    // 处理绝对路径
    if (path[0] == '/') {
      pos = 1;
    }

    while ((pos = path.find('/', pos)) != std::string::npos) {
      std::string sub_path = path.substr(0, pos);
      if (mkdir(sub_path.c_str(), 0755) != 0 && errno != EEXIST) {
        std::cerr << "failed to create subdirectories: " << sub_path
                  << std::endl;
        return false;
      }
      pos++;
    }

    // 创建最后一层目录
    if (mkdir(dir_path.c_str(), 0755) != 0 && errno != EEXIST) {
      std::cerr << "failed to create directory: " << dir_path << std::endl;
      return false;
    }

    std::cout << "successfully created directory: " << dir_path << std::endl;
    return true;
  }
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "sam_back_end");
  m_package_path = ros::package::getPath("sam_back_end");

  //确定工作空间
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "-program_path" && i + 1 < argc) {
      program_path = std::string(argv[i + 1]);
      program_path = program_path.substr(0, program_path.rfind('/'));
      program_path = program_path.substr(0, program_path.rfind('/'));
      break;
    }
  }
  std::cout << "program_path: " << program_path << std::endl;

  mapOptimization MO;

  ROS_INFO("\033[1;32m----> Map Optimization Started.\033[0m");

  std::thread loopthread(&mapOptimization::loopClosureThread, &MO);
  std::thread visualizeMapThread(&mapOptimization::visualizeGlobalMapThread,
                                 &MO);

  ros::spin();

  loopthread.join();
  visualizeMapThread.join();

  return 0;
}
