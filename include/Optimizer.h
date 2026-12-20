/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "TagMapValues.h"
#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "LoopClosing.h"
#include "Frame.h"

#include <math.h>

#include "Thirdparty/g2o/g2o/types/types_seven_dof_expmap.h"
#include "Thirdparty/g2o/g2o/core/sparse_block_matrix.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_gauss_newton.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"
#include "Thirdparty/g2o/g2o/types/types_six_dof_expmap.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_dense.h"

#include <array>
#include <map>
#include <set>
#include <vector>

namespace ORB_SLAM3
{

class GeometricCamera;
class LoopClosing;

struct TagLocalWindowObservation
{
    unsigned long keyframe_id = 0;
    int tag_id = -1;
    double mean_edge_px = 0.0;
    bool has_observed_camera_z_tagworld = false;
    double observed_camera_z_tagworld = 0.0;
    double observed_camera_tag_relative_z_m = 0.0;
    double observed_camera_z_rmse_px = 0.0;
    std::array<Eigen::Vector3d, 4> points_tagworld{};
    std::array<Eigen::Vector2d, 4> observations_px{};
};

using TagLocalWindowObservationVector = std::vector<TagLocalWindowObservation>;
using TagKeyframePoseMap = std::map<unsigned long, g2o::SE3Quat>;
using EssentialGraphSim3PriorMap = std::map<unsigned long,
                                            g2o::Sim3,
                                            std::less<unsigned long>,
                                            Eigen::aligned_allocator<
                                                std::pair<const unsigned long,
                                                          g2o::Sim3> > >;

// Preserve the relative pose of the two endpoints of an accepted loop edge
// that intersects the tag window without constraining the entire loop.
struct TagLocalWindowLoopEdgeConstraint
{
    KeyFrame* from_kf = nullptr;
    KeyFrame* to_kf = nullptr;
    double weight = 0.0;
};

class Optimizer
{
public:
    struct TagLocalWindowOptimizationResult
    {
        struct CornerResidual
        {
            unsigned long keyframe_id = 0;
            int tag_id = -1;
            int corner_index = -1;
            double mean_edge_px = 0.0;
            double initial_error_x_px = 0.0;
            double initial_error_y_px = 0.0;
            double initial_error_norm_px = 0.0;
            double final_error_x_px = 0.0;
            double final_error_y_px = 0.0;
            double final_error_norm_px = 0.0;
            bool inlier = false;
        };

        struct ObservationResidual
        {
            unsigned long keyframe_id = 0;
            int tag_id = -1;
            double mean_edge_px = 0.0;
            double initial_identity_rmse_px = 0.0;
            double final_identity_rmse_px = 0.0;
            double final_mean_error_x_px = 0.0;
            double final_mean_error_y_px = 0.0;
            double final_centered_rmse_px = 0.0;
            double final_best_perm_rmse_px = 0.0;
            double initial_projected_mean_edge_px = 0.0;
            double initial_projected_to_detected_edge_ratio = 0.0;
            double final_projected_mean_edge_px = 0.0;
            double final_projected_to_detected_edge_ratio = 0.0;
            double final_mean_depth_m = 0.0;
            double final_min_depth_m = 0.0;
            double final_depth_to_match_detected_edge_m = 0.0;
            double final_depth_scale_to_match_detected_edge = 0.0;
            double final_view_angle_deg = 0.0;
            std::array<int, 4> final_best_perm{{0, 1, 2, 3}};
        };

        int observations = 0;
        int edges = 0;
        int inliers = 0;
        int acceptance_observations = 0;
        int acceptance_edges = 0;
        int acceptance_inliers = 0;
        int optimized_kfs = 0;
        int fixed_kfs = 0;
        int relative_edges = 0;
        int temporal_relative_edges = 0;
        int spanning_tree_edges = 0;
        int covisibility_edges = 0;
        int loop_edge_relative_edges = 0;
        int tag_center_only_edges = 0;
        int pose_prior_edges = 0;
        int height_prior_edges = 0;
        double initial_rmse_px = 0.0;
        double final_rmse_px = 0.0;
        double acceptance_initial_rmse_px = 0.0;
        double acceptance_final_rmse_px = 0.0;
        double initial_max_px = 0.0;
        double final_max_px = 0.0;
        double acceptance_initial_max_px = 0.0;
        double acceptance_final_max_px = 0.0;
        double max_center_shift_m = 0.0;
        double max_rotation_delta_deg = 0.0;
        double mean_projected_to_detected_edge_ratio = 0.0;
        double min_projected_to_detected_edge_ratio = 0.0;
        double max_projected_to_detected_edge_ratio = 0.0;
        double mean_depth_scale_to_match_detected_edge = 0.0;
        double mean_view_angle_deg = 0.0;
        double pose_prior_weight_sum = 0.0;
        double max_pose_prior_weight = 0.0;
        double initial_height_rmse_m = 0.0;
        double final_height_rmse_m = 0.0;
        double max_abs_final_height_error_m = 0.0;
        std::vector<CornerResidual> corner_residuals;
        std::vector<ObservationResidual> observation_residuals;
        std::map<unsigned long, g2o::SE3Quat> optimized_keyframe_poses;
    };

    void static BundleAdjustment(const std::vector<KeyFrame*> &vpKF, const std::vector<MapPoint*> &vpMP,
                                 int nIterations = 5, bool *pbStopFlag=NULL, const unsigned long nLoopKF=0,
                                 const bool bRobust = true);
    void static GlobalBundleAdjustemnt(Map* pMap, int nIterations=5, bool *pbStopFlag=NULL,
                                       const unsigned long nLoopKF=0, const bool bRobust = true);
    void static FullInertialBA(Map *pMap, int its, const bool bFixLocal=false, const unsigned long nLoopKF=0, bool *pbStopFlag=NULL, bool bInit=false, float priorG = 1e2, float priorA=1e6, Eigen::VectorXd *vSingVal = NULL, bool *bHess=NULL);

    void static LocalBundleAdjustment(KeyFrame* pKF, bool *pbStopFlag, Map *pMap, int& num_fixedKF, int& num_OptKF, int& num_MPs, int& num_edges);

    int static PoseOptimization(Frame* pFrame);
    bool static OptimizeTagLocalPoseWindow(const std::vector<KeyFrame*>& vpAdjustKF,
                                           const std::vector<KeyFrame*>& vpFixedKF,
                                           const std::vector<TagLocalWindowObservation>& observations,
                                           const cv::Matx33d& R_tagworld_from_s,
                                           const cv::Vec3d& t_tagworld_from_s,
                                           double scale_tagworld_from_s,
                                           const std::map<unsigned long, g2o::SE3Quat>& initial_pose_overrides_tagworld,
                                           const std::map<unsigned long, g2o::SE3Quat>& fixed_pose_overrides_tagworld,
                                           const std::map<unsigned long, double>& pose_prior_weights,
                                           const std::vector<TagLocalWindowLoopEdgeConstraint>& loop_edge_constraints,
                                           bool* pbStopFlag,
                                           TagLocalWindowOptimizationResult& result,
                                           int iterations = 10,
                                           double huber_delta = sqrt(5.991),
                                           double chi2_threshold = 5.991,
                                           double relative_pose_weight = 10000.0,
                                           bool height_prior_enabled = false,
                                           double camera_minus_tag_height_m = 1.70,
                                           double height_prior_sigma_m = 0.35,
                                           const Eigen::Vector3d& height_prior_axis_tagworld = Eigen::Vector3d::UnitZ(),
                                           bool tag_center_only_observations = false);
    static Sophus::SE3f TagWindowPoseInSlam(const g2o::SE3Quat& pose, const cv::Matx33d& rotation,
                                            const cv::Vec3d& translation, double scale);
    void static ApplyTagLocalPoseWindowResult(const std::vector<KeyFrame*>& vpAdjustKF,
                                              const TagLocalWindowOptimizationResult& result,
                                              const cv::Matx33d& R_tagworld_from_s,
                                              const cv::Vec3d& t_tagworld_from_s,
                                              double scale_tagworld_from_s, const TagMapValues& access = {});
    int static PoseInertialOptimizationLastKeyFrame(Frame* pFrame, bool bRecInit = false);
    int static PoseInertialOptimizationLastFrame(Frame *pFrame, bool bRecInit = false);

    // if bFixScale is true, 6DoF optimization (stereo,rgbd), 7DoF otherwise (mono)
    void static OptimizeEssentialGraph(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
                                       const LoopClosing::KeyFrameAndPose &NonCorrectedSim3,
                                       const LoopClosing::KeyFrameAndPose &CorrectedSim3,
                                       const map<KeyFrame *, set<KeyFrame *> > &LoopConnections,
                                       const bool &bFixScale,
                                       const bool bFixCorrectedSim3 = false,
                                       LoopClosing::KeyFrameAndPose* pInitialSim3 = nullptr,
                                       LoopClosing::KeyFrameAndPose* pOptimizedSim3 = nullptr,
                                       const std::set<unsigned long>* pFixedCorrectedKFIds = nullptr,
                                       bool bApplyMapUpdates = true,
                                       const EssentialGraphSim3PriorMap* pSoftCorrectedKFSim3Priors = nullptr,
                                       double softCorrectedKFSim3PriorWeight = 0.0);
    void static OptimizeEssentialGraph(KeyFrame* pCurKF, vector<KeyFrame*> &vpFixedKFs, vector<KeyFrame*> &vpFixedCorrectedKFs,
                                       vector<KeyFrame*> &vpNonFixedKFs, vector<MapPoint*> &vpNonCorrectedMPs);

    // For inertial loopclosing
    void static OptimizeEssentialGraph4DoF(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
                                       const LoopClosing::KeyFrameAndPose &NonCorrectedSim3,
                                       const LoopClosing::KeyFrameAndPose &CorrectedSim3,
                                       const map<KeyFrame *, set<KeyFrame *> > &LoopConnections);


    // if bFixScale is true, optimize SE3 (stereo,rgbd), Sim3 otherwise (mono) (NEW)
    static int OptimizeSim3(KeyFrame* pKF1, KeyFrame* pKF2, std::vector<MapPoint *> &vpMatches1,
                            g2o::Sim3 &g2oS12, const float th2, const bool bFixScale,
                            Eigen::Matrix<double,7,7> &mAcumHessian, const bool bAllPoints=false);

    // For inertial systems

    void static LocalInertialBA(KeyFrame* pKF, bool *pbStopFlag, Map *pMap, int& num_fixedKF, int& num_OptKF, int& num_MPs, int& num_edges, bool bLarge = false, bool bRecInit = false);
    void static MergeInertialBA(KeyFrame* pCurrKF, KeyFrame* pMergeKF, bool *pbStopFlag, Map *pMap, LoopClosing::KeyFrameAndPose &corrPoses);

    // Local BA in welding area when two maps are merged
    void static LocalBundleAdjustment(KeyFrame* pMainKF,vector<KeyFrame*> vpAdjustKF, vector<KeyFrame*> vpFixedKF, bool *pbStopFlag);

    // Marginalize block element (start:end,start:end). Perform Schur complement.
    // Marginalized elements are filled with zeros.
    static Eigen::MatrixXd Marginalize(const Eigen::MatrixXd &H, const int &start, const int &end);

    // Inertial pose-graph
    void static InertialOptimization(Map *pMap, Eigen::Matrix3d &Rwg, double &scale, Eigen::Vector3d &bg, Eigen::Vector3d &ba, bool bMono, Eigen::MatrixXd  &covInertial, bool bFixedVel=false, bool bGauss=false, float priorG = 1e2, float priorA = 1e6);
    void static InertialOptimization(Map *pMap, Eigen::Vector3d &bg, Eigen::Vector3d &ba, float priorG = 1e2, float priorA = 1e6);
    void static InertialOptimization(Map *pMap, Eigen::Matrix3d &Rwg, double &scale);

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
};

} //namespace ORB_SLAM3

#endif // OPTIMIZER_H
