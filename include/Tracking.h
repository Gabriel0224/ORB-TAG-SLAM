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


#ifndef TRACKING_H
#define TRACKING_H

#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include "Viewer.h"
#include "FrameDrawer.h"
#include "TagDetectionOverlay.h"
#include "Atlas.h"
#include "LocalMapping.h"
#include "LoopEssentialGraphTypes.h"
#include "LoopClosing.h"
#include "Frame.h"
#include "ORBVocabulary.h"
#include "KeyFrameDatabase.h"
#include "ORBextractor.h"
#include "MapDrawer.h"
#include "System.h"
#include "ImuTypes.h"
#include "Settings.h"

#include "GeometricCamera.h"

#include <mutex>
#include <tuple>
#include <memory>
#include <map>
#include <set>
#include <unordered_set>
#include <limits>
#include <deque>

namespace ORB_SLAM3
{

class Viewer;
class FrameDrawer;
class Atlas;
class LocalMapping;
class LoopClosing;
struct TagSegmentTransactionPlan;
class TagCorrectionWorker;
class TagImageWorker;
struct PreparedTagChange;
class NativeTagMapUpdate;
struct TagPointIdQuery;
struct TagMapCommit;
struct TagCommitView;
struct TagHistoryCommit;
struct FirstTagAlignment;
class System;
class Settings;

struct TagWorldCornerInfo
{
    int sequence_id = -1;
    int tag_id = -1;
    int corner_index = -1;
    cv::Point3d world_point = cv::Point3d(0.0, 0.0, 0.0);
};

struct TagSegmentObservation
{
    int frame_id = -1;
    Sophus::SE3f Tcw;
    std::array<cv::Point2f, 4> corners_px{};
};

struct TagObservedMapEstimate
{
    int stable_count = 0;
    bool locked = false;
    bool has_reference_plane_residual = false;
    bool plane_consistent = true;
    std::array<cv::Point3d, 4> accumulated_corners_s{};
    std::array<cv::Point3d, 4> locked_corners_s{};
    bool has_raw_locked_corners_s = false;
    std::array<cv::Point3d, 4> raw_locked_corners_s{};
    std::vector<TagSegmentObservation> observations;
    int last_observation_frame_id = -1;
    double fit_reprojection_rmse_px = std::numeric_limits<double>::infinity();
    double fit_max_baseline_m = 0.0;
    double plane_signed_distance_m = 0.0;
    double plane_abs_distance_m = 0.0;
};

enum class TagEncounterPolicyKind
{
    None = 0,
    BootstrapInit,
    FirstExtendedSegment,
    AdjacentSegment,
    ObserveOnly
};

struct TagEncounterPolicyState
{
    TagEncounterPolicyKind kind = TagEncounterPolicyKind::None;
    unsigned long current_kf = 0;
    int current_frame = -1;
};

// Track the latest corrected visit to each tag pair. A new visit permits
// one more correction, even if the pair appears in the history.
struct TagPairCorrectionEpochState
{
    int last_segment_index = -1;
    unsigned long last_kf = 0;
    int last_frame = -1;
    uint64_t last_plan_id = 0;
};

struct TagInitScaleEstimate
{
    int frame_id = -1;
    int corners = 0;
    double rmse_m = 0.0;
    double max_m = 0.0;
    double global_sim3_scale = 1.0;
    double mean_edge_scale_w_per_s = 0.0;
    double min_edge_scale_w_per_s = 0.0;
    double max_edge_scale_w_per_s = 0.0;
};

struct TagInitCornerRayObservation
{
    int frame_id = -1;
    double timestamp = 0.0;
    int tag_id = -1;
    int corner_index = -1;
    cv::Point2f uv;
    Sophus::SE3f Tcw_slam;
    cv::Point3d Pw_tagworld = cv::Point3d(0.0, 0.0, 0.0);
};

struct KeyFrameTagObservation
{
    unsigned long keyframe_id = 0;
    int frame_id = -1;
    double timestamp = 0.0;
    int tag_id = -1;
    double mean_edge_px = 0.0;
    bool has_observed_camera_z_tagworld = false;
    double observed_camera_z_tagworld = 0.0;
    double observed_camera_tag_relative_z_m = 0.0;
    double observed_camera_z_rmse_px = 0.0;
    std::array<cv::Point2f, 4> corners_px{};
    std::array<cv::Point2f, 4> ranging_corners_px{};
    std::array<cv::Point3d, 4> corners_tagworld{};
};

struct TagVisibilitySpan
{
    int tag_id = -1;
    int start_frame_id = -1;
    int last_seen_frame_id = -1;
    unsigned long start_kf_id = 0;
    unsigned long last_seen_kf_id = 0;
    int missed_frames = 0;
    bool closed = false;
};

struct TagSim3BridgeConstraint
{
    int from_tag = -1;
    int to_tag = -1;
    unsigned long from_kf = 0;
    unsigned long to_kf = 0;
    int previous_raw_observations = 0;
    int current_raw_observations = 0;
    double active_distance_m = 0.0;
    double gt_distance_m = 0.0;
    double active_yaw_deg = 0.0;
    double gt_yaw_deg = 0.0;
    double required_scale_factor = 1.0;
    double required_extra_m = 0.0;
    double required_yaw_delta_deg = 0.0;
    double previous_active_error_m = 0.0;
    double current_active_error_m = 0.0;
    double previous_mean_reproj_rmse_px = 0.0;
    double current_mean_reproj_rmse_px = 0.0;
};

// Record a committed tag correction for diagnostics. This record must never
// modify the map or influence loop acceptance.
struct CommittedTagSegmentCorrectionField
{
    uint64_t plan_id = 0;
    unsigned long map_id = 0;
    int first_tag = -1;
    int current_tag = -1;
    unsigned long first_kf = 0;
    unsigned long current_kf = 0;
    unsigned long main_kf = 0;
    unsigned long matched_kf = 0;
    std::string event_policy = "unknown";
    std::vector<unsigned long> corrected_kf_ids;
    size_t before_pose_count = 0;
    size_t after_pose_count = 0;
    size_t corrected_mp_count = 0;
    size_t fuse_pair_count = 0;
    std::map<unsigned long, Sophus::SE3f> before_poses;
    std::map<unsigned long, Sophus::SE3f> after_poses;
    std::vector<unsigned long> corrected_mp_ids;
    std::vector<std::pair<unsigned long, unsigned long> > fuse_pairs;
    int fuse_pass1_replaces = 0;
    int fuse_pass2_replaces = 0;
    int loop_connection_kfs = 0;
    int loop_connection_edges = 0;
    bool essential_graph_optimized = false;
    std::string essential_graph_status = "not_run";

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Anchor targets copied from the committed tag correction. No pose is inferred
// from the image corners here.
struct TagHardAnchorTarget
{
    int tag_id = -1;
    unsigned long anchor_kf_id = 0;
    uint64_t source_plan_id = 0;
    bool has_target_pose = false;
    Sophus::SE3f target_Tcw;
    bool has_target_center_world = false;
    cv::Point3d target_center_world = cv::Point3d(0.0, 0.0, 0.0);
    bool has_target_ground_or_plane_point_world = false;
    cv::Point3d target_ground_or_plane_point_world =
        cv::Point3d(0.0, 0.0, 0.0);
    bool has_target_plane_normal_world = false;
    cv::Point3d target_plane_normal_world = cv::Point3d(0.0, 0.0, 1.0);
    std::string relative_camera_to_tag_policy = "tag_segment_committed_field";

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Keyframe ownership and poses before and after a committed tag correction.
struct TagCorrectionBlock
{
    uint64_t plan_id = 0;
    unsigned long map_id = 0;
    int first_tag = -1;
    int current_tag = -1;
    unsigned long first_kf = 0;
    unsigned long current_kf = 0;
    unsigned long main_kf = 0;
    unsigned long matched_kf = 0;
    std::vector<unsigned long> block_kf_ids;
    std::vector<unsigned long> boundary_kf_ids;
    std::vector<unsigned long> anchor_kf_ids;
    std::map<unsigned long, Sophus::SE3f> before_poses;
    std::map<unsigned long, Sophus::SE3f> after_poses;
    std::vector<TagHardAnchorTarget> hard_anchor_targets;
    std::vector<std::pair<unsigned long, unsigned long> > local_loop_edges_inside_block;
    std::vector<std::pair<unsigned long, unsigned long> > interface_edges_crossing_block;
    std::vector<unsigned long> corrected_mp_ids;
    std::vector<std::pair<unsigned long, unsigned long> > fuse_pairs;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Snapshot of the loop constraints and the poses propagated by the essential graph.
struct NativeLoopConstraintField
{
    unsigned long map_id = 0;
    unsigned long current_kf_id = 0;
    unsigned long current_frame_id = 0;
    unsigned long matched_kf_id = 0;
    unsigned long matched_frame_id = 0;
    size_t corrected_sim3_count = 0;
    size_t non_corrected_sim3_count = 0;
    size_t loop_connection_kfs = 0;
    size_t loop_connection_edges = 0;
    size_t native_impacted_baseline_count_005m = 0;
    std::vector<std::pair<unsigned long, unsigned long> > loop_connection_pairs;
    std::map<unsigned long, Sophus::SE3f> native_before_poses;
    std::map<unsigned long, Sophus::SE3f> native_after_poses;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Read-only inputs for comparing tag and loop constraints across keyframe blocks.
struct JointFieldSolveInput
{
    unsigned long map_id = 0;
    unsigned long epoch_id = 0;
    NativeLoopConstraintField native_loop_field;
    std::vector<TagCorrectionBlock> tag_blocks;
    std::vector<TagHardAnchorTarget> hard_anchor_targets;
    std::vector<std::pair<unsigned long, unsigned long> > interface_constraints;
    std::vector<unsigned long> candidate_kf_ids;
    std::vector<unsigned long> candidate_mp_ids;
    std::vector<std::pair<unsigned long, unsigned long> > replacement_staging;
    std::vector<std::string> topology_staging;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Validation failure must leave success false and prevent any alternative map write.
struct JointFieldSolveResult
{
    bool success = false;
    std::string reject_reason = "not_run";
    std::map<unsigned long, Sophus::SE3f> after_kf_poses;
    std::map<unsigned long, Eigen::Vector3f> after_mp_positions;
    std::vector<std::pair<unsigned long, unsigned long> > replacement_plan;
    std::vector<std::string> topology_plan;
    double anchor_max_target_error_m = -1.0;
    double loop_rel_translation_delta_m = -1.0;
    double propagation_ratio_005m = -1.0;
    double corridor_max_step_delta_m = -1.0;
    unsigned long commit_epoch = 0;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Stage a map change only after the joint solution passes validation.
struct JointMapChangeCommitPlan
{
    bool valid = false;
    std::string reject_reason = "not_built";
    std::map<unsigned long, Sophus::SE3f> staged_kf_poses;
    std::map<unsigned long, Eigen::Vector3f> staged_mp_positions;
    std::vector<std::pair<unsigned long, unsigned long> > staged_replacements;
    std::vector<std::string> staged_topology_updates;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

class Tracking
{  

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Tracking(System* pSys, ORBVocabulary* pVoc, FrameDrawer* pFrameDrawer, MapDrawer* pMapDrawer, Atlas* pAtlas,
             KeyFrameDatabase* pKFDB, const string &strSettingPath, const int sensor, Settings* settings, const string &_nameSeq=std::string());

    ~Tracking();
    int TrialTrackingInliers() const { return mnMatchesInliers; }
    Sophus::SE3f GetTagOutput(bool& valid,bool& surveyed,int& inliers);
    void CaptureTagOutput();
    std::unique_lock<std::mutex> LockTagTrajectoryRead();
    std::mutex mMutexTagOutput;
    Sophus::SE3f mTagOutputPose;
    bool mbTagOutputValid=false, mbTagOutputSurveyed=false;
    int mTagOutputInliers=0;

    // Parse the config file
    bool ParseCamParamFile(cv::FileStorage &fSettings);
    bool ParseORBParamFile(cv::FileStorage &fSettings);
    bool ParseIMUParamFile(cv::FileStorage &fSettings);
    bool ParseTagParamFile(cv::FileStorage &fSettings);
    bool LoadTagWorldInfoCsv(const std::string& csv_path);
    void DetectTagOverlays();
    void InstallTagOverlays(std::vector<TagDetectionOverlay> found);
    void UpdateFirstTagSegment();
    bool FinalizeFirstTagAlignment();
    void UpdateTagPredictedOverlays();
    void UpdatePersistentTagMapOverlays();
    bool SwitchActiveMapToTagWorld(bool staged = false);
    bool FinishFirstTagAlignment(const FirstTagAlignment& alignment, bool staged);
    bool StartTagMapPreparation(Map* map, std::shared_ptr<PreparedTagChange> change);
    void PrepareTagMapChange(Map* map, std::shared_ptr<PreparedTagChange> change);
    void PrepareTagTwoStageChange(Map* map, std::shared_ptr<PreparedTagChange> change);
    bool CommitPreparedTagMap(Map* map, PreparedTagChange& change, const NativeTagMapUpdate& owner);
    void RecordTagMapCommit(Map* map, const TagCommitView& commit);
    bool SyncTagMapCommit(Map* map, const TagCommitView& commit, KeyFrame* reference,
                          bool current_already_returned, bool final_output_only,
                          const TagMapCommit* publication, Frame* current_frame, Frame* previous_frame);
    size_t ConsumeTagMapCommits(Map* map);
    void FinishTagHistoryCommits();
    // Publication and consumption are protected by the active map mutex.
    std::deque<std::shared_ptr<TagMapCommit>> mTagMapCommits;
    // Only Tracking owns the historical list and this numerical work queue.
    std::vector<std::shared_ptr<TagHistoryCommit>> mTagHistoryCommits;
    unsigned long mnTagLastCompletedFrame = 0;
    bool mbTagLastCompletedValid = false;
    struct TagCompletedFrontend {
        unsigned long frame=0;
        double timestamp=0;
        KeyFrame* current_reference=nullptr;
        KeyFrame* tracker_reference=nullptr;
        KeyFrame* last_reference=nullptr;
    } mTagCompletedFrontend;
    void CaptureCompletedTagFrontend();
    void CommitTagInitializationState(const FirstTagAlignment& input);
    uint64_t mnTagMapCommitSequence = 0;
    void PublishFirstTagPreparation(const Frame& input, bool end_of_input = false);
    void RetireTagPreparation();
    std::shared_ptr<PreparedTagChange> mpTagPreparation;
    bool RunTagLocalWindowBA(KeyFrame* pMainKF, bool* pbStopFlag);
    void StopTagCorrectionWorker();
    void FinishTagCorrectionsOnEndOfInput();
    void StopTagImageWorker();
    bool RunTagSegmentOptimizer(KeyFrame* pMainKF, bool* pbStopFlag);
    void SaveTagSegmentCorrectedKeyFrameTrajectoryTUM(bool final_write);
    bool IsTagSystemEnabled() const;
    bool IsTagCorrectionEnabled() const;
    bool IsTagSegmentTransactionActive();
    // Expose committed corrections for diagnostics without changing tag state
    // or influencing loop acceptance.
    std::vector<CommittedTagSegmentCorrectionField>
    GetCommittedTagSegmentCorrectionFields(Map* pMap);
    bool IsLoopMapChangeHandoffActiveForNativeLoop(
        int* pBigChangeIdx = nullptr,
        unsigned long* pStartFrameId = nullptr,
        unsigned long* pNormalKFId = nullptr);

    // Preprocess the input and call Track(). Extract features and performs stereo matching.
    Sophus::SE3f GrabImageStereo(const cv::Mat &imRectLeft,const cv::Mat &imRectRight, const double &timestamp, string filename);
    Sophus::SE3f GrabImageRGBD(const cv::Mat &imRGB,const cv::Mat &imD, const double &timestamp, string filename);
    Sophus::SE3f GrabImageMonocular(const cv::Mat &im, const double &timestamp, string filename);

    void GrabImuData(const IMU::Point &imuMeasurement);

    void SetLocalMapper(LocalMapping* pLocalMapper);
    void SetLoopClosing(LoopClosing* pLoopClosing);
    void SetViewer(Viewer* pViewer);
    void SetStepByStep(bool bSet);
    bool GetStepByStep();

    // Load new settings
    // The focal lenght should be similar or scale prediction will fail when projecting points
    void ChangeCalibration(const string &strSettingPath);

    // Use this function if you have deactivated local mapping and you only want to localize the camera.
    void InformOnlyTracking(const bool &flag);

    void UpdateFrameIMU(const float s, const IMU::Bias &b, KeyFrame* pCurrentKeyFrame);
    KeyFrame* GetLastKeyFrame()
    {
        return mpLastKeyFrame;
    }

    void CreateMapInAtlas();
    //std::mutex mMutexTracks;

    //--
    void NewDataset();
    int GetNumberDataset();
    int GetMatchesInliers();

    //DEBUG
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, string strFolder="");
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, Map* pMap);

    float GetImageScale();

#ifdef REGISTER_LOOP
    void RequestStop();
    bool isStopped();
    void Release();
    bool stopRequested();
#endif

public:

    // Tracking states
    enum eTrackingState{
        SYSTEM_NOT_READY=-1,
        NO_IMAGES_YET=0,
        NOT_INITIALIZED=1,
        OK=2,
        RECENTLY_LOST=3,
        LOST=4,
        OK_KLT=5
    };

    eTrackingState mState;
    eTrackingState mLastProcessedState;

    // Input sensor
    int mSensor;

    // Current Frame
    Frame mCurrentFrame;
    Frame mLastFrame;

    cv::Mat mImGray;

    // Initialization Variables (Monocular)
    std::vector<int> mvIniLastMatches;
    std::vector<int> mvIniMatches;
    std::vector<cv::Point2f> mvbPrevMatched;
    std::vector<cv::Point3f> mvIniP3D;
    Frame mInitialFrame;

    // Lists used to recover the full camera trajectory at the end of the execution.
    // Basically we store the reference keyframe for each frame and its relative transformation
    list<Sophus::SE3f> mlRelativeFramePoses;
    list<KeyFrame*> mlpReferences;
    list<double> mlFrameTimes;
    list<bool> mlbLost;

    // frames with estimated pose
    int mTrackedFr;
    bool mbStep;

    // True if local mapping is deactivated and we are performing only localization
    bool mbOnlyTracking;

    void Reset(bool bLocMap = false);
    void ResetActiveMap(bool bLocMap = false);

    float mMeanTrack;
    bool mbInitWith3KFs;
    double t0; // time-stamp of first read frame
    double t0vis; // time-stamp of first inserted keyframe
    double t0IMU; // time-stamp of IMU initialization
    bool mFastInit = false;


    vector<MapPoint*> GetLocalMapMPS();

    bool mbWriteStats;
    std::string mTagInfoCsvPath;
    std::map<int, std::map<int, TagWorldCornerInfo>> mmTagWorldInfo;
    std::vector<TagDetectionOverlay> mvTagDetections;
    int mFirstTrackedTagId = -1;
    int mFirstTagMissedFrames = 0;
    bool mbTagCorrectionSystemEnabled = true;
    bool mbTagObservationPlaneOnlyEnabled = true;
    std::string mTagCornerOrderName = "bl_br_tr_tl";
    int mnTagBottomEdgeCorner0 = 0;
    int mnTagBottomEdgeCorner1 = 1;
    cv::Point3d mTagWorldUpAxis = cv::Point3d(0.0, 0.0, 1.0);
    cv::Matx33d mTagWorldInputToTagWorldR = cv::Matx33d::eye();
    cv::Vec3d mTagWorldInputToTagWorldT = cv::Vec3d(0.0, 0.0, 0.0);
    double mTagWorldInputToTagWorldScale = 1.0;
    bool mbTagAlignmentSolved = false;
    bool mbMapFrameIsTagWorld = false;
    bool mbTagFirstTagENUInitEnabled = false;
    bool mbTagFirstTagENUApplyToActiveMap = true;
    bool mbTagPostInitExtensionsEnabled = true;
    bool mbTagBestFitCorrectionEnabled = false;
    std::vector<TagSegmentObservation> mvFirstTagObservations;
    std::array<cv::Point3d, 4> mFirstTagCornersInS{};
    bool mbTagFirstReferencePlaneValid = false;
    cv::Point3d mTagFirstReferencePlaneOrigin = cv::Point3d(0.0, 0.0, 0.0);
    cv::Point3d mTagFirstReferencePlaneNormal = cv::Point3d(0.0, 0.0, 1.0);
    double mTagFirstReferencePlaneMaxResidualM = 0.75;
    cv::Matx33d mRTagWorldFromS = cv::Matx33d::eye();
    cv::Vec3d mtTagWorldFromS = cv::Vec3d(0.0, 0.0, 0.0);
    double mScaleTagWorldFromS = 1.0;
    cv::Matx33d mRTagBestFitCorrection = cv::Matx33d::eye();
    cv::Vec3d mtTagBestFitCorrection = cv::Vec3d(0.0, 0.0, 0.0);
    double mScaleTagBestFitCorrection = 1.0;
    std::map<int, TagObservedMapEstimate> mmObservedTagMapEstimates;
    std::map<int, TagInitScaleEstimate> mmTagInitScaleEstimates;
    bool mbTagMultiInitSolved = false;
    double mTagMultiInitBestRmseM = std::numeric_limits<double>::infinity();
    int mTagMultiInitBestFrame = -1;
    int mLastTagMultiInitReportFrame = -1;
    std::vector<TagInitCornerRayObservation> mvTagInitObservations;
    std::map<unsigned long, std::vector<KeyFrameTagObservation> > mmKeyFrameTagObservations;
    std::map<int, TagVisibilitySpan> mmActiveTagVisibilitySpans;
    std::vector<TagVisibilitySpan> mvClosedTagVisibilitySpans;
    std::map<std::pair<int, int>, TagSim3BridgeConstraint> mmTagSim3BridgeConstraints;
    mutable std::mutex mMutexTagObservations;
    unsigned long mnLastTagLocalBAKeyFrameId = 0;
    int mnTagMultiInitMinDistinctTags = 2;
    int mnTagMultiInitMinKeyframes = 10;
    int mnTagMultiInitMinTriangulatedCorners = 8;
    int mnTagMultiInitMinObservationsPerCorner = 2;
    double mTagMultiInitMinRayBaselineSlam = 0.10;
    double mTagMultiInitMaxTriangulationRmsePx = 5.0;
    double mTagMultiInitMaxAcceptedRmseM = 2.0;
    double mTagMultiInitMaxRmseGrowthFactor = 1.5;
    double mTagLocalBAMaxCenterShiftM = 1.5;
    double mTagLocalBAMaxRotationDeltaDeg = 8.0;
    double mTagLocalBAMinInlierRatio = 0.7;
    double mTagLocalBAMaxInitialRMSEPx = 300.0;
    double mTagLocalBAMaxFinalRMSEPx = 5.0;
    double mTagLocalBARelativePoseWeight = 10000.0;
    bool mbTagSegmentLoopEdgeConstraintsEnabled = true;
    double mTagSegmentLoopEdgeConstraintWeight = 10000.0;
    double mTagLocalBAMinProjectedDetectedEdgeRatio = 0.5;
    double mTagLocalBAMaxProjectedDetectedEdgeRatio = 2.0;
    bool mbTagHeightConstraintEnabled = false;
    double mTagHeightConstraintCameraMinusTagM = 1.70;
    double mTagHeightConstraintBottomEdgeGroundOffsetM = 0.0;
    double mTagHeightConstraintSigmaM = 0.35;
    int mnTagLocalBAMaxAdjustKeyFrames = 12;
    int mnTagLocalBAMaxFrameGap = 120;
    int mnTagLocalBAFallbackKeyFrameGap = 24;
    bool mbTagForceKeyFrameEnabled = false;
    double mTagForceKeyFrameMinMeanEdgePx = 0.0;
    int mnTagForceKeyFrameMinSegmentObservations = 5;
    int mnTagForceKeyFrameMinFrameGap = 1;
    bool mbTagSegmentRangingUseVisualRotation = true;
    int mnSim3WindowVariant = 0;
    std::string mJointCornerSeed = "off";
    double mJointPitchNoiseRadiusPx = 0;
    bool mbSim3VerifyDisabledPath = false;
    bool mbTagOnlineMapUpdateEnabled = true;
    std::string mSim3AuditDirectory;
    bool mbTagSegmentAnchorUseTagOrientation = false;
    bool mbTagSegmentForceDualAnchorFromThirdTagEnabled = false;
    bool mbTagSegmentCorrectionTrajectoryOnlyEnabled = false;
    bool mbTagSegmentCorrectionTrajectoryOnlyIncludeDiagnostic = false;
    std::string mTagSegmentCorrectionTrajectoryOnlyPath = "OUT/TagSegmentCorrectedKeyFrameTrajectoryTUM.txt";
    std::map<KeyFrame*, Sophus::SE3f> mmTagSegmentTrajectoryOnlyCorrectedPoses;
    std::mutex mMutexTagSegmentTrajectoryOnly;
    int mnTagSegmentCorrectionExecutedCommandCount = 0;
    std::set<std::pair<int, int> > msTagSegmentCorrectionExecuted;
    bool mbTagSegmentOptimizerEnabled = true;
    bool mbTagSegmentOptimizerMoveMapPoints = true;
    int mnTagVisibilityEndAfterMissedFrames = 10;
    std::set<int> msTagSegmentOptimizerHandledTags;
    std::set<std::pair<int, int> > msTagSegmentOptimizerHandledEdges;
    std::map<std::pair<int, int>, TagPairCorrectionEpochState>
        mmTagSegmentOptimizerHandledEdgeEpochs;
    std::vector<CommittedTagSegmentCorrectionField> mvCommittedTagSegmentCorrectionFields;
    std::set<int> msTagSegmentOptimizerPriorityTags;
    std::map<int, TagEncounterPolicyState> mmTagEncounterPolicies;
    int mnTagSegmentRetryCooldownTag = -1;
    unsigned long mnTagSegmentRetryCooldownCurrentKF = 0;
    int mnTagSegmentRetryCooldownUntilFrameId = -1;
    std::mutex mMutexTagSegmentOptimizerState;
    std::mutex mMutexTagSegmentRecovery;
    std::unique_ptr<TagCorrectionWorker> mpTagCorrectionWorker;
    // Used only by the mapper; pin the event frontier across stale-snapshot retries.
    // Map, left tag and last measured KF, right tag and last measured KF.
    using TagSegmentEvent = std::tuple<unsigned long,int,unsigned long,int,unsigned long>;
    std::pair<uint64_t,TagSegmentEvent> mTagWorkerEvent;
    unsigned long mTagWorkerFrontier = 0;
    void ReceiveTagCornerResult(const Frame& input);
    void InstallInputFrame(const Frame& input);
    std::unique_ptr<Frame> mpPreviousTagFrame;
    // Frontend-only pending context: set by a successful map handoff, retained
    // across image/output/export boundaries, consumed by actual TLM preparation.
    bool mbTagJoinedAtImageBoundary = false;
    void ResetTagCorrectionWorker();
    std::mutex mMutexTagSegmentTransaction;
    std::unique_ptr<TagSegmentTransactionPlan> mpPendingTagSegmentTransaction;
    bool mbTagSegmentTransactionCommitting = false;
    uint64_t mnNextTagSegmentTransactionPlanId = 1;
    unsigned long mnTagSegmentLoopClosingSuppressUntilFrameId = 0;
    uint64_t mnTagSegmentLoopClosingSuppressPlanId = 0;
    int mnTagSegmentLoopClosingSuppressFirstTag = -1;
    int mnTagSegmentLoopClosingSuppressCurrentTag = -1;
    int mnTagSegmentOwnedMapBigChangeIdx = 0;
    unsigned long mnTagSegmentOwnedMapBigChangeSuppressUntilFrameId = 0;
    enum class TagSegmentTrackingRecoveryPhase
    {
        Inactive = 0,
        Projection = 1,
        Settling = 2
    };
    enum class CorrectedMapHandoffSource
    {
        Inactive = 0,
        TagSegment = 1
    };
    enum class CorrectedMapHandoffPhase
    {
        Inactive = 0,
        Active = 1
    };
    bool mbPendingTagSegmentTrackingRecovery = false;
    TagSegmentTrackingRecoveryPhase mTagSegmentTrackingRecoveryPhase =
        TagSegmentTrackingRecoveryPhase::Inactive;
    int mnTagSegmentTrackingRecoveryFramesRemaining = 0;
    uint64_t mnTagSegmentRecoveryPlanId = 0;
    unsigned long mnTagSegmentRecoveryMainKFId = 0;
    unsigned long mnTagSegmentRecoveryReleaseKFId = 0;
    int mnTagSegmentRecoveryReleaseProjectionWarmupHoldsRemaining = 0;
    int mnTagSegmentRecoveryProjectionCoherentCarryFrames = 0;
    int mnTagSegmentRecoveryProjectionHealthyFrames = 0;
    int mnTagSegmentRecoveryPostReleaseKFCount = 0;
    unsigned long mnTagSegmentRecoveryFirstPostReleaseKFId = 0;
    int mnTagSegmentRecoveryRejectedThinFirstSuccessorCount = 0;
    bool mbTagSegmentRecoveryBridgeTighteningActive = false;
    bool mbTagSegmentRecoveryBridgeTighteningValidated = false;
    bool mbTagSegmentRecoveryBridgeTighteningPairwiseConfirmed = false;
    int mnTagSegmentRecoveryBudgetExtensions = 0;
    bool mbTagSegmentRecoveryFinalBridgeCreated = false;
    bool mbTagSegmentRecoveryReleasePending = false;
    bool mbTagSegmentPreviousFrameContractCarried = false;
    std::vector<unsigned long> mvTagSegmentRecoveryCandidateKFIds;
    std::vector<unsigned long> mvTagSegmentRecoveryProjectionLocalKFIds;
    std::vector<unsigned long> mvTagSegmentRecoveryProjectionLocalMPIds;
    std::vector<unsigned long> mvTagSegmentRecoverySettlingLocalKFIds;
    std::vector<unsigned long> mvTagSegmentRecoverySettlingLocalMPIds;
    std::vector<unsigned long> mvTagSegmentRecoveryProtectedKFIds;
    bool mbCorrectedMapHandoffActive = false;
    CorrectedMapHandoffSource mCorrectedMapHandoffSource =
        CorrectedMapHandoffSource::Inactive;
    CorrectedMapHandoffPhase mCorrectedMapHandoffPhase =
        CorrectedMapHandoffPhase::Inactive;
    uint64_t mnCorrectedMapHandoffPlanId = 0;
    unsigned long mnCorrectedMapHandoffMapId = 0;
    int mnCorrectedMapHandoffMapChangeIndex = 0;
    unsigned long mnCorrectedMapHandoffMainKFId = 0;
    unsigned long mnCorrectedMapHandoffAnchorKFId = 0;
    unsigned long mnCorrectedMapHandoffReleaseKFId = 0;
    unsigned long mnCorrectedMapHandoffFirstPostReleaseKFId = 0;
    int mnCorrectedMapHandoffFramesRemaining = 0;
    int mnCorrectedMapHandoffHealthyFrames = 0;
    int mnCorrectedMapHandoffFirstTag = -1;
    int mnCorrectedMapHandoffCurrentTag = -1;
    std::string mCorrectedMapHandoffEventPolicy;
    std::vector<unsigned long> mvCorrectedMapHandoffCorrectedKFIds;
    std::vector<unsigned long> mvCorrectedMapHandoffCorrectedMPIds;
    std::shared_ptr<const TagPointIdQuery> mpCorrectedMapHandoffPointQuery;
    bool mbTagSegmentPostReleaseHandoffActive = false;
    uint64_t mnTagSegmentPostReleasePlanId = 0;
    unsigned long mnTagSegmentPostReleaseStartFrameId = 0;
    unsigned long mnTagSegmentPostReleaseNormalKFId = 0;
    unsigned long mnTagSegmentPostReleaseNormalKFFrameId = 0;
    std::vector<unsigned long> mvTagSegmentPostReleaseLocalKFIds;
    std::vector<unsigned long> mvTagSegmentPostReleaseProtectedKFIds;
    bool mbLoopMapChangeHandoffActive = false;
    int mnLoopMapChangeHandoffBigChangeIdx = 0;
    unsigned long mnLoopMapChangeHandoffStartFrameId = 0;
    unsigned long mnLoopMapChangeHandoffNormalKFId = 0;
    unsigned long mnLoopMapChangeHandoffNormalKFFrameId = 0;
    unsigned long mnLoopMapChangeHandoffPendingNormalKFId = 0;
    unsigned long mnLoopMapChangeHandoffPendingNormalKFFrameId = 0;
    size_t mnLoopMapChangeHandoffPendingNormalKFLastOwnerObservations = 0;
    int mnLoopMapChangeHandoffPendingNormalKFStalledFrames = 0;
    bool mbLoopMapChangeHandoffPendingOwnerFromTailRepair = false;
    bool mbLoopMapChangeHandoffNormalOwnerFromTailRepair = false;
    bool mbLoopMapChangeHandoffPendingOwnerWeakFirst = false;
    bool mbLoopMapChangeHandoffNormalOwnerWeakFirst = false;
    bool mbLoopMapChangeHandoffSuccessorValidated = false;
    int mnLoopMapChangeHandoffHealthyFrames = 0;
    bool mbLoopMapChangeHandoffReleaseReadyAfterMinTail = false;
    unsigned long mnLoopMapChangeHandoffReleaseProofFrameId = 0;
    int mnLoopMapChangeHandoffReleaseProofHealthyFrames = 0;
    unsigned long mnLoopMapChangeHandoffReleaseProofNormalKFId = 0;
    int mnLoopMapChangeHandoffLastReleaseBigChangeIdx = 0;
    unsigned long mnLoopMapChangeHandoffLastReleaseFrameId = 0;
    unsigned long mnLoopCorrectionSeedPreserveStartFrameId = 0;
    bool mbLoopCorrectionSeedPreserveExpired = false;
    int mnLastProcessedMapBigChangeIdx = 0;
    unsigned long mnLastProcessedLoopEssentialGraphCorrectionId = 0;
    unsigned long mnLoopMapChangeLastEGSyncFrameId = 0;
    double mdLoopMapChangeLastEGSyncCurrentCenterDeltaM = 0.0;
    double mdLoopMapChangeLastEGSyncLastCenterDeltaM = 0.0;
    double mdLoopMapChangeLastEGSyncPreLiveStepM = 0.0;
    double mdLoopMapChangeLastEGSyncLiveStepM = 0.0;
    bool mbLoopMapChangeLastEGSyncLargeLiveShift = false;
    std::vector<unsigned long> mvLoopMapChangeHandoffLocalKFIds;
    std::vector<unsigned long> mvLoopMapChangeHandoffProtectedKFIds;
    std::vector<unsigned long> mvTagSegmentPersistentAnchorKFIds;
    unsigned long mnLastTagLocalBAAnchorKeyFrameId = 0;
    unsigned long mnLastTagBridgeBAAnchorKeyFrameId = 0;
    // Protected by mMutexTagSegmentOptimizerState. A rejection does not advance the committed cursor.
    std::map<TagSegmentEvent,int> mmRejectedTagSegmentEpochs;

#ifdef REGISTER_TIMES
    void LocalMapStats2File();
    void TrackStats2File();
    void PrintTimeStats();

    vector<double> vdRectStereo_ms;
    vector<double> vdResizeImage_ms;
    vector<double> vdORBExtract_ms;
    vector<double> vdStereoMatch_ms;
    vector<double> vdIMUInteg_ms;
    vector<double> vdPosePred_ms;
    vector<double> vdLMTrack_ms;
    vector<double> vdNewKF_ms;
    vector<double> vdTrackTotal_ms;
#endif

protected:

    // Main tracking function. It is independent of the input sensor.
    void Track();

    // Map initialization for stereo and RGB-D
    void StereoInitialization();

    // Map initialization for monocular
    void MonocularInitialization();
    //void CreateNewMapPoints();
    void CreateInitialMapMonocular();

    void CheckReplacedInLastFrame();
    bool TrackReferenceKeyFrame();
    void UpdateLastFrame();
    bool TrackWithMotionModel();
    bool PredictStateIMU();

    bool Relocalization();
    bool RelocalizationWithCandidates(const std::vector<KeyFrame*>& vpCandidateKFs,
                                      const char* context_label = nullptr,
                                      bool update_last_reloc_frame_id = true);
    bool RecoverTrackingFromRecentVisualContext(Map* pCurrentMap,
                                                const char* context_label = nullptr);
    bool RelocalizeFromVisibleLockedTags(Map* pCurrentMap,
                                         const char* context_label = nullptr);
    void ClearLegacyTagSegmentHandoffStateLocked(const char* reason);
    void ClearTagSegmentRecoveryStateLocked();
    const char* CorrectedMapHandoffSourceName(
        CorrectedMapHandoffSource source) const;
    const char* CorrectedMapHandoffPhaseName(
        CorrectedMapHandoffPhase phase) const;
    void ArmCorrectedMapHandoffForTagSegmentLocked(
        const TagSegmentTransactionPlan& plan,
        unsigned long main_kf_id,
        const std::vector<unsigned long>& corrected_kf_ids,
        const std::vector<unsigned long>& corrected_mp_ids,
        std::shared_ptr<const TagPointIdQuery> point_query = {});
    void RefreshCorrectedMapHandoffLocked(const char* reason);
    void ClearCorrectedMapHandoffLocked(const char* reason);
    bool PrepareCorrectedMapHandoffTrackLocalMapContext(Map* pCurrentMap,
                                                        const char* reason);
    void ConsumeTagSegmentRecoveryFrameLocked(unsigned long frame_id,
                                             const char* reason);
    bool ExtendTagSegmentProjectionBudgetLocked(unsigned long frame_id,
                                                const char* reason);
    void EnterTagSegmentSettlingLocked(int frames_remaining);
    void RefreshTagSegmentRecoveryContractFromTrackingStateLocked();
    bool IsTagSegmentBridgeMaturingLocked() const;
    void ReleaseTagSegmentRecoveryKeyFrameProtectionLocked(const char* reason);
    void ArmTagSegmentPostReleaseHandoffLocked(unsigned long frame_id);
    void ClearTagSegmentPostReleaseHandoffLocked(const char* reason);
    void ArmLoopMapChangeHandoffLocked(Map* pCurrentMap,
                                       int big_change_idx,
                                       unsigned long frame_id,
                                       const std::vector<unsigned long>* preferred_kf_ids = nullptr,
                                       const char* reason = nullptr);
    void ClearLoopMapChangeHandoffLocked(Map* pCurrentMap, const char* reason);
    bool RecoverTrackingAfterLoopMapChange(Map* pCurrentMap,
                                           bool preserve_current_pose_seed = false,
                                           bool preserve_frame_matches = false,
                                           const char* context_label = nullptr,
                                           bool* weak_seed_preserved_out = nullptr);
    bool RecoverTrackingAfterCorrectedMapHandoff(Map* pCurrentMap,
                                                 const char* context_label = nullptr);
    bool ConsumeLoopEssentialGraphCorrection(Map* pCurrentMap,
                                             int big_change_idx,
                                             const char* reason);

    void UpdateLocalMap();
    void UpdateLocalPoints();
    void UpdateLocalKeyFrames();

    bool TrackLocalMap();
    void SearchLocalPoints();

    bool NeedNewKeyFrame();
    void CreateNewKeyFrame();

    // Perform preintegration from last frame
    void PreintegrateIMU();

    // Reset IMU biases and compute frame velocity
    void ResetFrameIMU();
    void TransformFrameToTagWorld(Frame& frame);
    void ApplySimilarityToFrame(Frame& frame,
                                const cv::Matx33d& R_tagworld_from_current,
                                const cv::Vec3d& t_tagworld_from_current,
                                double scale_tagworld_from_current);
    void SyncTrackingStateAfterTagSegmentApply(
        KeyFrame* pMainKF,
        const std::unordered_set<unsigned long>* pCorrectedKFIds = nullptr,
        bool preserve_live_center_offset = false,
        const std::map<unsigned long, double>* optimized_scene_scales = nullptr,
        bool current_already_returned = false, bool final_output_only = false,
        const TagMapCommit* publication = nullptr, Frame* current_frame = nullptr, Frame* previous_frame = nullptr);
    void RefreshObservedTagMapEstimatesAfterTagSegmentApply(
        Map* pMap,
        const std::unordered_set<unsigned long>& corrected_kf_ids,
        uint64_t plan_id,
        int first_tag,
        int current_tag,
        const char* source = "tag_segment_apply");
    bool QueueTagSegmentTransaction(TagSegmentTransactionPlan&& plan);
    bool ProcessPendingTagSegmentTransaction(Map* pCurrentMap, const Frame* boundary_input = nullptr, bool end_of_input = false);
    cv::Point3d ApplySimilarityToPoint(const cv::Point3d& point_current,
                                       const cv::Matx33d& R_tagworld_from_current,
                                       const cv::Vec3d& t_tagworld_from_current,
                                       double scale_tagworld_from_current) const;
    cv::Point3d TransformPointSToTagWorld(const cv::Point3d& point_s) const;
    bool ShouldForceTagKeyFrame(std::string* reason = nullptr);
    void UpdateTagVisibilitySpansForCurrentFrame();
    void ClearTagVisibilitySpans();
    void StampTagVisibilitySpansFromKeyFrame(
        KeyFrame* pKF,
        const std::vector<KeyFrameTagObservation>& observations);
    bool FindTagVisibilitySpan(int tag_id,
                               int anchor_start_frame_id,
                               int anchor_end_frame_id,
                               bool prefer_closed,
                               TagVisibilitySpan* pSpan) const;
    bool FindClosedTagVisibilitySpan(int tag_id,
                                     int anchor_start_frame_id,
                                     int anchor_end_frame_id,
                                     TagVisibilitySpan* pSpan) const;
    void ClearTagReferencePlaneState();
    void UpdateFirstTagReferencePlaneFromCurrentAlignment();
    bool ComputeTagGroundToReferencePlaneResidual(
        const std::array<cv::Point3d, 4>& corners_tagworld,
        double* signed_distance_m,
        double* abs_distance_m) const;
    bool IsTagEligibleForCorrection(
        int tag_id,
        double* plane_abs_distance_m = nullptr) const;
    void CacheTagEncounterPolicyState(int tag_id,
                                      TagEncounterPolicyKind kind,
                                      unsigned long current_kf,
                                      int current_frame);
    TagEncounterPolicyState GetTagEncounterPolicyState(int tag_id);
    void CacheCurrentKeyFrameTagObservations(KeyFrame* pKF);
    void AccumulateTagInitObservations();
    bool TryComputeTagMultiInitSim3();
    bool mbMapUpdated;

    // Imu preintegration from last frame
    IMU::Preintegrated *mpImuPreintegratedFromLastKF;

    // Queue of IMU measurements between frames
    std::list<IMU::Point> mlQueueImuData;

    // Vector of IMU measurements from previous to current frame (to be filled by PreintegrateIMU)
    std::vector<IMU::Point> mvImuFromLastFrame;
    std::mutex mMutexImuQueue;

    // Imu calibration parameters
    IMU::Calib *mpImuCalib;

    // Last Bias Estimation (at keyframe creation)
    IMU::Bias mLastBias;

    // In case of performing only localization, this flag is true when there are no matches to
    // points in the map. Still tracking will continue if there are enough matches with temporal points.
    // In that case we are doing visual odometry. The system will try to do relocalization to recover
    // "zero-drift" localization to the map.
    bool mbVO;

    //Other Thread Pointers
    LocalMapping* mpLocalMapper;
    LoopClosing* mpLoopClosing;

    //ORB
    ORBextractor* mpORBextractorLeft, *mpORBextractorRight;
    ORBextractor* mpIniORBextractor;

    //BoW
    ORBVocabulary* mpORBVocabulary;
    KeyFrameDatabase* mpKeyFrameDB;

    // Initalization (only for monocular)
    bool mbReadyToInitializate;
    bool mbSetInit;

    //Local Map
    KeyFrame* mpReferenceKF;
    std::vector<KeyFrame*> mvpLocalKeyFrames;
    std::vector<MapPoint*> mvpLocalMapPoints;
    
    // System
    System* mpSystem;
    
    //Drawers
    Viewer* mpViewer;
    FrameDrawer* mpFrameDrawer;
    MapDrawer* mpMapDrawer;
    bool bStepByStep;

    //Atlas
    Atlas* mpAtlas;

    //Calibration matrix
    cv::Mat mK;
    Eigen::Matrix3f mK_;
    cv::Mat mDistCoef;
    float mbf;
    float mImageScale;

    float mImuFreq;
    double mImuPer;
    bool mInsertKFsLost;

    //New KeyFrame rules (according to fps)
    int mMinFrames;
    int mMaxFrames;

    int mnFirstImuFrameId;
    int mnFramesToResetIMU;

    // Threshold close/far points
    // Points seen as close by the stereo/RGBD sensor are considered reliable
    // and inserted from just one frame. Far points requiere a match in two keyframes.
    float mThDepth;

    // For RGB-D inputs only. For some datasets (e.g. TUM) the depthmap values are scaled.
    float mDepthMapFactor;

    //Current matches in frame
    int mnMatchesInliers;

    //Last Frame, KeyFrame and Relocalisation Info
    KeyFrame* mpLastKeyFrame;
    unsigned int mnLastKeyFrameId;
    unsigned int mnLastRelocFrameId;
    double mTimeStampLost;
    double time_recently_lost;

    unsigned int mnFirstFrameId;
    unsigned int mnInitialFrameId;
    unsigned int mnLastInitFrameId;

    bool mbCreatedMap;

    //Motion Model
    bool mbVelocity{false};
    Sophus::SE3f mVelocity;

    //Color order (true RGB, false BGR, ignored if grayscale)
    bool mbRGB;
    bool mbTagDetectionEnabled = false;
    std::string mTagDictionaryName = "tag36h11";
    std::shared_ptr<const cv::aruco::ArucoDetector> mpTagDetector;
    std::unique_ptr<TagImageWorker> mpTagImageWorker;

    list<MapPoint*> mlpTemporalPoints;

    //int nMapChangeIndex;

    int mnNumDataset;

    ofstream f_track_stats;

    ofstream f_track_times;
    double mTime_PreIntIMU;
    double mTime_PosePred;
    double mTime_LocalMapTrack;
    double mTime_NewKF_Dec;

    GeometricCamera* mpCamera, *mpCamera2;

    int initID, lastID;

    Sophus::SE3f mTlr;

    void newParameterLoader(Settings* settings);

#ifdef REGISTER_LOOP
    bool Stop();

    bool mbStopped;
    bool mbStopRequested;
    bool mbNotStop;
    std::mutex mMutexStop;
#endif

public:
    cv::Mat mImRight;
};

} //namespace ORB_SLAM

#endif // TRACKING_H
