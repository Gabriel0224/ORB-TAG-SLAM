#ifndef TAGSEGMENTOPTIMIZER_H
#define TAGSEGMENTOPTIMIZER_H

#include "TagMapValues.h"
#include "Optimizer.h"

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ORB_SLAM3
{

class KeyFrame;
class Map;
class Tracking;
struct JointCornerJob;
struct TagMapPreparation;
namespace TagVisualBundleAdjustment { struct Work; }

struct TagObservationKfSpan
{
    int tag_id = -1;
    unsigned long start_kf_id = 0;
    unsigned long end_kf_id = 0;
    int start_frame_id = -1;
    int end_frame_id = -1;
    bool closed = false;

    bool IsValid() const
    {
        return tag_id >= 0 &&
               start_frame_id >= 0 &&
               end_frame_id >= start_frame_id &&
               end_kf_id >= start_kf_id;
    }
};

struct TagSegmentTransactionPlan
{
    uint64_t plan_id = 0;
    unsigned long map_id = 0;
    int map_change_index = 0;
    int worker_big_change = -1;
    std::shared_ptr<const TagMapPreparation> prepared_map;
    std::map<unsigned long, Sophus::SE3f> worker_source_poses;
    // Only already accepted history is a live fixed constraint. The remaining
    // estimates and relative edges belong to this immutable numerical task.
    std::map<unsigned long, Sophus::SE3f> worker_fixed_poses;
    std::set<std::pair<unsigned long,unsigned long>> worker_source_edges;
    int first_tag = -1;
    int current_tag = -1;
    unsigned long first_kf = 0;
    unsigned long first_anchor_last_kf = 0;
    unsigned long current_kf = 0;
    unsigned long main_kf = 0;
    unsigned long matched_kf = 0;
    int first_frame = -1;
    int current_frame = -1;
    int active_tags = 0;
    // Identify the visit that produced this plan so a later visit to the same
    // tag pair remains eligible for correction.
    int pair_epoch_segment_index = -1;
    int pair_epoch_min_segment_gap = 0;
    unsigned long pair_epoch_min_kf_gap = 0;
    int first_tag_observations = 0;
    int current_tag_observations = 0;
    std::string event_policy = "unknown";
    bool move_map_points = true;
    bool online_map_update_enabled = true;
    int sim3_variant = 0;
    std::string trial_audit_directory;
    std::map<unsigned long, double> optimized_scene_scales;
    bool use_rotation_in_transfer = true;
    bool use_tag_orientation_in_anchor = false;
    bool use_corner_observations_in_ba = false;
    cv::Matx33d R_tagworld_from_s = cv::Matx33d::eye();
    cv::Vec3d t_tagworld_from_s = cv::Vec3d(0.0, 0.0, 0.0);
    double scale_tagworld_from_s = 1.0;
    TagObservationKfSpan first_observation_span;
    TagObservationKfSpan current_observation_span;
    bool used_tag_span_relation_transfer = false;
    bool used_rigid_span_bootstrap = false;
    TagKeyframePoseMap fixed_pose_overrides_tagworld;
    std::vector<unsigned long> fixed_kf_ids;
    std::vector<unsigned long> adjust_kf_ids;
    std::vector<unsigned long> window_kf_ids;
    TagLocalWindowObservationVector observations;
    int required_inliers = 0;
    Optimizer::TagLocalWindowOptimizationResult optimization;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

// Read-only summary of a committed tag correction for comparison with loop closure.
struct TagSegmentCorrectionField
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
    std::map<unsigned long, Sophus::SE3f> before_poses;
    std::map<unsigned long, Sophus::SE3f> after_poses;
    std::vector<unsigned long> corrected_kf_ids;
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

class TagSegmentOptimizer
{
public:
    enum class BuildOutcome { NotBuilt, Prepared, Ready, Cancelled };
    struct Input
    {
        int first_tag = -1;
        int current_tag = -1;
        unsigned long first_kf = 0;
        unsigned long first_anchor_last_kf = 0;
        unsigned long current_kf = 0;
        unsigned long main_kf = 0;
        unsigned long matched_kf = 0;
        int first_frame = -1;
        int current_frame = -1;
        int active_tags = 0;
        int first_tag_observations = 0;
        int current_tag_observations = 0;
        std::string event_policy = "unknown";
        bool move_map_points = true;
        int sim3_variant = 0;
        std::string joint_corner_seed = "off";
        double joint_pitch_noise_radius_px = 0;
        std::string sim3_audit_directory;
        bool use_rotation_in_transfer = true;
        bool use_visual_rotation_for_center_ranging = true;
        bool use_tag_orientation_in_anchor = false;
        bool use_corner_observations_in_ba = false;
        bool loop_edge_constraints_enabled = true;
        double loop_edge_constraint_weight = 10000.0;
        double min_inlier_ratio = 0.7;
        double max_final_rmse_px = 5.0;
        double max_center_shift_m = 25.0;
        double max_rotation_delta_deg = 45.0;
        bool height_prior_enabled = false;
        double camera_minus_tag_height_m = 1.70;
        double height_prior_sigma_m = 0.35;
        Eigen::Vector3d height_prior_axis_tagworld = Eigen::Vector3d::UnitZ();
        cv::Matx33d R_tagworld_from_s = cv::Matx33d::eye();
        cv::Vec3d t_tagworld_from_s = cv::Vec3d(0.0, 0.0, 0.0);
        double scale_tagworld_from_s = 1.0;
        TagObservationKfSpan first_observation_span;
        TagObservationKfSpan current_observation_span;
        TagKeyframePoseMap fixed_pose_overrides_tagworld;
        std::map<unsigned long, double> adjust_pose_prior_weights;
        std::vector<KeyFrame*> fixed_kfs;
        std::vector<KeyFrame*> adjust_kfs;
        std::vector<KeyFrame*> window_kfs;
        TagLocalWindowObservationVector observations;

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };

    struct Result
    {
        bool ok = false;
        bool applied = false;
        BuildOutcome build_outcome = BuildOutcome::NotBuilt;
        std::string cancellation_stage;
        std::map<unsigned long, double> optimized_scene_scales;
        int required_inliers = 0;
        int corrected_kfs = 0;
        int corrected_mps = 0;
        int ref_based_corrected_mps = 0;
        int observer_fallback_corrected_mps = 0;
        int fused_replacements_pass1 = 0;
        int fused_replacements_pass2 = 0;
        int updated_connections = 0;
        bool essential_graph_optimized = false;
        int corrected_sim3_entries = 0;
        int non_corrected_sim3_entries = 0;
        int loop_connection_kfs = 0;
        int loop_connection_edges = 0;
        int valid_scope_kfs = 0;
        int current_side_scope_kfs = 0;
        int current_side_scope_mps = 0;
        int matched_side_scope_kfs = 0;
        int matched_side_scope_mps = 0;
        int cross_side_obs_before_fuse = 0;
        int cross_side_obs_after_fuse_pass1 = 0;
        int cross_side_obs_after_fuse_pass2 = 0;
        std::string fuse_pass1_status = "not_run";
        std::string fuse_pass2_status = "not_run";
        std::string essential_graph_status = "not_run";
        std::map<unsigned long, Sophus::SE3f> corrected_poses;
        unsigned long publication_reference_kf = 0;
        // Ordinary middle cameras actually optimized by the visual BA; measured
        // boundary and nonparticipating handoff protection are kept separately.
        std::set<unsigned long> visual_ba_adjustable_kfs;
        std::map<unsigned long, Sophus::SE3f> non_corrected_poses;
        std::vector<unsigned long> corrected_mp_ids;
        std::vector<std::pair<unsigned long, unsigned long> > fused_replacement_pairs_pass1;
        std::vector<std::pair<unsigned long, unsigned long> > fused_replacement_pairs_pass2;
        TagSegmentCorrectionField correction_field;
        Optimizer::TagLocalWindowOptimizationResult optimization;

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };

    static bool BuildPlan(const Input& input,
                          Map* pMap,
                          bool* pbStopFlag,
                          uint64_t plan_id,
                          TagSegmentTransactionPlan& plan,
                          Result& result, JointCornerJob* job = nullptr);
    static bool CheckJointSnapshot(TagSegmentTransactionPlan& plan, Map* map, bool extend);
    static bool PropagateJointTail(TagSegmentTransactionPlan& plan,
                                   const std::map<unsigned long,Sophus::SE3f>& current);
    static bool CancelSim3Plan(uint64_t plan_id, const char* stage,
                              const std::string& audit_directory,
                              TagSegmentTransactionPlan& plan, Result& result);
    static bool BuildLegacyPlanForAudit(const Input& input, Map* pMap, bool* pbStopFlag,
                                       uint64_t plan_id, TagSegmentTransactionPlan& plan,
                                       Result& result);
    static bool ApplyBootstrapPlan(const TagSegmentTransactionPlan& plan,
                                   Map* pMap,
                                   Result& result);
    static bool ApplyMapPlan(const TagSegmentTransactionPlan& plan, Map* map, Result& result,
                             std::ostream* staged_audit = nullptr, const TagMapValues& access = {},
                             TagVisualBundleAdjustment::Work* visual_ba = nullptr);
    static bool ApplyPlan(const TagSegmentTransactionPlan& plan,
                          Map* pMap,
                          Tracking* pTracker,
                          Result& result);
};

} // namespace ORB_SLAM3

#endif // TAGSEGMENTOPTIMIZER_H
