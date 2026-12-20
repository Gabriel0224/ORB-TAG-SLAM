#include "TagSegmentOptimizer.h"
#include "TagCorrectionWorker.h"
#include "TagMapPreparation.h"
#include "TagMapWrites.h"
#include "WindowSim3Trial.h"
#include "TagCornerRange.h"
#include "TagSharedRotation.h"
#include "TagVisualBundleAdjustment.h"
#include "JointTagWindow.h"
#include "WindowSim3MidOnly.h"
#include <Eigen/SVD>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "KeyFrame.h"
#include "LoopClosing.h"
#include "Map.h"
#include "MapPoint.h"
#include "ORBmatcher.h"
#include "Tracking.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ORB_SLAM3
{

namespace
{

using CorrectedPoseMap = std::map<KeyFrame*, g2o::Sim3>;

std::string SummarizeKeyFrameIds(const std::vector<KeyFrame*>& keyframes,
                                 const size_t max_ids = 12);
std::string SummarizeObservationSpan(const TagObservationKfSpan& span);
bool IsWithinObservationSpan(const unsigned long kf_id,
                             const TagObservationKfSpan& span);
double RotationDeltaDeg(const Eigen::Matrix3d& R_a,
                        const Eigen::Matrix3d& R_b);

Eigen::Vector3f CameraCenterFromTcw(const Sophus::SE3f& Tcw)
{
    return Tcw.inverse().translation();
}

std::unordered_map<unsigned long, double> EstimateLocalSceneScalesByKF(
    const std::vector<KeyFrame*>& scope_kfs,
    const std::map<KeyFrame*, Sophus::SE3f>& before_scope_poses, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> sorted_kfs;
    sorted_kfs.reserve(scope_kfs.size());
    for(KeyFrame* pKF : scope_kfs)
    {
        if(!pKF || access.Bad(pKF))
            continue;
        if(before_scope_poses.find(pKF) == before_scope_poses.end())
            continue;
        sorted_kfs.push_back(pKF);
    }
    std::sort(sorted_kfs.begin(), sorted_kfs.end(),
              [](KeyFrame* a, KeyFrame* b)
              {
                  return a && b ? a->mnId < b->mnId : a < b;
              });
    sorted_kfs.erase(std::unique(sorted_kfs.begin(), sorted_kfs.end()),
                     sorted_kfs.end());

    std::unordered_map<unsigned long, std::vector<double> > scale_samples;
    scale_samples.reserve(sorted_kfs.size() * 2);

    for(size_t i = 1; i < sorted_kfs.size(); ++i)
    {
        KeyFrame* pPrev = sorted_kfs[i - 1];
        KeyFrame* pCurr = sorted_kfs[i];
        if(!pPrev || !pCurr)
            continue;
        auto prev_before_it = before_scope_poses.find(pPrev);
        auto curr_before_it = before_scope_poses.find(pCurr);
        if(prev_before_it == before_scope_poses.end() ||
           curr_before_it == before_scope_poses.end())
        {
            continue;
        }

        const Eigen::Vector3f C_prev_before =
            CameraCenterFromTcw(prev_before_it->second);
        const Eigen::Vector3f C_curr_before =
            CameraCenterFromTcw(curr_before_it->second);
        const Eigen::Vector3f C_prev_after =
            CameraCenterFromTcw(access.Pose(pPrev));
        const Eigen::Vector3f C_curr_after =
            CameraCenterFromTcw(access.Pose(pCurr));
        const double before_dist =
            (C_curr_before - C_prev_before).norm();
        const double after_dist =
            (C_curr_after - C_prev_after).norm();
        if(!std::isfinite(before_dist) || !std::isfinite(after_dist) ||
           before_dist <= 1e-6 || after_dist <= 1e-6)
        {
            continue;
        }

        const double scene_scale = after_dist / before_dist;
        if(!std::isfinite(scene_scale) ||
           scene_scale <= 1e-6 ||
           scene_scale > 1e6)
        {
            continue;
        }
        scale_samples[pPrev->mnId].push_back(scene_scale);
        scale_samples[pCurr->mnId].push_back(scene_scale);
    }

    std::unordered_map<unsigned long, double> scales_by_kf;
    scales_by_kf.reserve(scale_samples.size());
    for(auto& pair : scale_samples)
    {
        std::vector<double>& samples = pair.second;
        if(samples.empty())
            continue;
        std::sort(samples.begin(), samples.end());
        const size_t mid = samples.size() / 2;
        double scale = samples[mid];
        if(samples.size() % 2 == 0)
            scale = 0.5 * (samples[mid - 1] + samples[mid]);
        if(std::isfinite(scale) && scale > 1e-6)
            scales_by_kf[pair.first] = scale;
    }

    return scales_by_kf;
}

double SecondsSince(const std::chrono::steady_clock::time_point& t0)
{
    return std::chrono::duration_cast<std::chrono::duration<double> >(
        std::chrono::steady_clock::now() - t0).count();
}

void RecordCorrectedMapPointId(TagSegmentOptimizer::Result& result,
                               const unsigned long id)
{
    result.corrected_mp_ids.push_back(id);
}

void NormalizeCorrectedMapPointIds(TagSegmentOptimizer::Result& result)
{
    std::sort(result.corrected_mp_ids.begin(), result.corrected_mp_ids.end(),
              [](unsigned long a, unsigned long b){ return a > b; });
    result.corrected_mp_ids.erase(
        std::unique(result.corrected_mp_ids.begin(), result.corrected_mp_ids.end()),
        result.corrected_mp_ids.end());
}

// Summarize the correction already applied to the map without repeating any writes.
void PopulateTagSegmentCorrectionField(const TagSegmentTransactionPlan& plan,
                                       TagSegmentOptimizer::Result& result)
{
    TagSegmentCorrectionField field;
    field.plan_id = plan.plan_id;
    field.map_id = plan.map_id;
    field.first_tag = plan.first_tag;
    field.current_tag = plan.current_tag;
    field.first_kf = plan.first_kf;
    field.current_kf = plan.current_kf;
    field.main_kf = plan.main_kf;
    field.matched_kf = plan.matched_kf;
    field.event_policy = plan.event_policy;
    field.before_poses = result.non_corrected_poses;
    field.after_poses = result.corrected_poses;
    field.corrected_kf_ids.reserve(field.after_poses.size());
    for(const auto& pose_pair : field.after_poses)
        field.corrected_kf_ids.push_back(pose_pair.first);
    field.corrected_mp_ids = result.corrected_mp_ids;
    field.fuse_pass1_replaces = result.fused_replacements_pass1;
    field.fuse_pass2_replaces = result.fused_replacements_pass2;
    field.fuse_pairs.reserve(result.fused_replacement_pairs_pass1.size() +
                             result.fused_replacement_pairs_pass2.size());
    field.fuse_pairs.insert(field.fuse_pairs.end(),
                            result.fused_replacement_pairs_pass1.begin(),
                            result.fused_replacement_pairs_pass1.end());
    field.fuse_pairs.insert(field.fuse_pairs.end(),
                            result.fused_replacement_pairs_pass2.begin(),
                            result.fused_replacement_pairs_pass2.end());
    field.loop_connection_kfs = result.loop_connection_kfs;
    field.loop_connection_edges = result.loop_connection_edges;
    field.essential_graph_optimized = result.essential_graph_optimized;
    field.essential_graph_status = result.essential_graph_status;
    result.correction_field = std::move(field);
}

double NormalizeAngleDeg(double angle_deg)
{
    while(angle_deg > 180.0)
        angle_deg -= 360.0;
    while(angle_deg < -180.0)
        angle_deg += 360.0;
    return angle_deg;
}

double PlanarHeadingDeg(const Eigen::Vector3f& delta)
{
    if(delta.head<2>().norm() <= 1e-6f)
        return 0.0;
    return std::atan2(static_cast<double>(delta.y()),
                      static_cast<double>(delta.x())) *
           180.0 / M_PI;
}

Sophus::SE3f PoseFromMapsOrCurrent(
    KeyFrame* pKF,
    const std::map<unsigned long, Sophus::SE3f>& preferred,
    const std::map<unsigned long, Sophus::SE3f>& fallback, const TagMapValues& access = {})
{
    if(!pKF)
        return Sophus::SE3f();
    auto preferred_it = preferred.find(pKF->mnId);
    if(preferred_it != preferred.end())
        return preferred_it->second;
    auto fallback_it = fallback.find(pKF->mnId);
    if(fallback_it != fallback.end())
        return fallback_it->second;
    return access.Pose(pKF);
}

// Measure changes in relative pose across accepted loop edges that intersect
// the corrected segment. Leave the graph connectivity unchanged.
void LogTagLoopOverlapEdgeAudit(const TagSegmentTransactionPlan& plan,
                                Map* pMap,
                                const TagSegmentOptimizer::Result& result, const TagMapValues& access = {})
{
    if(!pMap)
        return;

    std::unordered_set<unsigned long> window_ids(plan.window_kf_ids.begin(),
                                                 plan.window_kf_ids.end());
    std::unordered_set<unsigned long> corrected_ids;
    corrected_ids.reserve(result.correction_field.after_poses.size());
    for(const auto& pose_pair : result.correction_field.after_poses)
        corrected_ids.insert(pose_pair.first);

    std::unordered_set<unsigned long> emitted_edges;
    int loop_edges_total = 0;
    int overlapping_edges = 0;
    int crossing_corrected_edges = 0;
    int crossing_window_edges = 0;
    double max_translation_delta_m = 0.0;
    double max_edge_length_delta_m = 0.0;
    double max_rotation_delta_deg = 0.0;
    double max_heading_delta_deg = 0.0;
    unsigned long max_translation_edge_a = 0;
    unsigned long max_translation_edge_b = 0;
    unsigned long max_length_edge_a = 0;
    unsigned long max_length_edge_b = 0;
    unsigned long max_rotation_edge_a = 0;
    unsigned long max_rotation_edge_b = 0;
    unsigned long max_heading_edge_a = 0;
    unsigned long max_heading_edge_b = 0;

    const std::vector<KeyFrame*> keyframes = access.KeyFrames(pMap);
    for(KeyFrame* pA : keyframes)
    {
        if(!pA || access.Bad(pA) || access.Owner(pA) != pMap)
            continue;
        const std::set<KeyFrame*> loop_edges = access.LoopEdges(pA);
        for(KeyFrame* pB : loop_edges)
        {
            if(!pB || access.Bad(pB) || access.Owner(pB) != pMap)
                continue;

            const unsigned long a_id = pA->mnId;
            const unsigned long b_id = pB->mnId;
            const unsigned long lo = std::min(a_id, b_id);
            const unsigned long hi = std::max(a_id, b_id);
            const unsigned long edge_key = (lo << 32) ^ hi;
            if(!emitted_edges.insert(edge_key).second)
                continue;

            ++loop_edges_total;
            const bool a_in_window = window_ids.find(a_id) != window_ids.end();
            const bool b_in_window = window_ids.find(b_id) != window_ids.end();
            const bool a_corrected = corrected_ids.find(a_id) != corrected_ids.end();
            const bool b_corrected = corrected_ids.find(b_id) != corrected_ids.end();
            const bool overlaps_window = a_in_window || b_in_window;
            const bool overlaps_corrected = a_corrected || b_corrected;
            const bool crossing_window = a_in_window != b_in_window;
            const bool crossing_corrected = a_corrected != b_corrected;
            if(!overlaps_window && !overlaps_corrected)
                continue;

            ++overlapping_edges;
            if(crossing_corrected)
                ++crossing_corrected_edges;
            if(crossing_window)
                ++crossing_window_edges;

            const Sophus::SE3f before_a =
                PoseFromMapsOrCurrent(pA,
                                      result.correction_field.before_poses,
                                      result.correction_field.after_poses, access);
            const Sophus::SE3f before_b =
                PoseFromMapsOrCurrent(pB,
                                      result.correction_field.before_poses,
                                      result.correction_field.after_poses, access);
            const Sophus::SE3f after_a =
                PoseFromMapsOrCurrent(pA,
                                      result.correction_field.after_poses,
                                      result.correction_field.before_poses, access);
            const Sophus::SE3f after_b =
                PoseFromMapsOrCurrent(pB,
                                      result.correction_field.after_poses,
                                      result.correction_field.before_poses, access);

            const Eigen::Vector3f before_delta =
                CameraCenterFromTcw(before_b) - CameraCenterFromTcw(before_a);
            const Eigen::Vector3f after_delta =
                CameraCenterFromTcw(after_b) - CameraCenterFromTcw(after_a);
            const double before_length_m = before_delta.norm();
            const double after_length_m = after_delta.norm();
            const double translation_delta_m =
                (after_delta - before_delta).norm();
            const double edge_length_delta_m =
                after_length_m - before_length_m;

            const Sophus::SE3f relative_before =
                before_b * before_a.inverse();
            const Sophus::SE3f relative_after =
                after_b * after_a.inverse();
            const double rotation_delta_deg =
                RotationDeltaDeg(relative_before.so3().matrix().cast<double>(),
                                 relative_after.so3().matrix().cast<double>());
            const double heading_delta_deg = NormalizeAngleDeg(
                PlanarHeadingDeg(after_delta) -
                PlanarHeadingDeg(before_delta));

            if(translation_delta_m > max_translation_delta_m)
            {
                max_translation_delta_m = translation_delta_m;
                max_translation_edge_a = lo;
                max_translation_edge_b = hi;
            }
            if(std::abs(edge_length_delta_m) > std::abs(max_edge_length_delta_m))
            {
                max_edge_length_delta_m = edge_length_delta_m;
                max_length_edge_a = lo;
                max_length_edge_b = hi;
            }
            if(rotation_delta_deg > max_rotation_delta_deg)
            {
                max_rotation_delta_deg = rotation_delta_deg;
                max_rotation_edge_a = lo;
                max_rotation_edge_b = hi;
            }
            if(std::abs(heading_delta_deg) > std::abs(max_heading_delta_deg))
            {
                max_heading_delta_deg = heading_delta_deg;
                max_heading_edge_a = lo;
                max_heading_edge_b = hi;
            }

            std::cout << "[TagLoopOverlapEdgeAudit] execute=1"
                      << " plan_id=" << plan.plan_id
                      << " first_tag=" << plan.first_tag
                      << " current_tag=" << plan.current_tag
                      << " event=" << plan.event_policy
                      << " edge_a=" << lo
                      << " edge_b=" << hi
                      << " a_in_window=" << (a_in_window ? 1 : 0)
                      << " b_in_window=" << (b_in_window ? 1 : 0)
                      << " a_corrected=" << (a_corrected ? 1 : 0)
                      << " b_corrected=" << (b_corrected ? 1 : 0)
                      << " crossing_window=" << (crossing_window ? 1 : 0)
                      << " crossing_corrected=" << (crossing_corrected ? 1 : 0)
                      << " before_edge_length_m=" << before_length_m
                      << " after_edge_length_m=" << after_length_m
                      << " edge_length_delta_m=" << edge_length_delta_m
                      << " relative_translation_delta_m=" << translation_delta_m
                      << " relative_rotation_delta_deg=" << rotation_delta_deg
                      << " relative_heading_delta_deg=" << heading_delta_deg
                      << " reason=accepted_loop_edge_overlaps_tag_correction_field"
                      << std::endl;
        }
    }

    std::cout << "[TagLoopOverlapSummaryAudit] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " event=" << plan.event_policy
              << " loop_edges_total=" << loop_edges_total
              << " overlapping_edges=" << overlapping_edges
              << " crossing_corrected_edges=" << crossing_corrected_edges
              << " crossing_window_edges=" << crossing_window_edges
              << " corrected_kfs=" << result.correction_field.after_poses.size()
              << " window_kfs=" << plan.window_kf_ids.size()
              << " max_translation_delta_m=" << max_translation_delta_m
              << " max_translation_edge=" << max_translation_edge_a
              << "-" << max_translation_edge_b
              << " max_edge_length_delta_m=" << max_edge_length_delta_m
              << " max_length_edge=" << max_length_edge_a
              << "-" << max_length_edge_b
              << " max_rotation_delta_deg=" << max_rotation_delta_deg
              << " max_rotation_edge=" << max_rotation_edge_a
              << "-" << max_rotation_edge_b
              << " max_heading_delta_deg=" << max_heading_delta_deg
              << " max_heading_edge=" << max_heading_edge_a
              << "-" << max_heading_edge_b
              << " reason=tag_loop_overlap_audit_only_no_behavior_change"
              << std::endl;
}

// Constrain only the endpoints of each accepted loop edge in the local window.
std::vector<TagLocalWindowLoopEdgeConstraint>
BuildTagLoopEdgeRelativeConstraints(const TagSegmentOptimizer::Input& input,
                                    Map* pMap,
                                    const uint64_t plan_id)
{
    std::vector<TagLocalWindowLoopEdgeConstraint> constraints;
    if(!input.loop_edge_constraints_enabled)
    {
        std::cout << "[TagLoopEdgeConstraintBuild] execute=0"
                  << " plan_id=" << plan_id
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " reason=disabled_by_config"
                  << std::endl;
        return constraints;
    }
    if(!pMap || input.loop_edge_constraint_weight <= 0.0 ||
       !std::isfinite(input.loop_edge_constraint_weight))
    {
        std::cout << "[TagLoopEdgeConstraintBuild] execute=0"
                  << " plan_id=" << plan_id
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " weight=" << input.loop_edge_constraint_weight
                  << " reason=invalid_inputs"
                  << std::endl;
        return constraints;
    }

    std::unordered_set<unsigned long> window_ids;
    window_ids.reserve(input.window_kfs.size() * 2 + 1);
    for(KeyFrame* pKF : input.window_kfs)
    {
        if(pKF && !pKF->isBad() && pKF->GetMap() == pMap)
            window_ids.insert(pKF->mnId);
    }

    std::unordered_set<unsigned long> adjust_ids;
    adjust_ids.reserve(input.adjust_kfs.size() * 2 + 1);
    for(KeyFrame* pKF : input.adjust_kfs)
    {
        if(pKF && !pKF->isBad() && pKF->GetMap() == pMap)
            adjust_ids.insert(pKF->mnId);
    }

    std::set<std::pair<unsigned long, unsigned long>> seen_edges;
    int loop_edges_total = 0;
    int overlapping_window_edges = 0;
    int skipped_no_adjust_endpoint = 0;
    int crossing_window_edges = 0;
    int outside_endpoint_edges = 0;
    int both_adjust_edges = 0;

    const std::vector<KeyFrame*> keyframes = pMap->GetAllKeyFrames();
    for(KeyFrame* pA : keyframes)
    {
        if(!pA || pA->isBad() || pA->GetMap() != pMap)
            continue;
        const std::set<KeyFrame*> loop_edges = pA->GetLoopEdges();
        for(KeyFrame* pB : loop_edges)
        {
            if(!pB || pB->isBad() || pB->GetMap() != pMap)
                continue;
            const unsigned long lo = std::min(pA->mnId, pB->mnId);
            const unsigned long hi = std::max(pA->mnId, pB->mnId);
            if(!seen_edges.insert(std::make_pair(lo, hi)).second)
                continue;

            ++loop_edges_total;
            const bool a_in_window =
                window_ids.find(pA->mnId) != window_ids.end();
            const bool b_in_window =
                window_ids.find(pB->mnId) != window_ids.end();
            if(!a_in_window && !b_in_window)
                continue;
            ++overlapping_window_edges;

            const bool a_adjust =
                adjust_ids.find(pA->mnId) != adjust_ids.end();
            const bool b_adjust =
                adjust_ids.find(pB->mnId) != adjust_ids.end();
            if(!a_adjust && !b_adjust)
            {
                ++skipped_no_adjust_endpoint;
                continue;
            }

            if(a_in_window != b_in_window)
                ++crossing_window_edges;
            if(!a_in_window || !b_in_window)
                ++outside_endpoint_edges;
            if(a_adjust && b_adjust)
                ++both_adjust_edges;

            TagLocalWindowLoopEdgeConstraint constraint;
            constraint.from_kf = pA;
            constraint.to_kf = pB;
            constraint.weight = input.loop_edge_constraint_weight;
            constraints.push_back(constraint);

            std::cout << "[TagLoopEdgeConstraint] execute=1"
                      << " plan_id=" << plan_id
                      << " first_tag=" << input.first_tag
                      << " current_tag=" << input.current_tag
                      << " edge_a=" << lo
                      << " edge_b=" << hi
                      << " a_in_window=" << (a_in_window ? 1 : 0)
                      << " b_in_window=" << (b_in_window ? 1 : 0)
                      << " a_adjust=" << (a_adjust ? 1 : 0)
                      << " b_adjust=" << (b_adjust ? 1 : 0)
                      << " weight=" << input.loop_edge_constraint_weight
                      << " reason=accepted_loop_edge_relative_constraint"
                      << std::endl;
        }
    }

    std::cout << "[TagLoopEdgeConstraintBuild] execute=1"
              << " plan_id=" << plan_id
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " enabled=1"
              << " window_kfs=" << window_ids.size()
              << " adjust_kfs=" << adjust_ids.size()
              << " loop_edges_total=" << loop_edges_total
              << " overlapping_window_edges=" << overlapping_window_edges
              << " constraints=" << constraints.size()
              << " skipped_no_adjust_endpoint=" << skipped_no_adjust_endpoint
              << " crossing_window_edges=" << crossing_window_edges
              << " outside_endpoint_edges=" << outside_endpoint_edges
              << " both_adjust_edges=" << both_adjust_edges
              << " weight=" << input.loop_edge_constraint_weight
              << " reason=phase_f_loop_edge_interface_constraints_only"
              << std::endl;

    return constraints;
}

int CountLoopConnectionEdges(const std::map<KeyFrame*, std::set<KeyFrame*> >& connections)
{
    int edges = 0;
    for(const auto& kv : connections)
        edges += static_cast<int>(kv.second.size());
    return edges;
}

const char* FuseStatus(const std::vector<MapPoint*>& fuse_mps, const int replacements)
{
    if(fuse_mps.empty())
        return "no_fuse_candidates";
    if(replacements <= 0)
        return "no_replacements_found";
    return "replacements_found";
}

const char* TagObservationModelLabel(const TagSegmentOptimizer::Input& input)
{
    if(input.use_corner_observations_in_ba)
    {
        return input.use_tag_orientation_in_anchor ?
            "corner_se3" :
            "corner_reprojection_center_anchor";
    }
    return "center_only";
}

g2o::SE3Quat ConvertTcwSlamToTagWorldQuat(const Sophus::SE3f& Tcw_slam,
                                         const cv::Matx33d& R_tagworld_from_s,
                                         const cv::Vec3d& t_tagworld_from_s,
                                         double scale_tagworld_from_s)
{
    const Eigen::Matrix3d Rcw_slam = Tcw_slam.rotationMatrix().cast<double>();
    const Eigen::Vector3d C_slam = Tcw_slam.inverse().translation().cast<double>();

    Eigen::Matrix3d R_tagworld_from_s_e;
    R_tagworld_from_s_e <<
        R_tagworld_from_s(0,0), R_tagworld_from_s(0,1), R_tagworld_from_s(0,2),
        R_tagworld_from_s(1,0), R_tagworld_from_s(1,1), R_tagworld_from_s(1,2),
        R_tagworld_from_s(2,0), R_tagworld_from_s(2,1), R_tagworld_from_s(2,2);
    const Eigen::Vector3d t_tagworld_from_s_e(
        t_tagworld_from_s(0), t_tagworld_from_s(1), t_tagworld_from_s(2));

    const Eigen::Vector3d C_tagworld =
        scale_tagworld_from_s * (R_tagworld_from_s_e * C_slam) + t_tagworld_from_s_e;
    const Eigen::Matrix3d Rcw_tagworld = Rcw_slam * R_tagworld_from_s_e.transpose();
    const Eigen::Vector3d tcw_tagworld = -Rcw_tagworld * C_tagworld;

    return g2o::SE3Quat(Eigen::Quaterniond(Rcw_tagworld), tcw_tagworld);
}

g2o::SE3Quat ResolveTagWorldPose(KeyFrame* pKF,
                                 const TagKeyframePoseMap& pose_overrides_tagworld,
                                 const cv::Matx33d& R_tagworld_from_s,
                                 const cv::Vec3d& t_tagworld_from_s,
                                 const double scale_tagworld_from_s)
{
    if(pKF)
    {
        auto override_it = pose_overrides_tagworld.find(pKF->mnId);
        if(override_it != pose_overrides_tagworld.end())
            return override_it->second;
    }

    if(!pKF)
        return g2o::SE3Quat();

    return ConvertTcwSlamToTagWorldQuat(
        pKF->GetPose(),
        R_tagworld_from_s,
        t_tagworld_from_s,
        scale_tagworld_from_s);
}

Eigen::Matrix3d ToEigenMatrix(const cv::Matx33d& M)
{
    Eigen::Matrix3d result;
    result <<
        M(0,0), M(0,1), M(0,2),
        M(1,0), M(1,1), M(1,2),
        M(2,0), M(2,1), M(2,2);
    return result;
}

Eigen::Vector3d ToEigenVector(const cv::Vec3d& v)
{
    return Eigen::Vector3d(v(0), v(1), v(2));
}

Sophus::SE3f BuildSlamPoseFromTagWorldCamera(
    const Eigen::Matrix3d& Rcw_tagworld,
    const Eigen::Vector3d& C_tagworld,
    const Eigen::Matrix3d& R_tagworld_from_s,
    const Eigen::Vector3d& t_tagworld_from_s,
    const double scale_tagworld_from_s)
{
    const Eigen::Vector3d C_slam =
        R_tagworld_from_s.transpose() *
        ((C_tagworld - t_tagworld_from_s) / scale_tagworld_from_s);
    const Eigen::Matrix3d Rcw_slam = Rcw_tagworld * R_tagworld_from_s;
    const Eigen::Vector3d tcw_slam = -Rcw_slam * C_slam;
    return Sophus::SE3f(Rcw_slam.cast<float>(), tcw_slam.cast<float>());
}

g2o::SE3Quat BuildTagWorldPose(const Eigen::Matrix3d& Rcw_tagworld,
                               const Eigen::Vector3d& C_tagworld)
{
    return g2o::SE3Quat(Eigen::Quaterniond(Rcw_tagworld), -Rcw_tagworld * C_tagworld);
}

struct TagAnchorFrame
{
    Eigen::Matrix3d R_frame_from_tagworld = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_frame_from_tagworld = Eigen::Vector3d::Zero();
    Eigen::Vector3d center_tagworld = Eigen::Vector3d::Zero();
};

std::array<cv::Point3d, 4> ObservationCornersToCv(const TagLocalWindowObservation& observation)
{
    std::array<cv::Point3d, 4> corners{};
    for(int corner = 0; corner < 4; ++corner)
    {
        const Eigen::Vector3d& p = observation.points_tagworld[corner];
        corners[corner] = cv::Point3d(p.x(), p.y(), p.z());
    }
    return corners;
}

bool BuildTagFrameFromCornersLocal(const std::array<cv::Point3d, 4>& corners,
                                   Eigen::Vector3d& center,
                                   Eigen::Matrix3d& R_tagworld_from_tagframe)
{
    const Eigen::Vector3d p0(corners[0].x, corners[0].y, corners[0].z);
    const Eigen::Vector3d p1(corners[1].x, corners[1].y, corners[1].z);
    const Eigen::Vector3d p2(corners[2].x, corners[2].y, corners[2].z);
    const Eigen::Vector3d p3(corners[3].x, corners[3].y, corners[3].z);

    center = 0.25 * (p0 + p1 + p2 + p3);
    Eigen::Vector3d x_axis = 0.5 * ((p1 - p0) + (p2 - p3));
    Eigen::Vector3d y_axis = 0.5 * ((p3 - p0) + (p2 - p1));
    if(x_axis.norm() < 1e-9 || y_axis.norm() < 1e-9)
        return false;

    x_axis.normalize();
    y_axis = y_axis - x_axis * x_axis.dot(y_axis);
    if(y_axis.norm() < 1e-9)
        return false;
    y_axis.normalize();

    Eigen::Vector3d z_axis = x_axis.cross(y_axis);
    if(z_axis.norm() < 1e-9)
        return false;
    z_axis.normalize();

    R_tagworld_from_tagframe.col(0) = x_axis;
    R_tagworld_from_tagframe.col(1) = y_axis;
    R_tagworld_from_tagframe.col(2) = z_axis;
    return true;
}

bool BuildAnchorFrameFromObservations(
    const TagLocalWindowObservationVector& observations,
    const bool use_tag_orientation,
    TagAnchorFrame& anchor_frame)
{
    if(observations.empty())
        return false;

    const std::array<cv::Point3d, 4> corners =
        ObservationCornersToCv(observations.front());

    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_tagworld_from_tagframe = Eigen::Matrix3d::Identity();
    if(use_tag_orientation)
    {
        if(!BuildTagFrameFromCornersLocal(corners, center, R_tagworld_from_tagframe))
            return false;
    }
    else
    {
        for(const cv::Point3d& corner : corners)
            center += Eigen::Vector3d(corner.x, corner.y, corner.z);
        center *= 0.25;
        R_tagworld_from_tagframe = Eigen::Matrix3d::Identity();
    }

    anchor_frame.center_tagworld = center;
    anchor_frame.R_frame_from_tagworld = R_tagworld_from_tagframe.transpose();
    anchor_frame.t_frame_from_tagworld =
        -anchor_frame.R_frame_from_tagworld * center;
    return true;
}

g2o::SE3Quat ConvertTagWorldPoseToAnchorFrame(
    const g2o::SE3Quat& Tcw_tagworld,
    const TagAnchorFrame& anchor_frame)
{
    const g2o::SE3Quat Ttagframe_tagworld(
        Eigen::Quaterniond(anchor_frame.R_frame_from_tagworld),
        anchor_frame.t_frame_from_tagworld);
    return Tcw_tagworld * Ttagframe_tagworld.inverse();
}

g2o::SE3Quat ConvertAnchorFramePoseToTagWorld(
    const g2o::SE3Quat& Tcw_anchor_frame,
    const TagAnchorFrame& anchor_frame)
{
    const g2o::SE3Quat Ttagframe_tagworld(
        Eigen::Quaterniond(anchor_frame.R_frame_from_tagworld),
        anchor_frame.t_frame_from_tagworld);
    return Tcw_anchor_frame * Ttagframe_tagworld;
}

double ComputeObservationRmsePx(const g2o::SE3Quat& Tcw_tagworld,
                                GeometricCamera* pCamera,
                                const TagLocalWindowObservation& observation)
{
    if(!pCamera)
        return std::numeric_limits<double>::infinity();

    double sum_sq = 0.0;
    for(int corner = 0; corner < 4; ++corner)
    {
        const Eigen::Vector3d Pc = Tcw_tagworld.map(observation.points_tagworld[corner]);
        if(Pc.z() <= 0.0)
            return std::numeric_limits<double>::infinity();
        const Eigen::Vector2d proj = pCamera->project(Pc);
        const Eigen::Vector2d err = observation.observations_px[corner] - proj;
        sum_sq += err.squaredNorm();
    }

    return std::sqrt(sum_sq * 0.25);
}

double ComputeObservationMinDepthM(const g2o::SE3Quat& Tcw_tagworld,
                                   const TagLocalWindowObservation& observation)
{
    double min_depth_m = std::numeric_limits<double>::infinity();
    for(int corner = 0; corner < 4; ++corner)
    {
        const Eigen::Vector3d Pc =
            Tcw_tagworld.map(observation.points_tagworld[corner]);
        if(!std::isfinite(Pc.z()))
            return -std::numeric_limits<double>::infinity();
        min_depth_m = std::min(min_depth_m, Pc.z());
    }
    return min_depth_m;
}

void LogPoseMapObservationResiduals(
    const char* stage,
    const TagSegmentOptimizer::Input& input,
    const TagKeyframePoseMap& poses_tagworld)
{
    if(!stage)
        return;

    std::unordered_map<unsigned long, KeyFrame*> keyframes_by_id;
    auto add_keyframes = [&](const std::vector<KeyFrame*>& keyframes)
    {
        for(KeyFrame* pKF : keyframes)
        {
            if(!pKF || pKF->isBad())
                continue;
            keyframes_by_id[pKF->mnId] = pKF;
        }
    };
    add_keyframes(input.window_kfs);
    add_keyframes(input.fixed_kfs);
    add_keyframes(input.adjust_kfs);

    struct ResidualSummary
    {
        int observations = 0;
        int finite = 0;
        int missing_pose = 0;
        int missing_camera = 0;
        int nonpositive_depth = 0;
        double rmse_sum = 0.0;
        double max_rmse_px = 0.0;
        double min_depth_m = std::numeric_limits<double>::infinity();
        double max_depth_m = -std::numeric_limits<double>::infinity();
    };

    std::map<int, ResidualSummary> residuals_by_tag;
    for(const TagLocalWindowObservation& observation : input.observations)
    {
        ResidualSummary& summary = residuals_by_tag[observation.tag_id];
        ++summary.observations;

        auto pose_it = poses_tagworld.find(observation.keyframe_id);
        auto kf_it = keyframes_by_id.find(observation.keyframe_id);
        const bool pose_available = pose_it != poses_tagworld.end();
        const bool camera_available =
            kf_it != keyframes_by_id.end() && kf_it->second &&
            kf_it->second->mpCamera;

        double min_depth_m = std::numeric_limits<double>::infinity();
        double rmse_px = std::numeric_limits<double>::infinity();
        if(!pose_available)
        {
            ++summary.missing_pose;
        }
        else if(!camera_available)
        {
            ++summary.missing_camera;
        }
        else
        {
            min_depth_m =
                ComputeObservationMinDepthM(pose_it->second, observation);
            rmse_px = ComputeObservationRmsePx(
                pose_it->second, kf_it->second->mpCamera, observation);
            if(std::isfinite(min_depth_m))
            {
                summary.min_depth_m =
                    std::min(summary.min_depth_m, min_depth_m);
                summary.max_depth_m =
                    std::max(summary.max_depth_m, min_depth_m);
            }
            if(min_depth_m <= 0.0 || !std::isfinite(rmse_px))
            {
                ++summary.nonpositive_depth;
            }
            else
            {
                ++summary.finite;
                summary.rmse_sum += rmse_px;
                summary.max_rmse_px = std::max(summary.max_rmse_px, rmse_px);
            }
        }

        std::cout << "[TagPoseMapObservationResidual]"
                  << " stage=" << stage
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " kf=" << observation.keyframe_id
                  << " tag=" << observation.tag_id
                  << " pose_available=" << (pose_available ? 1 : 0)
                  << " camera_available=" << (camera_available ? 1 : 0)
                  << " min_depth_m=" << min_depth_m
                  << " image_rmse_px=" << rmse_px
                  << std::endl;
    }

    for(const auto& tag_pair : residuals_by_tag)
    {
        const ResidualSummary& summary = tag_pair.second;
        const double mean_rmse_px = summary.finite > 0 ?
            summary.rmse_sum / static_cast<double>(summary.finite) :
            std::numeric_limits<double>::infinity();

        std::cout << "[TagPoseMapResidualSummary]"
                  << " stage=" << stage
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " tag=" << tag_pair.first
                  << " observations=" << summary.observations
                  << " finite=" << summary.finite
                  << " missing_pose=" << summary.missing_pose
                  << " missing_camera=" << summary.missing_camera
                  << " nonpositive_depth=" << summary.nonpositive_depth
                  << " mean_image_rmse_px=" << mean_rmse_px
                  << " max_image_rmse_px=" << summary.max_rmse_px
                  << " min_depth_m=" << summary.min_depth_m
                  << " max_depth_m=" << summary.max_depth_m
                  << std::endl;
    }
}

void LogTagRelativeSideAudit(
    const char* stage,
    const TagSegmentOptimizer::Input& input,
    const TagKeyframePoseMap& poses_tagworld)
{
    if(!stage)
        return;

    std::unordered_map<unsigned long, KeyFrame*> keyframes_by_id;
    auto add_keyframes = [&](const std::vector<KeyFrame*>& keyframes)
    {
        for(KeyFrame* pKF : keyframes)
        {
            if(!pKF || pKF->isBad())
                continue;
            keyframes_by_id[pKF->mnId] = pKF;
        }
    };
    add_keyframes(input.window_kfs);
    add_keyframes(input.fixed_kfs);
    add_keyframes(input.adjust_kfs);

    int current_total = 0;
    int current_right = 0;
    int current_left = 0;
    double current_cam_x_sum = 0.0;
    double current_cam_z_min = std::numeric_limits<double>::infinity();

    for(const TagLocalWindowObservation& observation : input.observations)
    {
        if(observation.tag_id != input.first_tag &&
           observation.tag_id != input.current_tag)
        {
            continue;
        }

        auto pose_it = poses_tagworld.find(observation.keyframe_id);
        if(pose_it == poses_tagworld.end())
            continue;

        Eigen::Vector3d tag_center = Eigen::Vector3d::Zero();
        Eigen::Vector2d detected_center = Eigen::Vector2d::Zero();
        for(int corner = 0; corner < 4; ++corner)
        {
            tag_center += observation.points_tagworld[corner];
            detected_center += observation.observations_px[corner];
        }
        tag_center *= 0.25;
        detected_center *= 0.25;

        const Eigen::Vector3d center_cam = pose_it->second.map(tag_center);
        Eigen::Vector2d projected_center(
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity());
        auto kf_it = keyframes_by_id.find(observation.keyframe_id);
        if(kf_it != keyframes_by_id.end() &&
           kf_it->second &&
           kf_it->second->mpCamera &&
           center_cam.z() > 0.0)
        {
            projected_center = kf_it->second->mpCamera->project(center_cam);
        }

        if(observation.tag_id == input.current_tag)
        {
            ++current_total;
            current_cam_x_sum += center_cam.x();
            current_cam_z_min = std::min(current_cam_z_min, center_cam.z());
            if(center_cam.x() >= 0.0)
                ++current_right;
            else
                ++current_left;
        }

        std::cout << "[TagRelativeSideAudit]"
                  << " stage=" << stage
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " tag=" << observation.tag_id
                  << " kf=" << observation.keyframe_id
                  << " frame="
                  << (kf_it != keyframes_by_id.end() && kf_it->second ?
                          static_cast<long>(kf_it->second->mnFrameId) :
                          -1L)
                  << " cam_x_m=" << center_cam.x()
                  << " cam_y_m=" << center_cam.y()
                  << " cam_z_m=" << center_cam.z()
                  << " side="
                  << (center_cam.x() >= 0.0 ? "right" : "left")
                  << " detected_center_px=("
                  << detected_center.x() << "," << detected_center.y() << ")"
                  << " projected_center_px=("
                  << projected_center.x() << "," << projected_center.y() << ")"
                  << " convention=positive_cam_x_is_image_right"
                  << std::endl;
    }

    if(current_total > 0)
    {
        std::cout << "[TagRelativeSideSummary]"
                  << " stage=" << stage
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " observations=" << current_total
                  << " right=" << current_right
                  << " left=" << current_left
                  << " mean_cam_x_m="
                  << current_cam_x_sum / static_cast<double>(current_total)
                  << " min_cam_z_m=" << current_cam_z_min
                  << " convention=positive_cam_x_is_image_right"
                  << std::endl;
    }
}

void LogPostApplyObservationPoseResiduals(
    const char* stage,
    const TagSegmentTransactionPlan& plan,
    const std::unordered_map<unsigned long, KeyFrame*>& keyframes_by_id, const TagMapValues& access = {})
{
    if(!stage)
        return;

    struct ResidualSummary
    {
        int observations = 0;
        int finite = 0;
        int nonpositive_depth = 0;
        double image_rmse_sum = 0.0;
        double max_image_rmse = 0.0;
        double min_depth_m = std::numeric_limits<double>::infinity();
    };

    std::map<int, ResidualSummary> residuals_by_tag;
    for(const TagLocalWindowObservation& observation : plan.observations)
    {
        auto kf_it = keyframes_by_id.find(observation.keyframe_id);
        if(kf_it == keyframes_by_id.end() || !kf_it->second || access.Bad(kf_it->second))
            continue;

        KeyFrame* pKF = kf_it->second;
        const g2o::SE3Quat current_pose_tagworld =
            ConvertTcwSlamToTagWorldQuat(access.Pose(pKF),
                                         plan.R_tagworld_from_s,
                                         plan.t_tagworld_from_s,
                                         plan.scale_tagworld_from_s);
        const double current_rmse_px =
            ComputeObservationRmsePx(current_pose_tagworld, pKF->mpCamera, observation);
        const double min_depth_m =
            ComputeObservationMinDepthM(current_pose_tagworld, observation);

        ResidualSummary& summary = residuals_by_tag[observation.tag_id];
        ++summary.observations;
        if(std::isfinite(min_depth_m))
            summary.min_depth_m = std::min(summary.min_depth_m, min_depth_m);
        if(min_depth_m <= 0.0 || !std::isfinite(current_rmse_px))
            ++summary.nonpositive_depth;
        if(std::isfinite(current_rmse_px))
        {
            ++summary.finite;
            summary.image_rmse_sum += current_rmse_px;
            summary.max_image_rmse =
                std::max(summary.max_image_rmse, current_rmse_px);
        }

        std::cout << "[TagSegmentPostApplyObservation]"
                  << " stage=" << stage
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " kf=" << observation.keyframe_id
                  << " tag=" << observation.tag_id
                  << " mean_edge_px=" << observation.mean_edge_px
                  << " min_depth_m=" << min_depth_m
                  << " image_rmse_px=" << current_rmse_px
                  << std::endl;
    }

    for(const auto& tag_pair : residuals_by_tag)
    {
        const ResidualSummary& summary = tag_pair.second;
        const double mean_image_rmse =
            summary.finite > 0 ?
                summary.image_rmse_sum / static_cast<double>(summary.finite) :
                std::numeric_limits<double>::infinity();

        std::cout << "[TagSegmentPostApplyResidualSummary]"
                  << " stage=" << stage
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " tag=" << tag_pair.first
                  << " observations=" << summary.observations
                  << " finite=" << summary.finite
                  << " nonpositive_depth=" << summary.nonpositive_depth
                  << " mean_image_rmse_px=" << mean_image_rmse
                  << " max_image_rmse_px=" << summary.max_image_rmse
                  << " min_depth_m=" << summary.min_depth_m;
        std::cout << std::endl;
    }
}

Sophus::Sim3f ToUnitSim3(const Sophus::SE3f& Tcw)
{
    Sophus::Sim3f Scw(Tcw.unit_quaternion(), Tcw.translation());
    Scw.setScale(1.0f);
    return Scw;
}

int SearchAndFuseCurrentPoses(const std::vector<KeyFrame*>& keyframes,
                              const std::vector<MapPoint*>& map_points,
                              std::vector<std::pair<unsigned long, unsigned long> >* replacement_pairs = nullptr,
                              const TagMapPreparation* prepared = nullptr, const TagMapValues& access = {})
{
    const auto started = std::chrono::steady_clock::now();
    ORBmatcher matcher(0.8f);
    int total_replaces = 0;
    std::unique_ptr<TagFusionInputs> inputs;
    if (prepared) inputs.reset(new TagFusionInputs(*prepared, map_points, access));
    size_t considered = 0, retained = 0;

    for(KeyFrame* pKF : keyframes)
    {
        if(!pKF || access.Bad(pKF))
            continue;

        Sophus::Sim3f Scw = ToUnitSim3(access.Pose(pKF));
        std::vector<MapPoint*> selected;
        if (inputs) inputs->Select(pKF, Scw, map_points, selected);
        const auto& candidates = inputs ? selected : map_points;
        considered += map_points.size();
        retained += candidates.size();
        if (candidates.empty()) continue;
        std::vector<MapPoint*> replace_points(candidates.size(), nullptr);
        matcher.Fuse(pKF, Scw, candidates, 4.0f, replace_points, access);

        Map* pMap = access.Owner(pKF);
        if(!pMap)
            continue;

        auto lock=access.WriteLock(pMap);
        for(size_t i = 0; i < candidates.size(); ++i)
        {
            MapPoint* pRep = replace_points[i];
            MapPoint* pCandidate = candidates[i];
            if(!pRep || !pCandidate || pRep == pCandidate ||
               access.Bad(pRep) || access.Bad(pCandidate))
                continue;

            if(replacement_pairs)
                replacement_pairs->push_back(std::make_pair(pRep->mnId, pCandidate->mnId));
            pRep->Replace(pCandidate,access);
            ++total_replaces;
        }
    }

    if (inputs)
        std::cout << "[TagFusionPublication] candidates=" << considered
                  << " retained=" << retained << " replacements=" << total_replaces
                  << " ms=" << 1000.0 * SecondsSince(started) << std::endl;
    return total_replaces;
}

void LogMapPointAnchorSummary(const char* label,
                              const std::vector<MapPoint*>& map_points,
                              const unsigned long split_kf_id, const TagMapValues& access = {})
{
    if(!label)
        return;

    size_t total = 0;
    size_t with_ref = 0;
    size_t refs_before_or_equal_split = 0;
    size_t refs_after_split = 0;
    std::set<unsigned long> sample_ref_ids;

    for(MapPoint* pMP : map_points)
    {
        if(!pMP || access.Bad(pMP))
            continue;
        ++total;

        KeyFrame* pRefKF = access.Reference(pMP);
        if(!pRefKF || access.Bad(pRefKF))
            continue;

        ++with_ref;
        sample_ref_ids.insert(pRefKF->mnId);
        if(split_kf_id > 0 && pRefKF->mnId <= split_kf_id)
            ++refs_before_or_equal_split;
        else if(split_kf_id > 0)
            ++refs_after_split;
    }

    std::ostringstream oss;
    size_t count = 0;
    for(unsigned long id : sample_ref_ids)
    {
        if(count > 0)
            oss << ",";
        oss << id;
        ++count;
        if(count >= 12)
        {
            if(sample_ref_ids.size() > count)
                oss << ",...";
            break;
        }
    }

    std::cout << "[TagSegmentMPRefSummary]"
              << " stage=" << label
              << " total=" << total
              << " with_ref=" << with_ref
              << " split_kf=" << split_kf_id
              << " refs_before_or_equal_split=" << refs_before_or_equal_split
              << " refs_after_split=" << refs_after_split
              << " sample_ref_ids=[" << oss.str() << "]"
              << std::endl;
}

size_t LogCrossSideObservationSummary(const char* label,
                                      const std::vector<KeyFrame*>& current_kfs,
                                      const unsigned long split_kf_id, const TagMapValues& access = {})
{
    if(!label)
        return 0;

    const auto started = std::chrono::steady_clock::now();
    size_t total_obs = 0;
    size_t cross_side_obs = 0;
    std::set<unsigned long> sample_mp_ids;
    std::set<unsigned long> sample_ref_ids;

    for(KeyFrame* pKF : current_kfs)
    {
        if(!pKF || access.Bad(pKF))
            continue;

        const std::vector<MapPoint*> matches = access.Slots(pKF);
        for(MapPoint* pMP : matches)
        {
            if(!pMP || access.Bad(pMP))
                continue;
            ++total_obs;

            KeyFrame* pRefKF = access.Reference(pMP);
            if(!pRefKF || access.Bad(pRefKF))
                continue;
            if(pRefKF->mnId > split_kf_id)
                continue;

            ++cross_side_obs;
            sample_mp_ids.insert(pMP->mnId);
            sample_ref_ids.insert(pRefKF->mnId);
        }
    }

    std::ostringstream mp_oss;
    size_t count = 0;
    for(unsigned long id : sample_mp_ids)
    {
        if(count > 0)
            mp_oss << ",";
        mp_oss << id;
        ++count;
        if(count >= 8)
        {
            if(sample_mp_ids.size() > count)
                mp_oss << ",...";
            break;
        }
    }

    std::ostringstream ref_oss;
    count = 0;
    for(unsigned long id : sample_ref_ids)
    {
        if(count > 0)
            ref_oss << ",";
        ref_oss << id;
        ++count;
        if(count >= 8)
        {
            if(sample_ref_ids.size() > count)
                ref_oss << ",...";
            break;
        }
    }

    std::cout << "[TagSegmentCrossSideObs]"
              << " stage=" << label
              << " split_kf=" << split_kf_id
              << " current_kfs=" << current_kfs.size()
              << " total_obs=" << total_obs
              << " cross_side_obs=" << cross_side_obs
              << " sample_mp_ids=[" << mp_oss.str() << "]"
              << " sample_ref_ids=[" << ref_oss.str() << "]"
              << " ms=" << 1000.0 * SecondsSince(started)
              << std::endl;

    return cross_side_obs;
}

int NormalizeMapPointReferencesForMap(Map* pMap,
                                      const std::vector<MapPoint*>& map_points, const TagMapValues& access = {})
{
    if(!pMap)
        return 0;

    int normalized = 0;
    for(MapPoint* pMP : map_points)
    {
        if(!pMP || access.Bad(pMP) || access.Owner(pMP) != pMap)
            continue;

        KeyFrame* pRefKF = access.Reference(pMP);
        if(pRefKF && !access.Bad(pRefKF) && access.Owner(pRefKF) == pMap)
            continue;

        KeyFrame* pReplacementRef = nullptr;
        const std::map<KeyFrame*, std::tuple<int,int>> observations = access.PointObservations(pMP);
        for(const auto& obs_pair : observations)
        {
            KeyFrame* pObsKF = obs_pair.first;
            if(!pObsKF || access.Bad(pObsKF) || access.Owner(pObsKF) != pMap)
                continue;
            pReplacementRef = pObsKF;
            break;
        }

        if(!pReplacementRef)
            continue;

        access.SetReference(pMP, pReplacementRef);
        ++normalized;
    }

    return normalized;
}

int UpdateConnectionsForKeyFrames(const std::vector<KeyFrame*>& keyframes, TagConnectionUpdate* prepared = nullptr, const TagMapValues& access = {})
{
    const auto started = std::chrono::steady_clock::now();
    if (prepared) prepared->BeginPass();
    TagConnectionBatch batch(access);
    int updated = 0;
    for(KeyFrame* pKF : keyframes)
    {
        if(!pKF || access.Bad(pKF))
            continue;
        if (prepared) prepared->Update(pKF, &batch);
        else pKF->UpdateConnections();
        ++updated;
    }
    if (prepared) {
        const auto publish_started = std::chrono::steady_clock::now();
        const auto written = batch.Publish();
        const double publish_ms = 1000.0 * SecondsSince(publish_started);
        const auto& t = prepared->timing;
        std::cout << "[TagConnectionPassTiming] rows=" << updated << " total_ms=" << 1000.0 * SecondsSince(started)
                  << " delta_ms=" << t.delta_ms << " resolve_ms=" << t.resolve_ms
                  << " connections_ms=" << (t.connections_ms + publish_ms) << " batch_publish_ms=" << publish_ms
                  << " written_rows=" << written << " missing_ids=" << t.missing_ids
                  << " resolver_slots=" << t.resolver_slots << std::endl;
    }
    return updated;
}

std::map<KeyFrame*, std::set<KeyFrame*> > BuildLoopStyleConnections(
    const std::vector<KeyFrame*>& connected_kfs)
{
    std::map<KeyFrame*, std::set<KeyFrame*> > loop_connections;
    std::set<KeyFrame*> connected_set;

    for(KeyFrame* pKF : connected_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;
        connected_set.insert(pKF);
    }

    for(KeyFrame* pKF : connected_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        const std::vector<KeyFrame*> previous_neighbors = pKF->GetVectorCovisibleKeyFrames();
        pKF->UpdateConnections();

        std::set<KeyFrame*> new_connections = pKF->GetConnectedKeyFrames();
        for(KeyFrame* pPrev : previous_neighbors)
            new_connections.erase(pPrev);
        for(KeyFrame* pConnected : connected_set)
            new_connections.erase(pConnected);

        if(!new_connections.empty())
            loop_connections[pKF] = std::move(new_connections);
    }

    return loop_connections;
}

void LogLoopConnectionSummary(const char* label,
                              const std::map<KeyFrame*, std::set<KeyFrame*> >& loop_connections,
                              const unsigned long split_kf_id)
{
    if(!label)
        return;

    size_t total_sources = loop_connections.size();
    size_t total_edges = 0;
    size_t cross_side_edges = 0;
    size_t same_side_edges = 0;

    for(const auto& kv : loop_connections)
    {
        KeyFrame* pSrc = kv.first;
        if(!pSrc || pSrc->isBad())
            continue;

        for(KeyFrame* pDst : kv.second)
        {
            if(!pDst || pDst->isBad())
                continue;
            ++total_edges;
            const bool src_is_current = pSrc->mnId > split_kf_id;
            const bool dst_is_current = pDst->mnId > split_kf_id;
            if(src_is_current != dst_is_current)
                ++cross_side_edges;
            else
                ++same_side_edges;
        }
    }

    std::cout << "[TagSegmentLoopConnections]"
              << " stage=" << label
              << " split_kf=" << split_kf_id
              << " sources=" << total_sources
              << " edges=" << total_edges
              << " cross_side_edges=" << cross_side_edges
              << " same_side_edges=" << same_side_edges
              << std::endl;
}

void InjectCorridorNativeBridgeConnections(
    const std::vector<KeyFrame*>& matched_side_kfs,
    const std::vector<KeyFrame*>& current_side_kfs,
    const unsigned long split_kf_id,
    std::map<KeyFrame*, std::set<KeyFrame*> >& loop_connections)
{
    std::vector<KeyFrame*> old_side;
    std::vector<KeyFrame*> current_side;
    std::unordered_set<unsigned long> seen_old;
    std::unordered_set<unsigned long> seen_current;

    auto add_old = [&](KeyFrame* pKF)
    {
        if(!pKF || pKF->isBad() || pKF->mnId > split_kf_id)
            return;
        if(!seen_old.insert(pKF->mnId).second)
            return;
        old_side.push_back(pKF);
    };
    auto add_current = [&](KeyFrame* pKF)
    {
        if(!pKF || pKF->isBad() || pKF->mnId <= split_kf_id)
            return;
        if(!seen_current.insert(pKF->mnId).second)
            return;
        current_side.push_back(pKF);
    };

    for(KeyFrame* pKF : matched_side_kfs)
        add_old(pKF);
    for(KeyFrame* pKF : current_side_kfs)
        add_current(pKF);

    std::sort(old_side.begin(), old_side.end(),
              [](KeyFrame* a, KeyFrame* b){ return a->mnId < b->mnId; });
    std::sort(current_side.begin(), current_side.end(),
              [](KeyFrame* a, KeyFrame* b){ return a->mnId < b->mnId; });

    if(old_side.empty() || current_side.empty())
    {
        std::cout << "[TagSegmentCorridorNativeBridge] execute=0"
                  << " reason=missing_side"
                  << " old_side_kfs=" << old_side.size()
                  << " current_side_kfs=" << current_side.size()
                  << " split_kf=" << split_kf_id
                  << std::endl;
        return;
    }

    constexpr size_t kMaxBridgePairs = 12;
    const size_t bridge_pairs =
        std::min(kMaxBridgePairs,
                 std::max(old_side.size(), current_side.size()));
    size_t inserted_edges = 0;
    for(size_t i = 0; i < bridge_pairs; ++i)
    {
        const size_t old_index =
            bridge_pairs <= 1 ? old_side.size() - 1 :
                std::min(old_side.size() - 1,
                         (i * (old_side.size() - 1)) / (bridge_pairs - 1));
        const size_t current_index =
            bridge_pairs <= 1 ? 0 :
                std::min(current_side.size() - 1,
                         (i * (current_side.size() - 1)) / (bridge_pairs - 1));
        KeyFrame* pOldKF = old_side[old_index];
        KeyFrame* pCurrentKF = current_side[current_index];
        if(!pOldKF || !pCurrentKF || pOldKF == pCurrentKF)
            continue;
        const size_t before = loop_connections[pCurrentKF].size();
        loop_connections[pCurrentKF].insert(pOldKF);
        if(loop_connections[pCurrentKF].size() != before)
            ++inserted_edges;
    }

    std::cout << "[TagSegmentCorridorNativeBridge] execute=1"
              << " split_kf=" << split_kf_id
              << " old_side_kfs=" << old_side.size()
              << " current_side_kfs=" << current_side.size()
              << " requested_pairs=" << bridge_pairs
              << " inserted_edges=" << inserted_edges
              << " old_sample_ids=[" << SummarizeKeyFrameIds(old_side) << "]"
              << " current_sample_ids=[" << SummarizeKeyFrameIds(current_side) << "]"
              << " source_policy=transaction_connections_bridge"
              << std::endl;
}

void InjectExplicitTagBridgeLoopConnection(KeyFrame* pMatchedKF,
                                           KeyFrame* pMainKF,
                                           std::map<KeyFrame*, std::set<KeyFrame*> >& loop_connections)
{
    if(!pMatchedKF || !pMainKF || pMatchedKF == pMainKF)
        return;
    if(pMatchedKF->isBad() || pMainKF->isBad())
        return;

    loop_connections[pMainKF].insert(pMatchedKF);

    std::cout << "[TagSegmentExplicitBridge]"
              << " execute=1"
              << " matched_kf=" << pMatchedKF->mnId
              << " current_kf=" << pMainKF->mnId
              << std::endl;
}

std::vector<KeyFrame*> CollectTagObservationKeyFrames(const TagSegmentTransactionPlan& plan,
                                                      const std::unordered_map<unsigned long, KeyFrame*>& keyframes_by_id,
                                                      const int tag_id,
                                                      const bool current_side, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> result;
    std::unordered_set<unsigned long> seen_ids;
    seen_ids.reserve(16);

    for(const TagLocalWindowObservation& observation : plan.observations)
    {
        if(observation.tag_id != tag_id)
            continue;

        const bool is_current = observation.keyframe_id > plan.first_anchor_last_kf;
        if(is_current != current_side)
            continue;

        if(!seen_ids.insert(observation.keyframe_id).second)
            continue;

        auto it = keyframes_by_id.find(observation.keyframe_id);
        if(it == keyframes_by_id.end())
            continue;
        KeyFrame* pKF = it->second;
        if(!pKF || access.Bad(pKF))
            continue;
        result.push_back(pKF);
    }

    std::sort(result.begin(), result.end(),
              [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });
    return result;
}

bool IsWithinObservationSpan(const unsigned long kf_id,
                             const TagObservationKfSpan& span)
{
    return span.IsValid() && kf_id >= span.start_kf_id && kf_id <= span.end_kf_id;
}

bool IsProtectedObservationKeyFrame(const unsigned long kf_id,
                                    const TagSegmentTransactionPlan& plan)
{
    // Keep observation spans out of the broad corridor warp. The current-tag
    // span must preserve its visual BA pose for handoff; the relation seed is
    // applied before BA so tag observations cannot start from an unrelated
    // PnP-like solution.
    return IsWithinObservationSpan(kf_id, plan.first_observation_span) ||
           IsWithinObservationSpan(kf_id, plan.current_observation_span);
}

double RotationDeltaDeg(const Eigen::Matrix3d& R_a,
                        const Eigen::Matrix3d& R_b)
{
    const double cos_theta = std::max(
        -1.0,
        std::min(1.0, 0.5 * ((R_a * R_b.transpose()).trace() - 1.0)));
    return std::acos(cos_theta) * 180.0 / M_PI;
}

double RotationMagnitudeDeg(const Eigen::Matrix3d& R)
{
    return RotationDeltaDeg(R, Eigen::Matrix3d::Identity());
}

std::vector<KeyFrame*> CollectCurrentObservationSpanAdjustKFs(
    const TagSegmentOptimizer::Input& input)
{
    std::vector<KeyFrame*> span_kfs;
    span_kfs.reserve(input.adjust_kfs.size());
    for(KeyFrame* pKF : input.adjust_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;
        if(!IsWithinObservationSpan(pKF->mnId, input.current_observation_span))
            continue;
        span_kfs.push_back(pKF);
    }

    std::sort(span_kfs.begin(), span_kfs.end(),
              [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });
    return span_kfs;
}

std::vector<KeyFrame*> CollectObservationSpanWindowKFs(
    const TagSegmentOptimizer::Input& input,
    const TagObservationKfSpan& span)
{
    std::vector<KeyFrame*> span_kfs;
    span_kfs.reserve(input.window_kfs.size());
    for(KeyFrame* pKF : input.window_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;
        if(!IsWithinObservationSpan(pKF->mnId, span))
            continue;
        span_kfs.push_back(pKF);
    }

    std::sort(span_kfs.begin(), span_kfs.end(),
              [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });
    return span_kfs;
}

TagLocalWindowObservationVector CollectCurrentObservationSpanObservations(
    const TagSegmentOptimizer::Input& input)
{
    TagLocalWindowObservationVector observations;
    observations.reserve(input.observations.size());
    for(const TagLocalWindowObservation& observation : input.observations)
    {
        if(observation.tag_id != input.current_tag)
            continue;
        if(!IsWithinObservationSpan(observation.keyframe_id,
                                    input.current_observation_span))
        {
            continue;
        }
        observations.push_back(observation);
    }
    return observations;
}

TagLocalWindowObservationVector CollectObservationSpanObservations(
    const TagSegmentOptimizer::Input& input,
    const int tag_id,
    const TagObservationKfSpan& span)
{
    TagLocalWindowObservationVector observations;
    observations.reserve(input.observations.size());
    for(const TagLocalWindowObservation& observation : input.observations)
    {
        if(observation.tag_id != tag_id)
            continue;
        if(!IsWithinObservationSpan(observation.keyframe_id, span))
            continue;
        observations.push_back(observation);
    }

    std::sort(observations.begin(), observations.end(),
              [](const TagLocalWindowObservation& a,
                 const TagLocalWindowObservation& b)
              {
                  return a.keyframe_id < b.keyframe_id;
              });
    return observations;
}

bool EstimateAverageRigidWorldDelta(
    const std::vector<KeyFrame*>& span_kfs,
    const TagKeyframePoseMap& initial_poses,
    const TagKeyframePoseMap& optimized_poses,
    Eigen::Matrix3d& R_world_delta,
    Eigen::Vector3d& t_world_delta,
    double& mean_center_fit_error_m,
    double& max_rotation_fit_error_deg)
{
    std::vector<Eigen::Quaterniond> world_delta_quats;
    world_delta_quats.reserve(span_kfs.size());

    for(KeyFrame* pKF : span_kfs)
    {
        if(!pKF)
            continue;

        auto initial_it = initial_poses.find(pKF->mnId);
        auto optimized_it = optimized_poses.find(pKF->mnId);
        if(initial_it == initial_poses.end() || optimized_it == optimized_poses.end())
            continue;

        const Eigen::Matrix3d Rcw_before =
            initial_it->second.rotation().toRotationMatrix();
        const Eigen::Matrix3d Rcw_after =
            optimized_it->second.rotation().toRotationMatrix();
        world_delta_quats.emplace_back(Rcw_after.transpose() * Rcw_before);
    }

    if(world_delta_quats.empty())
        return false;

    Eigen::Vector4d quat_sum = Eigen::Vector4d::Zero();
    bool have_seed = false;
    for(Eigen::Quaterniond q : world_delta_quats)
    {
        q.normalize();
        Eigen::Vector4d coeffs = q.coeffs();
        if(have_seed && quat_sum.dot(coeffs) < 0.0)
            coeffs = -coeffs;
        quat_sum += coeffs;
        have_seed = true;
    }

    if(quat_sum.norm() <= 1e-12)
        return false;

    Eigen::Quaterniond q_world_delta(quat_sum(3), quat_sum(0), quat_sum(1), quat_sum(2));
    q_world_delta.normalize();
    R_world_delta = q_world_delta.toRotationMatrix();

    Eigen::Vector3d t_sum = Eigen::Vector3d::Zero();
    size_t translation_count = 0;
    for(KeyFrame* pKF : span_kfs)
    {
        if(!pKF)
            continue;

        auto initial_it = initial_poses.find(pKF->mnId);
        auto optimized_it = optimized_poses.find(pKF->mnId);
        if(initial_it == initial_poses.end() || optimized_it == optimized_poses.end())
            continue;

        const Eigen::Vector3d C_before = initial_it->second.inverse().translation();
        const Eigen::Vector3d C_after = optimized_it->second.inverse().translation();
        t_sum += C_after - R_world_delta * C_before;
        ++translation_count;
    }

    if(translation_count == 0)
        return false;

    t_world_delta = t_sum / static_cast<double>(translation_count);

    mean_center_fit_error_m = 0.0;
    max_rotation_fit_error_deg = 0.0;
    size_t fit_count = 0;
    for(KeyFrame* pKF : span_kfs)
    {
        if(!pKF)
            continue;

        auto initial_it = initial_poses.find(pKF->mnId);
        auto optimized_it = optimized_poses.find(pKF->mnId);
        if(initial_it == initial_poses.end() || optimized_it == optimized_poses.end())
            continue;

        const Eigen::Vector3d C_before = initial_it->second.inverse().translation();
        const Eigen::Vector3d C_after = optimized_it->second.inverse().translation();
        mean_center_fit_error_m +=
            (R_world_delta * C_before + t_world_delta - C_after).norm();

        const Eigen::Matrix3d Rcw_before =
            initial_it->second.rotation().toRotationMatrix();
        const Eigen::Matrix3d Rcw_after =
            optimized_it->second.rotation().toRotationMatrix();
        const Eigen::Matrix3d Rcw_pred = Rcw_before * R_world_delta.transpose();
        max_rotation_fit_error_deg = std::max(
            max_rotation_fit_error_deg,
            RotationDeltaDeg(Rcw_pred, Rcw_after));
        ++fit_count;
    }

    if(fit_count == 0)
        return false;

    mean_center_fit_error_m /= static_cast<double>(fit_count);
    return true;
}

bool BuildCurrentSpanCenterOnlyTranslationTargets(
    const TagSegmentOptimizer::Input& input,
    const std::vector<KeyFrame*>& span_kfs,
    const TagLocalWindowObservationVector& span_observations,
    const TagKeyframePoseMap& span_initial_poses,
    TagKeyframePoseMap& span_target_poses,
    Optimizer::TagLocalWindowOptimizationResult& result)
{
    result = Optimizer::TagLocalWindowOptimizationResult();
    result.optimized_kfs = static_cast<int>(span_kfs.size());
    result.observations = static_cast<int>(span_observations.size());
    span_target_poses.clear();

    std::unordered_map<unsigned long, KeyFrame*> kfs_by_id;
    kfs_by_id.reserve(span_kfs.size());
    for(KeyFrame* pKF : span_kfs)
    {
        if(pKF && !pKF->isBad())
            kfs_by_id[pKF->mnId] = pKF;
    }

    Eigen::Matrix3d normal_matrix = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    int constraints = 0;
    int depth_positive_observations = 0;
    double initial_sum_sq = 0.0;

    for(const TagLocalWindowObservation& observation : span_observations)
    {
        auto kf_it = kfs_by_id.find(observation.keyframe_id);
        auto pose_it = span_initial_poses.find(observation.keyframe_id);
        if(kf_it == kfs_by_id.end() || pose_it == span_initial_poses.end())
            continue;
        KeyFrame* pKF = kf_it->second;
        if(!pKF || !pKF->mpCamera)
            continue;

        Eigen::Vector3d tag_center = Eigen::Vector3d::Zero();
        Eigen::Vector2d center_px = Eigen::Vector2d::Zero();
        for(int corner = 0; corner < 4; ++corner)
        {
            tag_center += observation.points_tagworld[corner];
            center_px += observation.observations_px[corner];
        }
        tag_center *= 0.25;
        center_px *= 0.25;

        const g2o::SE3Quat& Tcw = pose_it->second;
        const Eigen::Matrix3d Rcw = Tcw.rotation().toRotationMatrix();
        const Eigen::Vector3d C = Tcw.inverse().translation();
        const Eigen::Vector3d pc_initial = Rcw * (tag_center - C);
        if(pc_initial.z() > 0.0)
        {
            const Eigen::Vector2d proj = pKF->mpCamera->project(pc_initial);
            initial_sum_sq += (center_px - proj).squaredNorm();
            ++depth_positive_observations;
        }

        const cv::Point2f center_cv(static_cast<float>(center_px.x()),
                                    static_cast<float>(center_px.y()));
        Eigen::Vector3d ray =
            pKF->mpCamera->unprojectEig(center_cv).cast<double>();
        if(ray.norm() <= 1e-9)
            continue;
        ray.normalize();

        const Eigen::Matrix3d P =
            Eigen::Matrix3d::Identity() - ray * ray.transpose();
        const Eigen::Matrix3d A = P * Rcw;
        const Eigen::Vector3d b = P * pc_initial;
        normal_matrix += A.transpose() * A;
        rhs += A.transpose() * b;
        ++constraints;
    }

    result.edges = constraints;
    result.acceptance_observations = constraints;
    result.acceptance_edges = constraints;
    result.tag_center_only_edges = constraints;
    if(constraints < 2)
    {
        std::cout << "[TagCurrentSpanCenterOnlyBootstrap] execute=0"
                  << " reason=insufficient_center_constraints"
                  << " current_tag=" << input.current_tag
                  << " constraints=" << constraints
                  << " span_kfs=" << span_kfs.size()
                  << " span_observations=" << span_observations.size()
                  << std::endl;
        return false;
    }

    Eigen::LDLT<Eigen::Matrix3d> ldlt(normal_matrix);
    if(ldlt.info() != Eigen::Success)
    {
        std::cout << "[TagCurrentSpanCenterOnlyBootstrap] execute=0"
                  << " reason=translation_solve_failed"
                  << " current_tag=" << input.current_tag
                  << " constraints=" << constraints
                  << std::endl;
        return false;
    }

    const Eigen::Vector3d translation_delta = ldlt.solve(rhs);
    if(!translation_delta.allFinite())
    {
        std::cout << "[TagCurrentSpanCenterOnlyBootstrap] execute=0"
                  << " reason=nonfinite_translation_delta"
                  << " current_tag=" << input.current_tag
                  << " constraints=" << constraints
                  << std::endl;
        return false;
    }

    auto compute_projected_mean_edge_px =
        [](GeometricCamera* pCamera,
           const g2o::SE3Quat& Tcw,
           const TagLocalWindowObservation& observation) -> double
    {
        if(!pCamera)
            return std::numeric_limits<double>::infinity();

        std::array<Eigen::Vector2d, 4> projected{};
        for(int corner = 0; corner < 4; ++corner)
        {
            const Eigen::Vector3d Pc = Tcw.map(observation.points_tagworld[corner]);
            if(Pc.z() <= 0.0)
                return std::numeric_limits<double>::infinity();
            projected[corner] = pCamera->project(Pc);
        }

        double mean_edge = 0.0;
        for(int corner = 0; corner < 4; ++corner)
            mean_edge += (projected[(corner + 1) % 4] - projected[corner]).norm();
        return 0.25 * mean_edge;
    };

    auto compute_center_rmse_px =
        [](GeometricCamera* pCamera,
           const g2o::SE3Quat& Tcw,
           const TagLocalWindowObservation& observation) -> double
    {
        if(!pCamera)
            return std::numeric_limits<double>::infinity();

        Eigen::Vector3d tag_center = Eigen::Vector3d::Zero();
        Eigen::Vector2d center_px = Eigen::Vector2d::Zero();
        for(int corner = 0; corner < 4; ++corner)
        {
            tag_center += observation.points_tagworld[corner];
            center_px += observation.observations_px[corner];
        }
        tag_center *= 0.25;
        center_px *= 0.25;

        const Eigen::Vector3d Pc = Tcw.map(tag_center);
        if(Pc.z() <= 0.0)
            return std::numeric_limits<double>::infinity();
        return (center_px - pCamera->project(Pc)).norm();
    };

    double final_center_sum_sq = 0.0;
    double final_corner_sum_sq = 0.0;
    double final_edge_ratio_sum = 0.0;
    double final_depth_scale_sum = 0.0;
    int final_count = 0;
    for(const TagLocalWindowObservation& observation : span_observations)
    {
        auto kf_it = kfs_by_id.find(observation.keyframe_id);
        auto pose_it = span_initial_poses.find(observation.keyframe_id);
        if(kf_it == kfs_by_id.end() || pose_it == span_initial_poses.end())
            continue;
        KeyFrame* pKF = kf_it->second;
        if(!pKF || !pKF->mpCamera)
            continue;

        Eigen::Vector3d tag_center = Eigen::Vector3d::Zero();
        Eigen::Vector2d center_px = Eigen::Vector2d::Zero();
        for(int corner = 0; corner < 4; ++corner)
        {
            tag_center += observation.points_tagworld[corner];
            center_px += observation.observations_px[corner];
        }
        tag_center *= 0.25;
        center_px *= 0.25;

        const g2o::SE3Quat& Tcw = pose_it->second;
        const Eigen::Matrix3d Rcw = Tcw.rotation().toRotationMatrix();
        const Eigen::Vector3d C = Tcw.inverse().translation();
        const Eigen::Vector3d C_center = C + translation_delta;
        const Eigen::Vector3d pc_center = Rcw * (tag_center - C_center);

        const cv::Point2f center_cv(static_cast<float>(center_px.x()),
                                    static_cast<float>(center_px.y()));
        Eigen::Vector3d ray =
            pKF->mpCamera->unprojectEig(center_cv).cast<double>();
        if(ray.norm() <= 1e-9)
            continue;
        ray.normalize();

        if(observation.mean_edge_px <= 1e-6)
            continue;

        // With rotation fixed by the corridor, center-only tag constraints
        // should place the tag center on the observed center ray; otherwise the
        // current tag span can silently switch to a different correction model.
        double depth = std::max(0.1, pc_center.norm());
        double depth_scale_to_match_edge = 1.0;
        g2o::SE3Quat target_pose;
        bool target_pose_ready = false;
        for(int iter = 0; iter < 6; ++iter)
        {
            const Eigen::Vector3d pc_depth_matched = ray * depth;
            if(pc_depth_matched.z() <= 0.0)
                break;
            const Eigen::Vector3d C_after_iter =
                tag_center - Rcw.transpose() * pc_depth_matched;
            target_pose =
                g2o::SE3Quat(Eigen::Quaterniond(Rcw), -Rcw * C_after_iter);
            const double iter_edge_px =
                compute_projected_mean_edge_px(pKF->mpCamera,
                                               target_pose,
                                               observation);
            if(!std::isfinite(iter_edge_px) || iter_edge_px <= 1e-6)
                break;
            depth_scale_to_match_edge = iter_edge_px / observation.mean_edge_px;
            target_pose_ready = true;
            if(std::abs(depth_scale_to_match_edge - 1.0) < 1e-3)
                break;
            depth = std::max(0.1,
                             std::min(1000.0,
                                      depth * depth_scale_to_match_edge));
        }
        if(!target_pose_ready)
            continue;

        if(input.joint_corner_seed=="range_only")
        {
            if(pKF->mpCamera->GetType()!=GeometricCamera::CAM_PINHOLE)
                throw std::runtime_error("Four-corner ranging requires a rectified pinhole camera");
            WindowSim3Trial::SurveyView view;
            view.id=pKF->mnId;view.tag=observation.tag_id;
            view.world=observation.points_tagworld;view.image=observation.observations_px;
            for(int k=0;k<4;++k)view.intrinsic[k]=pKF->mpCamera->getParameter(k);
            // Use the center and edge measurements to initialize the corner fit.
            // If the fit fails, propagate the failure to the caller.
            const auto fit=TagCornerRange::Fit(view,WindowSim3Trial::Pose(target_pose));
            const double rotation_change=Eigen::AngleAxisd(
                fit.pose.rotation().toRotationMatrix()*Rcw.transpose()).angle()*180/M_PI;
            std::cout<<std::setprecision(17)<<"[TagFourCornerRange] tag="<<observation.tag_id
                <<" kf="<<pKF->mnId<<" frame="<<pKF->mnFrameId<<" accepted="<<fit.converged
                <<" iterations="<<fit.iterations<<" before_cost="<<fit.before_cost
                <<" after_cost="<<fit.after_cost<<" gradient="<<fit.gradient
                <<" min_depth="<<fit.min_depth<<" rotation_delta_deg="<<rotation_change
                <<" center_change_m="<<(WindowSim3Trial::Center(fit.pose)-target_pose.inverse().translation()).norm()
                <<" angle_source=unchanged_visual_rotation"<<std::endl;
            if(!fit.converged)
                throw std::runtime_error("Four-corner position fit did not converge; refusing center fallback");
            target_pose=WindowSim3Trial::Rigid(fit.pose);
        }

        const Eigen::Vector3d C_after = target_pose.inverse().translation();
        const double center_err_px =
            compute_center_rmse_px(pKF->mpCamera, target_pose, observation);
        const double corner_rmse_px =
            ComputeObservationRmsePx(target_pose, pKF->mpCamera, observation);
        const double final_projected_mean_edge_px =
            compute_projected_mean_edge_px(pKF->mpCamera, target_pose, observation);
        if(!std::isfinite(center_err_px) ||
           !std::isfinite(corner_rmse_px) ||
           !std::isfinite(final_projected_mean_edge_px))
        {
            continue;
        }

        const double final_edge_ratio =
            final_projected_mean_edge_px / observation.mean_edge_px;
        final_center_sum_sq += center_err_px * center_err_px;
        final_corner_sum_sq += corner_rmse_px * corner_rmse_px;
        final_edge_ratio_sum += final_edge_ratio;
        final_depth_scale_sum += depth_scale_to_match_edge;
        if(center_err_px <= std::sqrt(5.991) &&
           final_edge_ratio >= 0.75 &&
           final_edge_ratio <= 1.35)
        {
            ++result.inliers;
        }
        ++final_count;

        span_target_poses[pKF->mnId] = target_pose;
        result.optimized_keyframe_poses[pKF->mnId] = target_pose;
        result.max_center_shift_m =
            std::max(result.max_center_shift_m, (C_after - C).norm());
    }

    if(final_count < 2)
    {
        std::cout << "[TagCurrentSpanCenterOnlyBootstrap] execute=0"
                  << " reason=insufficient_positive_depth_after_solve"
                  << " current_tag=" << input.current_tag
                  << " final_count=" << final_count
                  << " constraints=" << constraints
                  << " translation_delta_m=" << translation_delta.norm()
                  << std::endl;
        return false;
    }

    result.acceptance_inliers = result.inliers;
    result.initial_rmse_px =
        depth_positive_observations > 0 ?
            std::sqrt(initial_sum_sq /
                      static_cast<double>(depth_positive_observations)) :
            0.0;
    result.acceptance_initial_rmse_px = result.initial_rmse_px;
    result.final_rmse_px =
        std::sqrt(final_center_sum_sq / static_cast<double>(final_count));
    result.acceptance_final_rmse_px = result.final_rmse_px;
    result.mean_projected_to_detected_edge_ratio =
        final_edge_ratio_sum / static_cast<double>(final_count);
    result.min_projected_to_detected_edge_ratio =
        result.mean_projected_to_detected_edge_ratio;
    result.max_projected_to_detected_edge_ratio =
        result.mean_projected_to_detected_edge_ratio;
    result.mean_depth_scale_to_match_detected_edge =
        final_depth_scale_sum / static_cast<double>(final_count);
    result.mean_view_angle_deg = 0.0;
    result.max_rotation_delta_deg = 0.0;

    std::cout << "[TagCurrentSpanCenterOnlyBootstrap] execute=1"
              << " current_tag=" << input.current_tag
              << " constraints=" << constraints
              << " positive_depth_initial=" << depth_positive_observations
              << " positive_depth_final=" << final_count
              << " translation_delta_m=" << translation_delta.norm()
              << " initial_center_rmse_px=" << result.initial_rmse_px
              << " final_center_rmse_px=" << result.final_rmse_px
              << " final_corner_rmse_px="
              << std::sqrt(final_corner_sum_sq / static_cast<double>(final_count))
              << " mean_edge_ratio="
              << result.mean_projected_to_detected_edge_ratio
              << " mean_depth_scale="
              << result.mean_depth_scale_to_match_detected_edge
              << " target_kfs=" << span_target_poses.size()
              << " model=" << (input.joint_corner_seed=="range_only" ?
                                  "fixed_rotation_four_corner_position":"fixed_rotation_center_edge_depth")
              << std::endl;
    return !span_target_poses.empty();
}

bool BuildCurrentSpanBootstrapTargets(
    const TagSegmentOptimizer::Input& input,
    bool* pbStopFlag,
    std::vector<KeyFrame*>& span_kfs,
    TagLocalWindowObservationVector& span_observations,
    TagKeyframePoseMap& span_initial_poses,
    TagKeyframePoseMap& span_target_poses,
    Optimizer::TagLocalWindowOptimizationResult& bootstrap_result,
    const TagKeyframePoseMap* initial_pose_overrides_tagworld = nullptr,
    const std::vector<KeyFrame*>* span_kfs_override = nullptr,
    const TagLocalWindowObservationVector* span_observations_override = nullptr)
{
    span_kfs = span_kfs_override ?
        *span_kfs_override :
        CollectCurrentObservationSpanAdjustKFs(input);
    span_observations = span_observations_override ?
        *span_observations_override :
        CollectCurrentObservationSpanObservations(input);
    span_initial_poses.clear();
    span_target_poses.clear();

    if(span_kfs.size() < 2 || span_observations.size() < 2)
    {
        std::cout << "[TagSegmentRigidBootstrap] execute=0"
                  << " reason=insufficient_current_span_data"
                  << " current_tag=" << input.current_tag
                  << " span_kfs=" << span_kfs.size()
                  << " span_observations=" << span_observations.size()
                  << std::endl;
        return false;
    }

    for(KeyFrame* pKF : span_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;
        const auto override_it =
            initial_pose_overrides_tagworld ?
                initial_pose_overrides_tagworld->find(pKF->mnId) :
                TagKeyframePoseMap::const_iterator{};
        if(initial_pose_overrides_tagworld &&
           override_it != initial_pose_overrides_tagworld->end())
        {
            span_initial_poses[pKF->mnId] = override_it->second;
        }
        else
        {
            span_initial_poses[pKF->mnId] = ConvertTcwSlamToTagWorldQuat(
                pKF->GetPose(),
                input.R_tagworld_from_s,
                input.t_tagworld_from_s,
                input.scale_tagworld_from_s);
        }
    }

    if(!input.use_corner_observations_in_ba)
    {
        const bool center_only_ok =
            BuildCurrentSpanCenterOnlyTranslationTargets(input,
                                                         span_kfs,
                                                         span_observations,
                                                         span_initial_poses,
                                                         span_target_poses,
                                                         bootstrap_result);
        if(!center_only_ok)
        {
            std::cout << "[TagCurrentSpanBootstrap] execute=0"
                      << " reason=center_only_translation_bootstrap_failed"
                      << " current_tag=" << input.current_tag
                      << " span_kfs=" << span_kfs.size()
                      << " span_observations=" << span_observations.size()
                      << std::endl;
            return false;
        }

        std::cout << "[TagCurrentSpanBootstrap] execute=1"
                  << " current_tag=" << input.current_tag
                  << " tag_observation_model=" << TagObservationModelLabel(input)
                  << " span_kfs=" << span_kfs.size()
                  << " span_observations=" << span_observations.size()
                  << " seeded_kfs="
                  << (initial_pose_overrides_tagworld ?
                          initial_pose_overrides_tagworld->size() : 0)
                  << " bootstrap_solver=center_only_translation"
                  << " initial_rmse_px=" << bootstrap_result.initial_rmse_px
                  << " final_rmse_px=" << bootstrap_result.final_rmse_px
                  << " tag_center_only_edges="
                  << bootstrap_result.tag_center_only_edges
                  << " optimized_kfs=" << span_target_poses.size()
                  << std::endl;
        return true;
    }

    TagKeyframePoseMap empty_overrides;
    std::map<unsigned long, double> empty_pose_priors;
    const std::vector<TagLocalWindowLoopEdgeConstraint>
        empty_loop_edge_constraints;
    const TagKeyframePoseMap& bootstrap_initial_overrides =
        initial_pose_overrides_tagworld ? *initial_pose_overrides_tagworld :
        empty_overrides;
    double bootstrap_relative_pose_weight = 1000000.0;
    int bootstrap_iterations = 50;
    if(span_kfs.size() <= 3)
    {
        bootstrap_relative_pose_weight = 10000.0;
        bootstrap_iterations = 100;
    }
    else if(span_kfs.size() <= 5)
    {
        bootstrap_relative_pose_weight = 100000.0;
        bootstrap_iterations = 80;
    }
    const bool ok = Optimizer::OptimizeTagLocalPoseWindow(
        span_kfs,
        {},
        span_observations,
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s,
        bootstrap_initial_overrides,
        {},
        empty_pose_priors,
        empty_loop_edge_constraints,
        pbStopFlag,
        bootstrap_result,
        bootstrap_iterations,
        std::sqrt(5.991),
        5.991,
        bootstrap_relative_pose_weight,
        input.height_prior_enabled,
        input.camera_minus_tag_height_m,
        input.height_prior_sigma_m,
        input.height_prior_axis_tagworld,
        !input.use_corner_observations_in_ba);

    if(!ok)
    {
        std::cout << "[TagCurrentSpanBootstrap] execute=0"
                  << " reason=bootstrap_optimizer_failed"
                  << " current_tag=" << input.current_tag
                  << " span_kfs=" << span_kfs.size()
                  << " span_observations=" << span_observations.size()
                  << std::endl;
        return false;
    }

    const bool pixel_improved =
        bootstrap_result.final_rmse_px + 1e-6 < bootstrap_result.initial_rmse_px;
    const bool geometry_ok =
        bootstrap_result.mean_projected_to_detected_edge_ratio >= 0.25 &&
        bootstrap_result.mean_projected_to_detected_edge_ratio <= 4.0 &&
        bootstrap_result.mean_view_angle_deg <= 75.0;
    if(!pixel_improved || !geometry_ok)
    {
        std::cout << "[TagCurrentSpanBootstrap] execute=0"
                  << " reason=bootstrap_geometry_not_ready"
                  << " current_tag=" << input.current_tag
                  << " initial_rmse_px=" << bootstrap_result.initial_rmse_px
                  << " final_rmse_px=" << bootstrap_result.final_rmse_px
                  << " mean_edge_ratio="
                  << bootstrap_result.mean_projected_to_detected_edge_ratio
                  << " mean_view_angle_deg="
                  << bootstrap_result.mean_view_angle_deg
                  << std::endl;
        return false;
    }

    for(KeyFrame* pKF : span_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        auto optimized_it = bootstrap_result.optimized_keyframe_poses.find(pKF->mnId);
        if(optimized_it == bootstrap_result.optimized_keyframe_poses.end())
        {
            std::cout << "[TagCurrentSpanBootstrap] execute=0"
                      << " reason=missing_optimized_pose"
                      << " current_tag=" << input.current_tag
                      << " kf=" << pKF->mnId
                      << std::endl;
            return false;
        }
        span_target_poses[pKF->mnId] = optimized_it->second;
    }

    std::cout << "[TagCurrentSpanBootstrap] execute=1"
              << " current_tag=" << input.current_tag
              << " tag_observation_model=" << TagObservationModelLabel(input)
              << " span_kfs=" << span_kfs.size()
              << " span_observations=" << span_observations.size()
              << " seeded_kfs=" << bootstrap_initial_overrides.size()
              << " relative_pose_weight=" << bootstrap_relative_pose_weight
              << " iterations=" << bootstrap_iterations
              << " initial_rmse_px=" << bootstrap_result.initial_rmse_px
              << " final_rmse_px=" << bootstrap_result.final_rmse_px
              << " tag_center_only_edges="
              << bootstrap_result.tag_center_only_edges
              << " mean_edge_ratio="
              << bootstrap_result.mean_projected_to_detected_edge_ratio
              << " mean_view_angle_deg=" << bootstrap_result.mean_view_angle_deg
              << " optimized_kfs=" << span_target_poses.size()
              << std::endl;
    return true;
}

bool BuildTransferredCurrentSpanSeedTargets(
    const TagSegmentOptimizer::Input& input,
    const std::vector<KeyFrame*>& previous_span_kfs,
    const TagLocalWindowObservationVector& previous_span_observations,
    const std::vector<KeyFrame*>& current_span_kfs,
    const TagLocalWindowObservationVector& current_span_observations,
    TagAnchorFrame& previous_anchor_frame,
    TagAnchorFrame& current_anchor_frame,
    TagKeyframePoseMap& current_span_seed_poses,
    size_t& previous_relation_count)
{
    previous_relation_count = 0;
    current_span_seed_poses.clear();

    if(previous_span_kfs.empty() || current_span_kfs.empty() ||
       previous_span_observations.empty() || current_span_observations.empty())
    {
        return false;
    }

    if(!BuildAnchorFrameFromObservations(previous_span_observations,
                                         input.use_tag_orientation_in_anchor,
                                         previous_anchor_frame) ||
       !BuildAnchorFrameFromObservations(current_span_observations,
                                         input.use_tag_orientation_in_anchor,
                                         current_anchor_frame))
    {
        return false;
    }

    g2o::SE3Quat previous_terminal_relation;
    bool have_previous_terminal_relation = false;
    for(KeyFrame* pKF : previous_span_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        const g2o::SE3Quat Tcw_tagworld = ResolveTagWorldPose(
            pKF,
            input.fixed_pose_overrides_tagworld,
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        previous_terminal_relation =
            ConvertTagWorldPoseToAnchorFrame(Tcw_tagworld, previous_anchor_frame);
        have_previous_terminal_relation = true;
        ++previous_relation_count;
    }

    if(!have_previous_terminal_relation)
        return false;

    KeyFrame* pCurrentSeedAnchorKF = nullptr;
    for(KeyFrame* pKF : current_span_kfs)
    {
        if(pKF && !pKF->isBad())
        {
            pCurrentSeedAnchorKF = pKF;
            break;
        }
    }
    if(!pCurrentSeedAnchorKF)
        return false;

    const g2o::SE3Quat seed_anchor_pose_tagworld =
        ConvertAnchorFramePoseToTagWorld(previous_terminal_relation, current_anchor_frame);
    const g2o::SE3Quat current_seed_anchor_raw_pose = ConvertTcwSlamToTagWorldQuat(
        pCurrentSeedAnchorKF->GetPose(),
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s);

    for(KeyFrame* pKF : current_span_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        const g2o::SE3Quat current_raw_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        const g2o::SE3Quat current_relative_motion =
            current_raw_pose * current_seed_anchor_raw_pose.inverse();
        current_span_seed_poses[pKF->mnId] =
            current_relative_motion * seed_anchor_pose_tagworld;
    }

    return !current_span_seed_poses.empty();
}

bool BuildRigidCurrentSpanBootstrapOverrides(
    const TagSegmentOptimizer::Input& input,
    bool* pbStopFlag,
    TagKeyframePoseMap& initial_pose_overrides_tagworld)
{
    std::vector<KeyFrame*> span_kfs;
    TagLocalWindowObservationVector span_observations;
    TagKeyframePoseMap span_initial_poses;
    TagKeyframePoseMap span_target_poses;
    Optimizer::TagLocalWindowOptimizationResult bootstrap_result;
    if(!BuildCurrentSpanBootstrapTargets(input,
                                         pbStopFlag,
                                         span_kfs,
                                         span_observations,
                                         span_initial_poses,
                                         span_target_poses,
                                         bootstrap_result))
    {
        return false;
    }

    Eigen::Matrix3d R_world_delta = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_world_delta = Eigen::Vector3d::Zero();
    double mean_center_fit_error_m = 0.0;
    double max_rotation_fit_error_deg = 0.0;
    if(!EstimateAverageRigidWorldDelta(span_kfs,
                                       span_initial_poses,
                                       span_target_poses,
                                       R_world_delta,
                                       t_world_delta,
                                       mean_center_fit_error_m,
                                       max_rotation_fit_error_deg))
    {
        std::cout << "[TagSegmentRigidBootstrap] execute=0"
                  << " reason=rigid_delta_estimation_failed"
                  << " current_tag=" << input.current_tag
                  << std::endl;
        return false;
    }

    if(mean_center_fit_error_m > 5.0 || max_rotation_fit_error_deg > 20.0)
    {
        std::cout << "[TagSegmentRigidBootstrap] execute=0"
                  << " reason=rigid_delta_not_coherent"
                  << " current_tag=" << input.current_tag
                  << " mean_center_fit_error_m=" << mean_center_fit_error_m
                  << " max_rotation_fit_error_deg=" << max_rotation_fit_error_deg
                  << std::endl;
        return false;
    }

    for(KeyFrame* pKF : input.adjust_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        const g2o::SE3Quat initial_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        const Eigen::Vector3d C_before = initial_pose.inverse().translation();
        const Eigen::Matrix3d Rcw_before =
            initial_pose.rotation().toRotationMatrix();
        const Eigen::Vector3d C_after = R_world_delta * C_before + t_world_delta;
        const Eigen::Matrix3d Rcw_after =
            Rcw_before * R_world_delta.transpose();
        const Eigen::Vector3d tcw_after = -Rcw_after * C_after;
        initial_pose_overrides_tagworld[pKF->mnId] =
            g2o::SE3Quat(Eigen::Quaterniond(Rcw_after), tcw_after);
    }

    std::cout << "[TagSegmentRigidBootstrap] execute=1"
              << " current_tag=" << input.current_tag
              << " span_kfs=" << span_kfs.size()
              << " span_observations=" << span_observations.size()
              << " initial_rmse_px=" << bootstrap_result.initial_rmse_px
              << " final_rmse_px=" << bootstrap_result.final_rmse_px
              << " mean_edge_ratio="
              << bootstrap_result.mean_projected_to_detected_edge_ratio
              << " mean_view_angle_deg=" << bootstrap_result.mean_view_angle_deg
              << " world_delta_translation_m=" << t_world_delta.norm()
              << " world_delta_rotation_deg="
              << RotationMagnitudeDeg(R_world_delta)
              << " mean_center_fit_error_m=" << mean_center_fit_error_m
              << " max_rotation_fit_error_deg=" << max_rotation_fit_error_deg
              << " overridden_adjust_kfs=" << initial_pose_overrides_tagworld.size()
              << std::endl;
    return true;
}

bool BuildTransferredTagSpanRelationOverrides(
    const TagSegmentOptimizer::Input& input,
    bool* pbStopFlag,
    TagKeyframePoseMap& initial_pose_overrides_tagworld,
    double* unchanged_post_scene_scale = nullptr,
    std::set<unsigned long>* measured_current_kfs = nullptr)
{
    if(input.first_tag < 0 || input.current_tag < 0 || input.first_tag == input.current_tag)
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=invalid_tag_pair"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << std::endl;
        return false;
    }

    const std::vector<KeyFrame*> previous_span_kfs =
        CollectObservationSpanWindowKFs(input, input.first_observation_span);
    const TagLocalWindowObservationVector previous_span_observations =
        CollectObservationSpanObservations(
            input, input.first_tag, input.first_observation_span);
    std::vector<KeyFrame*> current_span_kfs =
        CollectObservationSpanWindowKFs(input, input.current_observation_span);
    TagLocalWindowObservationVector current_span_observations =
        CollectObservationSpanObservations(
            input, input.current_tag, input.current_observation_span);
    TagKeyframePoseMap current_span_initial_poses;
    TagKeyframePoseMap current_span_target_poses;
    Optimizer::TagLocalWindowOptimizationResult current_span_bootstrap_result;

    TagAnchorFrame previous_anchor_frame;
    TagAnchorFrame current_anchor_frame;
    TagKeyframePoseMap current_span_seed_poses;
    size_t previous_relation_count = 0;
    const bool first_extended_segment =
        input.event_policy == "first_extended_segment";
    const bool transferred_seed_ready =
        BuildTransferredCurrentSpanSeedTargets(input,
                                               previous_span_kfs,
                                               previous_span_observations,
                                               current_span_kfs,
                                               current_span_observations,
                                               previous_anchor_frame,
                                               current_anchor_frame,
                                               current_span_seed_poses,
                                               previous_relation_count);
    if(!transferred_seed_ready)
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=insufficient_span_data"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " previous_span_kfs=" << previous_span_kfs.size()
                  << " current_span_kfs=" << current_span_kfs.size()
                  << " previous_span_observations=" << previous_span_observations.size()
                  << " current_span_observations=" << current_span_observations.size()
                  << std::endl;
        return false;
    }

    const bool tag_center_only_model = !input.use_corner_observations_in_ba;
    const bool use_visual_ranging_seed =
        tag_center_only_model && input.use_visual_rotation_for_center_ranging;
    const TagKeyframePoseMap* bootstrap_initial_overrides =
        use_visual_ranging_seed || current_span_seed_poses.empty() ?
            nullptr : &current_span_seed_poses;
    const bool current_span_ready =
        BuildCurrentSpanBootstrapTargets(input,
                                         pbStopFlag,
                                         current_span_kfs,
                                         current_span_observations,
                                         current_span_initial_poses,
                                         current_span_target_poses,
                                         current_span_bootstrap_result,
                                         bootstrap_initial_overrides,
                                         &current_span_kfs,
                                         &current_span_observations);
    const bool use_refined_current_span_targets =
        current_span_ready &&
        !current_span_target_poses.empty() &&
        std::isfinite(current_span_bootstrap_result.final_rmse_px) &&
        current_span_bootstrap_result.final_rmse_px <=
            std::max(3.0, input.max_final_rmse_px) &&
        current_span_bootstrap_result.mean_projected_to_detected_edge_ratio >= 0.75 &&
        current_span_bootstrap_result.mean_projected_to_detected_edge_ratio <= 1.35;
    if(!use_refined_current_span_targets)
        current_span_target_poses = use_visual_ranging_seed ?
            current_span_initial_poses : current_span_seed_poses;

    double first_seed_rotation_change_deg = 0.0;
    for(KeyFrame* pKF : current_span_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;
        const auto initial_it = current_span_initial_poses.find(pKF->mnId);
        if(initial_it == current_span_initial_poses.end())
            continue;
        const g2o::SE3Quat visual_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(), input.R_tagworld_from_s,
            input.t_tagworld_from_s, input.scale_tagworld_from_s);
        first_seed_rotation_change_deg = std::max(
            first_seed_rotation_change_deg,
            RotationDeltaDeg(visual_pose.rotation().toRotationMatrix(),
                             initial_it->second.rotation().toRotationMatrix()));
    }
    std::cout << "[TagFirstPassRangingPolicy] execute=1"
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " source="
              << (use_visual_ranging_seed ? "raw_visual_pose" : "anchor_relation_pose")
              << " max_seed_rotation_change_deg=" << first_seed_rotation_change_deg
              << " refined_target=" << (use_refined_current_span_targets ? 1 : 0)
              << std::endl;

    std::cout << "[TagSpanRelationTransferAudit]"
              << " execute=1"
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " tag_window_bootstrap_ready=" << (current_span_ready ? 1 : 0)
              << " relation_seed_kfs=" << current_span_seed_poses.size()
              << " tag_window_target_kfs=" << current_span_target_poses.size()
              << " tag_window_initial_rmse_px="
              << current_span_bootstrap_result.initial_rmse_px
              << " tag_window_final_rmse_px="
              << current_span_bootstrap_result.final_rmse_px
              << " tag_window_mean_edge_ratio="
              << current_span_bootstrap_result.mean_projected_to_detected_edge_ratio
              << " bootstrap_initialization="
              << (bootstrap_initial_overrides ?
                      "relation_seed_pose" :
                      "raw_visual_pose")
              << " relation_seed_policy="
              << (bootstrap_initial_overrides ?
                      "initial_and_fallback" :
                      (use_visual_ranging_seed ? "not_used" : "unavailable"))
              << " decision="
              << (use_refined_current_span_targets ?
                      "use_refined_tag_window_target" :
                      (use_visual_ranging_seed ?
                           "fallback_to_visual_pose_target" :
                           "fallback_to_relation_seed_target"))
              << std::endl;

    std::vector<g2o::SE3Quat> current_relative_templates;
    current_relative_templates.reserve(current_span_kfs.size());
    for(KeyFrame* pKF : current_span_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        auto target_it = current_span_target_poses.find(pKF->mnId);
        if(target_it == current_span_target_poses.end())
            continue;
        current_relative_templates.push_back(
            ConvertTagWorldPoseToAnchorFrame(target_it->second, current_anchor_frame));
    }

    if(current_relative_templates.empty())
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=missing_anchor_relations"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " previous_relations=" << previous_relation_count
                  << " current_relations=" << current_relative_templates.size()
                  << std::endl;
        return false;
    }

    KeyFrame* pLeftAnchorKF = previous_span_kfs.back();
    if(!pLeftAnchorKF || pLeftAnchorKF->isBad())
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=missing_left_anchor_kf"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << std::endl;
        return false;
    }

    const g2o::SE3Quat left_anchor_pose = ResolveTagWorldPose(
        pLeftAnchorKF,
        input.fixed_pose_overrides_tagworld,
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s);
    const unsigned long left_anchor_kf_id = pLeftAnchorKF->mnId;
    const unsigned long right_anchor_start_kf_id = current_span_kfs.front()->mnId;
    KeyFrame* pRightAnchorKF = current_span_kfs.back();
    if(!pRightAnchorKF || pRightAnchorKF->isBad())
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=missing_right_anchor_kf"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << std::endl;
        return false;
    }
    const unsigned long right_anchor_kf_id = pRightAnchorKF->mnId;
    auto right_target_it = current_span_target_poses.find(right_anchor_kf_id);
    if(right_target_it == current_span_target_poses.end())
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=missing_right_anchor_target"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " kf=" << right_anchor_kf_id
                  << std::endl;
        return false;
    }

    if(left_anchor_kf_id >= right_anchor_kf_id)
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=invalid_dual_anchor_range"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " left_anchor_kf=" << left_anchor_kf_id
                  << " right_anchor_kf=" << right_anchor_kf_id
                  << std::endl;
        return false;
    }

    const g2o::SE3Quat right_anchor_before_pose =
        ConvertTcwSlamToTagWorldQuat(
            pRightAnchorKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
    const g2o::SE3Quat right_anchor_after_pose = right_target_it->second;

    const Eigen::Vector3d C_left_before = left_anchor_pose.inverse().translation();
    const Eigen::Vector3d C_right_before =
        right_anchor_before_pose.inverse().translation();
    const Eigen::Vector3d C_right_after =
        right_anchor_after_pose.inverse().translation();
    Eigen::Vector3d C_left_after = C_left_before;
    bool first_extended_relation_left_anchor = false;
    double first_extended_left_anchor_shift_m = 0.0;
    double first_extended_left_relation_seed_yaw_deg = 0.0;
    if(first_extended_segment)
    {
        const Eigen::Vector2d base_active_from(
            C_left_before.x(), C_left_before.y());
        const Eigen::Vector2d base_active_to(
            C_right_before.x(), C_right_before.y());
        const Eigen::Vector2d base_corrected_to(
            C_right_after.x(), C_right_after.y());
        const Eigen::Vector2d base_active_delta =
            base_active_to - base_active_from;
        const Eigen::Vector2d base_corrected_delta =
            base_corrected_to - base_active_from;
        const double base_active_norm = base_active_delta.norm();
        const double base_corrected_norm = base_corrected_delta.norm();
        if(base_active_norm > 1e-9 && base_corrected_norm > 1e-9 &&
           std::isfinite(base_active_norm) && std::isfinite(base_corrected_norm))
        {
            const double c0 = std::max(-1.0, std::min(1.0,
                base_active_delta.dot(base_corrected_delta) /
                (base_active_norm * base_corrected_norm)));
            const double s0 =
                (base_active_delta.x() * base_corrected_delta.y() -
                 base_active_delta.y() * base_corrected_delta.x()) /
                (base_active_norm * base_corrected_norm);
            Eigen::Matrix3d R_world_delta_base = Eigen::Matrix3d::Identity();
            R_world_delta_base(0, 0) = c0;
            R_world_delta_base(0, 1) = -s0;
            R_world_delta_base(1, 0) = s0;
            R_world_delta_base(1, 1) = c0;
            const Eigen::Vector3d first_tag_center =
                previous_anchor_frame.center_tagworld;
            C_left_after =
                first_tag_center +
                R_world_delta_base * (C_left_before - first_tag_center);
            first_extended_relation_left_anchor = true;
            first_extended_left_anchor_shift_m =
                (C_left_after - C_left_before).norm();
            first_extended_left_relation_seed_yaw_deg =
                std::atan2(s0, c0) * 180.0 / M_PI;
        }
    }
    const Eigen::Vector2d active_from(C_left_before.x(), C_left_before.y());
    const Eigen::Vector2d active_to(C_right_before.x(), C_right_before.y());
    const Eigen::Vector2d corrected_from(C_left_after.x(), C_left_after.y());
    const Eigen::Vector2d corrected_to(C_right_after.x(), C_right_after.y());
    const Eigen::Vector2d active_delta = active_to - active_from;
    const Eigen::Vector2d corrected_delta = corrected_to - corrected_from;
    const double active_norm = active_delta.norm();
    const double corrected_norm = corrected_delta.norm();
    if(active_norm <= 1e-9 || corrected_norm <= 1e-9 ||
       !std::isfinite(active_norm) || !std::isfinite(corrected_norm))
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=degenerate_dual_anchor_similarity"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " active_span_m=" << active_norm
                  << " corrected_span_m=" << corrected_norm
                  << std::endl;
        return false;
    }
    const double local_scale = corrected_norm / active_norm;
    if(unchanged_post_scene_scale)
        *unchanged_post_scene_scale=local_scale;
    const double c = std::max(-1.0, std::min(1.0,
        active_delta.dot(corrected_delta) / (active_norm * corrected_norm)));
    const double s =
        (active_delta.x() * corrected_delta.y() -
         active_delta.y() * corrected_delta.x()) /
        (active_norm * corrected_norm);
    Eigen::Matrix2d R2;
    R2 << c, -s,
          s,  c;
    Eigen::Matrix3d R_world_delta = Eigen::Matrix3d::Identity();
    R_world_delta(0, 0) = R2(0, 0);
    R_world_delta(0, 1) = R2(0, 1);
    R_world_delta(1, 0) = R2(1, 0);
    R_world_delta(1, 1) = R2(1, 1);
    const double inv_active_span_sq = 1.0 / active_delta.squaredNorm();
    const double z_delta_left = C_left_after.z() - C_left_before.z();
    const double z_delta_right = C_right_after.z() - C_right_before.z();
    const double yaw_delta_deg = std::atan2(s, c) * 180.0 / M_PI;
    std::cout << "[TagSpanRelationEndpointAudit]"
              << " execute=1"
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " left_anchor_kf=" << left_anchor_kf_id
              << " right_anchor_start_kf=" << right_anchor_start_kf_id
              << " right_anchor_kf=" << right_anchor_kf_id
              << " active_span_m=" << active_norm
              << " corrected_span_m=" << corrected_norm
              << " local_scale=" << local_scale
              << " yaw_delta_deg=" << yaw_delta_deg
              << " z_delta_left_m=" << z_delta_left
              << " z_delta_right_m=" << z_delta_right
              << " left_before=(" << C_left_before.x() << ","
              << C_left_before.y() << "," << C_left_before.z() << ")"
              << " left_after=(" << C_left_after.x() << ","
              << C_left_after.y() << "," << C_left_after.z() << ")"
              << " right_before=(" << C_right_before.x() << ","
              << C_right_before.y() << "," << C_right_before.z() << ")"
              << " right_after=(" << C_right_after.x() << ","
              << C_right_after.y() << "," << C_right_after.z() << ")"
              << " left_anchor_after_policy="
              << (first_extended_relation_left_anchor ?
                      "first_tag_center_relation" :
                      "fixed_left_anchor_camera_center")
              << " first_extended_left_anchor_shift_m="
              << first_extended_left_anchor_shift_m
              << " first_extended_left_relation_seed_yaw_deg="
              << first_extended_left_relation_seed_yaw_deg
              << " reason=pair_transfer_anchor_delta"
              << std::endl;

    auto sample_dual_anchor_seed = [&](KeyFrame* pKF,
                                       g2o::SE3Quat& seeded_pose) -> bool
    {
        if(!pKF || pKF->isBad())
            return false;
        const g2o::SE3Quat initial_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        const Eigen::Vector3d C_before = initial_pose.inverse().translation();
        const Eigen::Vector2d active_xy(C_before.x(), C_before.y());
        double alpha =
            (active_xy - active_from).dot(active_delta) * inv_active_span_sq;
        alpha = std::max(0.0, std::min(1.0, alpha));

        const Eigen::Vector2d corrected_xy =
            corrected_from + local_scale * R2 * (active_xy - active_from);
        Eigen::Vector3d C_after = C_before;
        C_after.x() = corrected_xy.x();
        C_after.y() = corrected_xy.y();
        C_after.z() =
            C_before.z() + (1.0 - alpha) * z_delta_left +
                alpha * z_delta_right;

        const Eigen::Matrix3d R_before =
            initial_pose.rotation().toRotationMatrix();
        const Eigen::Matrix3d R_after =
            input.use_rotation_in_transfer ?
                R_before * R_world_delta.transpose() :
                R_before;
        seeded_pose = BuildTagWorldPose(R_after, C_after);
        return true;
    };
    auto sample_post_current_tail_seed =
        [&](KeyFrame* pKF,
            g2o::SE3Quat& seeded_pose) -> bool
    {
        if(!pKF || pKF->isBad())
            return false;
        const g2o::SE3Quat initial_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        const Eigen::Vector3d C_before = initial_pose.inverse().translation();
        const Eigen::Vector3d C_right_before =
            right_anchor_before_pose.inverse().translation();
        const Eigen::Vector3d C_right_after =
            right_anchor_after_pose.inverse().translation();
        const Eigen::Vector3d tail_delta_before =
            C_before - C_right_before;

        Eigen::Vector3d C_after = C_right_after;
        const Eigen::Vector2d tail_delta_xy(
            tail_delta_before.x(), tail_delta_before.y());
        const Eigen::Vector2d tail_delta_after_xy =
            local_scale * R2 * tail_delta_xy;
        C_after.x() += tail_delta_after_xy.x();
        C_after.y() += tail_delta_after_xy.y();
        C_after.z() += tail_delta_before.z();

        const Eigen::Matrix3d R_before =
            initial_pose.rotation().toRotationMatrix();
        const Eigen::Matrix3d R_after =
            input.use_rotation_in_transfer ?
                R_before * R_world_delta.transpose() :
                R_before;
        seeded_pose = BuildTagWorldPose(R_after, C_after);

        std::cout << "[TagSpanPostCurrentTailSeedAudit]"
                  << " execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " kf=" << pKF->mnId
                  << " frame=" << pKF->mnFrameId
                  << " right_anchor_kf=" << right_anchor_kf_id
                  << " before_tail_delta_m=" << tail_delta_before.norm()
                  << " after_tail_delta_m="
                  << (C_after - C_right_after).norm()
                  << " local_scale=" << local_scale
                  << " local_yaw_delta_deg=" << yaw_delta_deg
                  << " rotation_delta_deg="
                  << RotationDeltaDeg(R_before, R_after)
                  << " reason=post_current_tail_loop_style_similarity_continuity"
                  << std::endl;
        return true;
    };
    auto sample_dual_anchor_seed_between =
        [&](KeyFrame* pKF,
            const g2o::SE3Quat& from_before_pose,
            const g2o::SE3Quat& from_after_pose,
            const g2o::SE3Quat& to_before_pose,
            const g2o::SE3Quat& to_after_pose,
            g2o::SE3Quat& seeded_pose) -> bool
    {
        if(!pKF || pKF->isBad())
            return false;
        const g2o::SE3Quat initial_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        const Eigen::Vector3d C_from_before =
            from_before_pose.inverse().translation();
        const Eigen::Vector3d C_from_after =
            from_after_pose.inverse().translation();
        const Eigen::Vector3d C_to_before =
            to_before_pose.inverse().translation();
        const Eigen::Vector3d C_to_after =
            to_after_pose.inverse().translation();
        const Eigen::Vector2d active_from(C_from_before.x(), C_from_before.y());
        const Eigen::Vector2d active_to(C_to_before.x(), C_to_before.y());
        const Eigen::Vector2d corrected_from(C_from_after.x(), C_from_after.y());
        const Eigen::Vector2d corrected_to(C_to_after.x(), C_to_after.y());
        const Eigen::Vector2d active_delta = active_to - active_from;
        const Eigen::Vector2d corrected_delta = corrected_to - corrected_from;
        const double active_norm = active_delta.norm();
        const double corrected_norm = corrected_delta.norm();
        if(active_norm <= 1e-9 || corrected_norm <= 1e-9 ||
           !std::isfinite(active_norm) || !std::isfinite(corrected_norm))
        {
            return false;
        }

        const double local_scale = corrected_norm / active_norm;
        const double c_local = std::max(-1.0, std::min(1.0,
            active_delta.dot(corrected_delta) / (active_norm * corrected_norm)));
        const double s_local =
            (active_delta.x() * corrected_delta.y() -
             active_delta.y() * corrected_delta.x()) /
            (active_norm * corrected_norm);
        Eigen::Matrix2d R2_local;
        R2_local << c_local, -s_local,
                    s_local,  c_local;
        Eigen::Matrix3d R_world_delta_local = Eigen::Matrix3d::Identity();
        R_world_delta_local(0, 0) = R2_local(0, 0);
        R_world_delta_local(0, 1) = R2_local(0, 1);
        R_world_delta_local(1, 0) = R2_local(1, 0);
        R_world_delta_local(1, 1) = R2_local(1, 1);

        const Eigen::Vector3d C_before = initial_pose.inverse().translation();
        const Eigen::Vector2d active_xy(C_before.x(), C_before.y());
        double alpha =
            (active_xy - active_from).dot(active_delta) /
            active_delta.squaredNorm();
        alpha = std::max(0.0, std::min(1.0, alpha));

        const Eigen::Vector2d corrected_xy =
            corrected_from + local_scale * R2_local * (active_xy - active_from);
        Eigen::Vector3d C_after = C_before;
        C_after.x() = corrected_xy.x();
        C_after.y() = corrected_xy.y();
        C_after.z() =
            C_before.z() +
            (1.0 - alpha) * (C_from_after.z() - C_from_before.z()) +
            alpha * (C_to_after.z() - C_to_before.z());

        const Eigen::Matrix3d R_before =
            initial_pose.rotation().toRotationMatrix();
        const Eigen::Matrix3d R_after =
            input.use_rotation_in_transfer ?
                R_before * R_world_delta_local.transpose() :
                R_before;
        seeded_pose = BuildTagWorldPose(R_after, C_after);
        return true;
    };

    bool current_span_shape_refined_targets = false;
    Optimizer::TagLocalWindowOptimizationResult current_span_shape_bootstrap_result;
    if(tag_center_only_model && use_refined_current_span_targets)
    {
        TagKeyframePoseMap dual_anchor_current_span_seed_poses;
        for(KeyFrame* pKF : current_span_kfs)
        {
            g2o::SE3Quat seeded_pose;
            if(sample_dual_anchor_seed(pKF, seeded_pose))
                dual_anchor_current_span_seed_poses[pKF->mnId] = seeded_pose;
        }

        TagKeyframePoseMap current_span_shape_target_poses;
        if(!dual_anchor_current_span_seed_poses.empty() &&
           BuildCurrentSpanCenterOnlyTranslationTargets(
               input,
               current_span_kfs,
               current_span_observations,
               dual_anchor_current_span_seed_poses,
               current_span_shape_target_poses,
               current_span_shape_bootstrap_result))
        {
            const bool shape_targets_ready =
                !current_span_shape_target_poses.empty() &&
                std::isfinite(current_span_shape_bootstrap_result.final_rmse_px) &&
                current_span_shape_bootstrap_result.final_rmse_px <=
                    std::max(3.0, input.max_final_rmse_px) &&
                current_span_shape_bootstrap_result.mean_projected_to_detected_edge_ratio >= 0.75 &&
                current_span_shape_bootstrap_result.mean_projected_to_detected_edge_ratio <= 1.35;
            if(shape_targets_ready)
            {
                current_span_target_poses = current_span_shape_target_poses;
                current_span_bootstrap_result =
                    current_span_shape_bootstrap_result;
                current_span_shape_refined_targets = true;
            }
        }

        std::cout << "[TagSpanCurrentShapeTargetAudit]"
                  << " execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " dual_anchor_seed_kfs="
                  << dual_anchor_current_span_seed_poses.size()
                  << " shape_target_kfs="
                  << current_span_target_poses.size()
                  << " shape_refined="
                  << (current_span_shape_refined_targets ? 1 : 0)
                  << " shape_final_rmse_px="
                  << current_span_shape_bootstrap_result.final_rmse_px
                  << " shape_mean_edge_ratio="
                  << current_span_shape_bootstrap_result.mean_projected_to_detected_edge_ratio
                  << " reason=center_only_target_uses_dual_anchor_shape_rotation"
                  << std::endl;
    }

    TagKeyframePoseMap first_span_observation_target_poses;
    Optimizer::TagLocalWindowOptimizationResult first_span_observation_target_result;
    bool first_span_observation_targets_ready = false;
    bool first_span_start_boundary_target_ready = false;
    bool first_span_end_boundary_target_ready = false;
    g2o::SE3Quat first_span_start_boundary_before_pose = left_anchor_pose;
    g2o::SE3Quat first_span_start_boundary_after_pose = left_anchor_pose;
    g2o::SE3Quat first_span_end_boundary_before_pose = left_anchor_pose;
    g2o::SE3Quat first_span_end_boundary_after_pose = left_anchor_pose;
    if(first_extended_segment && tag_center_only_model)
    {
        TagKeyframePoseMap first_span_dual_anchor_seed_poses;
        for(KeyFrame* pKF : previous_span_kfs)
        {
            g2o::SE3Quat seeded_pose;
            if(sample_dual_anchor_seed(pKF, seeded_pose))
                first_span_dual_anchor_seed_poses[pKF->mnId] = seeded_pose;
        }

        if(!first_span_dual_anchor_seed_poses.empty() &&
           BuildCurrentSpanCenterOnlyTranslationTargets(
               input,
               previous_span_kfs,
               previous_span_observations,
               first_span_dual_anchor_seed_poses,
               first_span_observation_target_poses,
               first_span_observation_target_result))
        {
            first_span_observation_targets_ready =
                !first_span_observation_target_poses.empty() &&
                std::isfinite(first_span_observation_target_result.final_rmse_px) &&
                first_span_observation_target_result.final_rmse_px <=
                    std::max(3.0, input.max_final_rmse_px) &&
                first_span_observation_target_result.mean_projected_to_detected_edge_ratio >= 0.75 &&
                first_span_observation_target_result.mean_projected_to_detected_edge_ratio <= 1.35;
        }
        if(first_span_observation_targets_ready)
        {
            if(!previous_span_kfs.empty() && previous_span_kfs.front())
            {
                first_span_start_boundary_before_pose =
                    ConvertTcwSlamToTagWorldQuat(
                        previous_span_kfs.front()->GetPose(),
                        input.R_tagworld_from_s,
                        input.t_tagworld_from_s,
                        input.scale_tagworld_from_s);
                auto start_boundary_target_it =
                    first_span_observation_target_poses.find(
                        previous_span_kfs.front()->mnId);
                if(start_boundary_target_it !=
                   first_span_observation_target_poses.end())
                {
                    first_span_start_boundary_after_pose =
                        start_boundary_target_it->second;
                    first_span_start_boundary_target_ready = true;
                }
            }

            auto end_boundary_target_it =
                first_span_observation_target_poses.find(left_anchor_kf_id);
            if(end_boundary_target_it !=
               first_span_observation_target_poses.end())
            {
                first_span_end_boundary_after_pose =
                    end_boundary_target_it->second;
                first_span_end_boundary_target_ready = true;
            }
        }

        std::cout << "[TagSpanFirstObservationTargetAudit]"
                  << " execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " dual_anchor_seed_kfs="
                  << first_span_dual_anchor_seed_poses.size()
                  << " target_kfs="
                  << first_span_observation_target_poses.size()
                  << " target_ready="
                  << (first_span_observation_targets_ready ? 1 : 0)
                  << " target_initial_rmse_px="
                  << first_span_observation_target_result.initial_rmse_px
                  << " target_final_rmse_px="
                  << first_span_observation_target_result.final_rmse_px
                  << " target_mean_edge_ratio="
                  << first_span_observation_target_result.mean_projected_to_detected_edge_ratio
                  << " start_boundary_target_ready="
                  << (first_span_start_boundary_target_ready ? 1 : 0)
                  << " start_boundary_kf="
                  << (!previous_span_kfs.empty() && previous_span_kfs.front() ?
                          previous_span_kfs.front()->mnId : 0)
                  << " end_boundary_target_ready="
                  << (first_span_end_boundary_target_ready ? 1 : 0)
                  << " end_boundary_kf=" << left_anchor_kf_id
                  << " reason=first_extended_left_observed_span_uses_same_rotation_with_tag_center_translation"
                  << std::endl;
    }

    double max_seed_translation_delta_m = 0.0;
    double max_seed_rotation_delta_deg = 0.0;
    int current_span_exact_targets = 0;
    int current_span_exact_targets_applied = 0;
    int current_span_exact_targets_shape_preserved = 0;
    int current_span_right_anchor_exact_targets = 0;
    int current_span_similarity_rotation_targets = 0;
    int current_span_shape_preserved_targets = 0;
    int current_span_exact_fallback_targets = 0;
    int current_span_exact_projection_guard_targets = 0;
    int current_span_exact_residual_guard_targets = 0;
    int current_span_exact_targets_rejected = 0;
    int first_span_relation_preserved_targets = 0;
    int first_span_observation_targets_applied = 0;
    int current_span_shape_seed_valid_observed = 0;
    int current_span_shape_seed_invalid_observed = 0;
    int current_span_exact_due_invalid_shape_seed = 0;
    double current_span_shape_seed_min_depth_m = std::numeric_limits<double>::infinity();
    double current_span_shape_vs_exact_center_delta_sum_m = 0.0;
    double current_span_shape_vs_exact_center_delta_max_m = 0.0;
    int current_span_shape_vs_exact_center_delta_count = 0;

    std::unordered_map<unsigned long, const TagLocalWindowObservation*> current_observations_by_kf;
    current_observations_by_kf.reserve(current_span_observations.size());
    for(const TagLocalWindowObservation& observation : current_span_observations)
        current_observations_by_kf[observation.keyframe_id] = &observation;

    const bool force_exact_observed_span_seed =
        tag_center_only_model &&
        use_refined_current_span_targets &&
        !current_span_target_poses.empty();
    bool use_piecewise_exact_span_seed_for_current_side =
        force_exact_observed_span_seed;
    int piecewise_exact_span_invalid_observed = 0;
    for(KeyFrame* pKF : current_span_kfs)
    {
        if(!pKF || pKF->isBad() || !pKF->mpCamera)
            continue;
        const auto observation_it = current_observations_by_kf.find(pKF->mnId);
        if(observation_it == current_observations_by_kf.end() ||
           !observation_it->second)
        {
            continue;
        }
        auto exact_target_it = current_span_target_poses.find(pKF->mnId);
        if(exact_target_it == current_span_target_poses.end())
            continue;
        const double exact_target_min_depth_m =
            ComputeObservationMinDepthM(exact_target_it->second,
                                        *observation_it->second);
        const double exact_target_rmse_px =
            ComputeObservationRmsePx(exact_target_it->second,
                                     pKF->mpCamera,
                                     *observation_it->second);
        const bool exact_target_projection_valid =
            exact_target_min_depth_m > 0.0 &&
            std::isfinite(exact_target_rmse_px);
        g2o::SE3Quat shape_seed_pose;
        const bool has_shape_seed =
            sample_dual_anchor_seed(pKF, shape_seed_pose);
        const double shape_seed_min_depth_m =
            has_shape_seed ?
                ComputeObservationMinDepthM(shape_seed_pose,
                                            *observation_it->second) :
                -std::numeric_limits<double>::infinity();
        const double shape_seed_rmse_px =
            has_shape_seed ?
                ComputeObservationRmsePx(shape_seed_pose,
                                         pKF->mpCamera,
                                         *observation_it->second) :
                std::numeric_limits<double>::infinity();
        const bool shape_seed_projection_valid =
            has_shape_seed &&
            shape_seed_min_depth_m > 0.0 &&
            std::isfinite(shape_seed_rmse_px);
        if(!first_extended_segment &&
           exact_target_projection_valid &&
           !shape_seed_projection_valid)
        {
            use_piecewise_exact_span_seed_for_current_side = true;
            ++piecewise_exact_span_invalid_observed;
        }
    }

    auto start_target_it =
        current_span_target_poses.find(right_anchor_start_kf_id);
    const bool piecewise_exact_span_ready =
        use_piecewise_exact_span_seed_for_current_side &&
        start_target_it != current_span_target_poses.end();
    const g2o::SE3Quat right_anchor_start_before_pose =
        ConvertTcwSlamToTagWorldQuat(
            current_span_kfs.front()->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
    const g2o::SE3Quat right_anchor_start_after_pose =
        piecewise_exact_span_ready ?
            start_target_it->second :
            right_anchor_start_before_pose;

    const auto final_terminal_it =
        current_span_target_poses.find(right_anchor_kf_id);
    if(final_terminal_it != current_span_target_poses.end())
    {
        const Eigen::Vector3d final_terminal_center =
            final_terminal_it->second.inverse().translation();
        std::cout << "[TagTwoPassRangingAudit] execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " right_anchor_kf=" << right_anchor_kf_id
                  << " second_pass_refined="
                  << (current_span_shape_refined_targets ? 1 : 0)
                  << " first_to_final_terminal_delta_m="
                  << (final_terminal_center - C_right_after).norm()
                  << " first_terminal_center=(" << C_right_after.transpose() << ")"
                  << " final_terminal_center=(" << final_terminal_center.transpose() << ")"
                  << " pre_optimizer=1"
                  << " intermediate_uses_final_start="
                  << (piecewise_exact_span_ready ? 1 : 0)
                  << std::endl;
    }

    for(KeyFrame* pKF : input.adjust_kfs)
    {
        if(!pKF || pKF->isBad())
            continue;

        const g2o::SE3Quat initial_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        g2o::SE3Quat seeded_pose;
        const bool is_first_observation_span_kf =
            first_extended_segment &&
            IsWithinObservationSpan(pKF->mnId, input.first_observation_span);
        auto exact_target_it = current_span_target_poses.find(pKF->mnId);
        auto first_span_observation_target_it =
            first_span_observation_target_poses.find(pKF->mnId);
        if(exact_target_it != current_span_target_poses.end())
            ++current_span_exact_targets;

        const bool is_right_anchor = pKF->mnId == right_anchor_kf_id;
        bool exact_target_projection_valid = false;
        double exact_target_min_depth_m = std::numeric_limits<double>::infinity();
        double exact_target_rmse_px = std::numeric_limits<double>::infinity();
        if(exact_target_it != current_span_target_poses.end() && pKF->mpCamera)
        {
            auto observation_it = current_observations_by_kf.find(pKF->mnId);
            if(observation_it != current_observations_by_kf.end() &&
               observation_it->second)
            {
                exact_target_min_depth_m =
                    ComputeObservationMinDepthM(exact_target_it->second,
                                                *observation_it->second);
                exact_target_rmse_px =
                    ComputeObservationRmsePx(exact_target_it->second,
                                             pKF->mpCamera,
                                             *observation_it->second);
                exact_target_projection_valid =
                    exact_target_min_depth_m > 0.0 &&
                    std::isfinite(exact_target_rmse_px);
                if(!exact_target_projection_valid)
                    ++current_span_exact_targets_rejected;
            }
        }

        const TagLocalWindowObservation* current_observation = nullptr;
        auto observation_it = current_observations_by_kf.find(pKF->mnId);
        if(observation_it != current_observations_by_kf.end())
            current_observation = observation_it->second;

        g2o::SE3Quat shape_seed_pose;
        const bool has_shape_seed = sample_dual_anchor_seed(pKF, shape_seed_pose);
        double shape_seed_min_depth_m = std::numeric_limits<double>::infinity();
        double shape_seed_rmse_px = std::numeric_limits<double>::infinity();
        if(has_shape_seed && current_observation && pKF->mpCamera)
        {
            shape_seed_min_depth_m =
                ComputeObservationMinDepthM(shape_seed_pose, *current_observation);
            shape_seed_rmse_px =
                ComputeObservationRmsePx(shape_seed_pose,
                                         pKF->mpCamera,
                                         *current_observation);
        }
        const bool shape_seed_observation_valid =
            !current_observation ||
            !pKF->mpCamera ||
            (shape_seed_min_depth_m > 0.0 &&
             std::isfinite(shape_seed_rmse_px));
        const bool usable_shape_seed =
            has_shape_seed && shape_seed_observation_valid;
        if(has_shape_seed && current_observation && pKF->mpCamera)
        {
            current_span_shape_seed_min_depth_m =
                std::min(current_span_shape_seed_min_depth_m,
                         shape_seed_min_depth_m);
            if(usable_shape_seed)
                ++current_span_shape_seed_valid_observed;
            else
                ++current_span_shape_seed_invalid_observed;
        }

        const bool has_valid_current_span_exact_target =
            exact_target_it != current_span_target_poses.end() &&
            exact_target_projection_valid;
        const bool exact_observed_span_contract =
            force_exact_observed_span_seed &&
            current_observation &&
            has_valid_current_span_exact_target;
        const bool exact_projection_guard =
            has_valid_current_span_exact_target &&
            !usable_shape_seed;
        const bool exact_residual_guard = false;
        const bool use_current_span_exact_target =
            has_valid_current_span_exact_target &&
            (exact_observed_span_contract || exact_projection_guard) &&
            !piecewise_exact_span_ready;
        bool used_current_range = false;
        bool used_piecewise_exact_span_seed = false;
        const bool is_before_current_observation_span =
            pKF->mnId < right_anchor_start_kf_id;
        const bool is_after_current_observation_span =
            pKF->mnId > right_anchor_kf_id;
        if(is_first_observation_span_kf &&
           first_span_observation_targets_ready &&
           first_span_observation_target_it !=
               first_span_observation_target_poses.end())
        {
            seeded_pose = first_span_observation_target_it->second;
            ++first_span_observation_targets_applied;
        }
        else if(piecewise_exact_span_ready)
        {
            if(has_valid_current_span_exact_target)
            {
                seeded_pose = exact_target_it->second;
                used_current_range = use_refined_current_span_targets;
                ++current_span_exact_targets_applied;
                if(has_shape_seed && !usable_shape_seed)
                    ++current_span_exact_due_invalid_shape_seed;
            }
            else if(is_before_current_observation_span)
            {
                const bool use_first_span_start_boundary =
                    first_extended_segment &&
                    first_span_start_boundary_target_ready &&
                    pKF->mnId < input.first_observation_span.start_kf_id;
                const bool use_first_span_end_boundary =
                    first_extended_segment &&
                    first_span_end_boundary_target_ready &&
                    pKF->mnId > input.first_observation_span.end_kf_id;
                const g2o::SE3Quat& left_boundary_before_pose =
                    use_first_span_start_boundary ?
                        first_span_start_boundary_before_pose :
                        first_span_end_boundary_before_pose;
                const g2o::SE3Quat& left_boundary_after_pose =
                    use_first_span_start_boundary ?
                        first_span_start_boundary_after_pose :
                    use_first_span_end_boundary ?
                        first_span_end_boundary_after_pose :
                        left_anchor_pose;
                if(!sample_dual_anchor_seed_between(
                       pKF,
                       left_boundary_before_pose,
                       left_boundary_after_pose,
                       right_anchor_start_before_pose,
                       right_anchor_start_after_pose,
                       seeded_pose))
                {
                    continue;
                }
            }
            else if(is_after_current_observation_span)
            {
                if(!sample_post_current_tail_seed(pKF, seeded_pose))
                {
                    continue;
                }
            }
            else
            {
                continue;
            }
            used_piecewise_exact_span_seed = true;
            ++current_span_similarity_rotation_targets;
            if(exact_target_it != current_span_target_poses.end())
                ++current_span_exact_fallback_targets;
        }
        else if(use_current_span_exact_target)
        {
            if(is_right_anchor)
                ++current_span_right_anchor_exact_targets;
            else if(exact_projection_guard)
                ++current_span_exact_projection_guard_targets;
            else if(exact_residual_guard)
                ++current_span_exact_residual_guard_targets;
            if(has_shape_seed && !usable_shape_seed)
                ++current_span_exact_due_invalid_shape_seed;
            ++current_span_exact_targets_applied;
            seeded_pose = exact_target_it->second;
            used_current_range = use_refined_current_span_targets;
        }
        else if(usable_shape_seed)
        {
            seeded_pose = shape_seed_pose;
            ++current_span_shape_preserved_targets;
            if(exact_target_it != current_span_target_poses.end())
                ++current_span_exact_targets_shape_preserved;
        }
        else
        {
            continue;
        }
        initial_pose_overrides_tagworld[pKF->mnId] = seeded_pose;
        if(measured_current_kfs && current_observation && used_current_range)
            measured_current_kfs->insert(pKF->mnId);

        const Eigen::Vector3d C_before = initial_pose.inverse().translation();
        const Eigen::Vector3d C_after = seeded_pose.inverse().translation();
        if(is_first_observation_span_kf)
        {
            ++first_span_relation_preserved_targets;
            std::cout << "[TagSpanFirstObservationSeed]"
                      << " execute=1"
                      << " first_tag=" << input.first_tag
                      << " current_tag=" << input.current_tag
                      << " kf=" << pKF->mnId
                      << " frame=" << pKF->mnFrameId
                      << " source=unified_dual_anchor_first_tag_relation_left_seed"
                      << " first_span_observation_target="
                      << (first_span_observation_target_it !=
                              first_span_observation_target_poses.end() ? 1 : 0)
                      << " first_span_observation_target_applied="
                      << (is_first_observation_span_kf &&
                          first_span_observation_targets_ready &&
                          first_span_observation_target_it !=
                              first_span_observation_target_poses.end() ? 1 : 0)
                      << " seed_translation_delta_m="
                      << (C_after - C_before).norm()
                      << " seed_rotation_delta_deg="
                      << RotationDeltaDeg(
                             initial_pose.rotation().toRotationMatrix(),
                             seeded_pose.rotation().toRotationMatrix())
                      << " left_anchor_after_policy="
                      << (first_extended_relation_left_anchor ?
                              "first_tag_center_relation" :
                              "fixed_left_anchor_camera_center")
                      << " reason=first_span_uses_same_seed_as_corridor"
                      << std::endl;
        }
        if(has_shape_seed && exact_target_it != current_span_target_poses.end())
        {
            const Eigen::Vector3d C_shape =
                shape_seed_pose.inverse().translation();
            const Eigen::Vector3d C_exact =
                exact_target_it->second.inverse().translation();
            const double shape_vs_exact_delta_m = (C_shape - C_exact).norm();
            current_span_shape_vs_exact_center_delta_sum_m +=
                shape_vs_exact_delta_m;
            current_span_shape_vs_exact_center_delta_max_m =
                std::max(current_span_shape_vs_exact_center_delta_max_m,
                         shape_vs_exact_delta_m);
            ++current_span_shape_vs_exact_center_delta_count;
        }
        if(current_observation && pKF->mpCamera)
        {
            const double seed_min_depth_m =
                ComputeObservationMinDepthM(seeded_pose, *current_observation);
            const double seed_rmse_px =
                ComputeObservationRmsePx(seeded_pose,
                                         pKF->mpCamera,
                                         *current_observation);
            const double initial_rmse_px =
                ComputeObservationRmsePx(initial_pose,
                                         pKF->mpCamera,
                                         *current_observation);
            std::cout << "[TagSpanRelationSeedAudit]"
                      << " execute=1"
                      << " first_tag=" << input.first_tag
                      << " current_tag=" << input.current_tag
                      << " kf=" << pKF->mnId
                      << " frame=" << pKF->mnFrameId
                      << " is_right_anchor=" << (is_right_anchor ? 1 : 0)
                      << " exact_candidate="
                      << (exact_target_it != current_span_target_poses.end() ? 1 : 0)
                      << " exact_projection_valid="
                      << (exact_target_projection_valid ? 1 : 0)
                      << " exact_rmse_px=" << exact_target_rmse_px
                      << " exact_min_depth_m=" << exact_target_min_depth_m
                      << " used_exact="
                      << ((use_current_span_exact_target ||
                           (used_piecewise_exact_span_seed &&
                            has_valid_current_span_exact_target)) ? 1 : 0)
                      << " exact_observed_span_contract="
                      << (exact_observed_span_contract ? 1 : 0)
                      << " exact_projection_guard="
                      << (exact_projection_guard ? 1 : 0)
                      << " exact_residual_guard="
                      << (exact_residual_guard ? 1 : 0)
                      << " piecewise_exact_span_seed="
                      << (used_piecewise_exact_span_seed ? 1 : 0)
                      << " shape_seed_rmse_px=" << shape_seed_rmse_px
                      << " shape_seed_min_depth_m=" << shape_seed_min_depth_m
                      << " usable_shape_seed="
                      << (usable_shape_seed ? 1 : 0)
                      << " seed_rmse_px=" << seed_rmse_px
                      << " seed_min_depth_m=" << seed_min_depth_m
                      << " initial_rmse_px=" << initial_rmse_px
                      << " seed_translation_delta_m="
                      << (C_after - C_before).norm()
                      << " seed_rotation_delta_deg="
                      << RotationDeltaDeg(
                             initial_pose.rotation().toRotationMatrix(),
                             seeded_pose.rotation().toRotationMatrix())
                      << " reason=current_span_seed_contract"
                      << std::endl;
        }
        max_seed_translation_delta_m = std::max(
            max_seed_translation_delta_m,
            (C_after - C_before).norm());
        max_seed_rotation_delta_deg = std::max(
            max_seed_rotation_delta_deg,
            RotationDeltaDeg(initial_pose.rotation().toRotationMatrix(),
                             seeded_pose.rotation().toRotationMatrix()));
    }

    const Eigen::Vector3d tag_center_delta =
        current_anchor_frame.center_tagworld - previous_anchor_frame.center_tagworld;
    std::cout << "[TagSpanRelationTransfer] execute=1"
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " previous_span_kfs=" << previous_span_kfs.size()
              << " current_span_kfs=" << current_span_kfs.size()
              << " use_tag_orientation="
              << (input.use_tag_orientation_in_anchor ? 1 : 0)
              << " anchor_mode="
              << (input.use_tag_orientation_in_anchor ?
                    "tag_local_se3" : "tag_centered_world_se3")
              << " left_anchor_kf=" << left_anchor_kf_id
              << " right_anchor_start_kf=" << right_anchor_start_kf_id
              << " right_anchor_kf=" << right_anchor_kf_id
              << " controls=2"
              << " corridor_seed_mode=dual_anchor_shape_preserving_similarity"
              << " local_scale=" << local_scale
              << " local_yaw_delta_deg=" << yaw_delta_deg
              << " z_delta_right_m=" << z_delta_right
              << " current_bootstrap_source="
              << (current_span_shape_refined_targets ?
                      "dual_anchor_shape_initialized_tag_center_window_ba" :
                  use_refined_current_span_targets ?
                      (tag_center_only_model ?
                           (bootstrap_initial_overrides ?
                                "relation_seed_initialized_tag_center_window_ba" :
                                "raw_visual_initialized_tag_center_window_ba") :
                           "relation_seed_initialized_corner_window_ba") :
                      "relation_seed_hard_anchor")
              << " current_bootstrap_initial_rmse_px="
              << current_span_bootstrap_result.initial_rmse_px
              << " current_bootstrap_final_rmse_px="
              << current_span_bootstrap_result.final_rmse_px
              << " current_bootstrap_mean_edge_ratio="
              << current_span_bootstrap_result.mean_projected_to_detected_edge_ratio
              << " current_span_exact_targets="
              << current_span_exact_targets
              << " current_span_exact_targets_applied="
              << current_span_exact_targets_applied
              << " current_span_exact_targets_shape_preserved="
              << current_span_exact_targets_shape_preserved
              << " current_span_right_anchor_exact_targets="
              << current_span_right_anchor_exact_targets
              << " current_span_shape_preserved_targets="
              << current_span_shape_preserved_targets
              << " current_span_similarity_rotation_targets="
              << current_span_similarity_rotation_targets
              << " current_span_exact_fallback_targets="
              << current_span_exact_fallback_targets
              << " current_span_exact_projection_guard_targets="
              << current_span_exact_projection_guard_targets
              << " current_span_exact_residual_guard_targets="
              << current_span_exact_residual_guard_targets
              << " first_span_relation_preserved_targets="
              << first_span_relation_preserved_targets
              << " first_span_observation_targets_ready="
              << (first_span_observation_targets_ready ? 1 : 0)
              << " first_span_observation_targets_applied="
              << first_span_observation_targets_applied
              << " first_span_start_boundary_target_ready="
              << (first_span_start_boundary_target_ready ? 1 : 0)
              << " first_span_end_boundary_target_ready="
              << (first_span_end_boundary_target_ready ? 1 : 0)
              << " current_span_exact_targets_rejected="
              << current_span_exact_targets_rejected
              << " current_span_shape_seed_valid_observed="
              << current_span_shape_seed_valid_observed
              << " current_span_shape_seed_invalid_observed="
              << current_span_shape_seed_invalid_observed
              << " current_span_exact_due_invalid_shape_seed="
              << current_span_exact_due_invalid_shape_seed
              << " current_side_piecewise_exact_span_seed="
              << (piecewise_exact_span_ready ? 1 : 0)
              << " current_side_piecewise_exact_span_invalid_observed="
              << piecewise_exact_span_invalid_observed
              << " current_span_shape_seed_min_depth_m="
              << (current_span_shape_seed_min_depth_m ==
                      std::numeric_limits<double>::infinity() ?
                      0.0 : current_span_shape_seed_min_depth_m)
              << " current_span_shape_vs_exact_mean_center_delta_m="
              << (current_span_shape_vs_exact_center_delta_count > 0 ?
                      current_span_shape_vs_exact_center_delta_sum_m /
                          static_cast<double>(
                              current_span_shape_vs_exact_center_delta_count) :
                      0.0)
              << " current_span_shape_vs_exact_max_center_delta_m="
              << current_span_shape_vs_exact_center_delta_max_m
              << " current_span_exact_target_policy="
              << (piecewise_exact_span_ready ?
                      (force_exact_observed_span_seed ?
                           "piecewise_exact_observed_span_with_boundary_continuity" :
                           "piecewise_exact_span_for_observed_and_boundary_continuity_when_shape_invalid") :
                      "dual_anchor_shape_seed_if_projection_valid_else_exact_initial_seed")
              << " tag_center_delta_m=" << tag_center_delta.norm()
              << " max_seed_translation_delta_m="
              << max_seed_translation_delta_m
              << " max_seed_rotation_delta_deg="
              << max_seed_rotation_delta_deg
              << " overridden_adjust_kfs="
              << initial_pose_overrides_tagworld.size()
              << std::endl;
    LogPoseMapObservationResiduals(
        "relation_seed_initial_overrides", input, initial_pose_overrides_tagworld);
    LogTagRelativeSideAudit(
        "relation_seed_initial_overrides", input, initial_pose_overrides_tagworld);
    return true;
}

std::vector<KeyFrame*> BuildProtectedWarpScope(
    const std::vector<KeyFrame*>& candidate_kfs,
    const TagSegmentTransactionPlan& plan,
    size_t* protected_kf_count = nullptr, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> warp_scope_kfs;
    warp_scope_kfs.reserve(candidate_kfs.size());
    size_t protected_count = 0;
    for(KeyFrame* pKF : candidate_kfs)
    {
        if(!pKF || access.Bad(pKF))
            continue;
        if(IsProtectedObservationKeyFrame(pKF->mnId, plan))
        {
            ++protected_count;
            continue;
        }
        warp_scope_kfs.push_back(pKF);
    }
    if(protected_kf_count)
        *protected_kf_count = protected_count;
    return warp_scope_kfs;
}

void LogWarpScopeSummary(const char* stage,
                         const TagSegmentTransactionPlan& plan,
                         const size_t protected_kf_count,
                         const std::vector<KeyFrame*>& warp_scope_kfs,
                         KeyFrame* pFromKF = nullptr,
                         KeyFrame* pToKF = nullptr,
                         KeyFrame* pPropagationAnchorKF = nullptr)
{
    if(!stage)
        return;

    std::cout << "[TagSegmentWarpScope] execute=1"
              << " stage=" << stage
              << " plan_id=" << plan.plan_id
              << " protected_observation_span_kfs=" << protected_kf_count
              << " first_span=[" << SummarizeObservationSpan(plan.first_observation_span) << "]"
              << " current_span=[" << SummarizeObservationSpan(plan.current_observation_span) << "]"
              << " warp_scope_kfs=" << warp_scope_kfs.size()
              << " ids=[" << SummarizeKeyFrameIds(warp_scope_kfs) << "]";
    if(pFromKF)
        std::cout << " warp_from_kf=" << pFromKF->mnId;
    if(pToKF)
        std::cout << " warp_to_kf=" << pToKF->mnId;
    if(pPropagationAnchorKF)
        std::cout << " propagation_anchor_kf=" << pPropagationAnchorKF->mnId;
    std::cout << std::endl;
}

void InjectTagObservationBridgeConnections(
    const std::vector<KeyFrame*>& first_tag_kfs,
    const std::vector<KeyFrame*>& current_tag_kfs,
    std::map<KeyFrame*, std::set<KeyFrame*> >& loop_connections)
{
    if(first_tag_kfs.empty() || current_tag_kfs.empty())
        return;

    const size_t bridge_count = std::min(first_tag_kfs.size(), current_tag_kfs.size());
    for(size_t i = 0; i < bridge_count; ++i)
    {
        KeyFrame* pFirstKF = first_tag_kfs[i];
        KeyFrame* pCurrentKF = current_tag_kfs[i];
        if(!pFirstKF || !pCurrentKF || pFirstKF == pCurrentKF)
            continue;
        if(pFirstKF->isBad() || pCurrentKF->isBad())
            continue;
        loop_connections[pCurrentKF].insert(pFirstKF);
    }

    std::cout << "[TagSegmentObservationBridge]"
              << " execute=1"
              << " first_tag_kfs=" << first_tag_kfs.size()
              << " current_tag_kfs=" << current_tag_kfs.size()
              << " inserted_pairs=" << bridge_count
              << std::endl;
}

std::vector<MapPoint*> CollectMapPointsFromKeyFrames(const std::vector<KeyFrame*>& keyframes, Map* pMap, const TagMapValues& access = {})
{
    std::vector<MapPoint*> points;
    if(!pMap)
        return points;

    std::unordered_set<unsigned long> seen_ids;
    seen_ids.reserve(keyframes.size() * 64);

    for(KeyFrame* pKF : keyframes)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            continue;

        const std::vector<MapPoint*> current_mps = access.Slots(pKF);
        for(MapPoint* pMP : current_mps)
        {
            if(!pMP || access.Bad(pMP) || access.Owner(pMP) != pMap)
                continue;
            if(!seen_ids.insert(pMP->mnId).second)
                continue;
            points.push_back(pMP);
        }
    }

    return points;
}

std::vector<KeyFrame*> CollectCovisibleNeighborhoodKFs(KeyFrame* pAnchorKF, Map* pMap, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> result;
    if(!pAnchorKF || !pMap || access.Bad(pAnchorKF) || access.Owner(pAnchorKF) != pMap)
        return result;

    std::unordered_set<unsigned long> seen_ids;
    seen_ids.reserve(128);

    auto add_kf = [&](KeyFrame* pKF)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            return;
        if(!seen_ids.insert(pKF->mnId).second)
            return;
        result.push_back(pKF);
    };

    add_kf(pAnchorKF);

    const std::vector<KeyFrame*> covisible_kfs = access.Neighbors(pAnchorKF);
    for(KeyFrame* pKF : covisible_kfs)
        add_kf(pKF);

    std::sort(result.begin(), result.end(),
              [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });
    return result;
}

std::vector<KeyFrame*> CollectKeyFramesInIdRange(Map* pMap,
                                                 const std::vector<KeyFrame*>& all_map_kfs,
                                                 const unsigned long first_kf_id,
                                                 const unsigned long last_kf_id, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> result;
    if(!pMap || first_kf_id == 0 || last_kf_id == 0 || first_kf_id > last_kf_id)
        return result;

    for(KeyFrame* pKF : all_map_kfs)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            continue;
        if(pKF->mnId < first_kf_id || pKF->mnId > last_kf_id)
            continue;
        result.push_back(pKF);
    }

    std::sort(result.begin(), result.end(),
              [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });
    return result;
}

std::vector<KeyFrame*> MergeUniqueKeyFrames(const std::vector<KeyFrame*>& primary,
                                            const std::vector<KeyFrame*>& secondary,
                                            Map* pMap,
                                            const unsigned long min_kf_id,
                                            const unsigned long max_kf_id, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> merged;
    merged.reserve(primary.size() + secondary.size());
    std::unordered_set<unsigned long> seen_ids;
    seen_ids.reserve(primary.size() + secondary.size());

    auto try_add = [&](KeyFrame* pKF)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            return;
        if(pKF->mnId < min_kf_id || pKF->mnId > max_kf_id)
            return;
        if(!seen_ids.insert(pKF->mnId).second)
            return;
        merged.push_back(pKF);
    };

    for(KeyFrame* pKF : primary)
        try_add(pKF);
    for(KeyFrame* pKF : secondary)
        try_add(pKF);

    std::sort(merged.begin(), merged.end(),
              [](KeyFrame* a, KeyFrame* b) { return a && b ? a->mnId < b->mnId : a < b; });
    return merged;
}

std::vector<MapPoint*> FilterMapPointsByReferenceSplit(const std::vector<MapPoint*>& map_points,
                                                       const unsigned long last_first_side_kf_id,
                                                       size_t* skipped_bad_or_null = nullptr,
                                                       size_t* skipped_duplicate = nullptr,
                                                       size_t* skipped_missing_ref = nullptr,
                                                       size_t* skipped_ref_after_split = nullptr, const TagMapValues& access = {})
{
    std::vector<MapPoint*> result;
    result.reserve(map_points.size());
    std::unordered_set<unsigned long> seen_ids;
    seen_ids.reserve(map_points.size());

    for(MapPoint* pMP : map_points)
    {
        if(!pMP || access.Bad(pMP))
        {
            if(skipped_bad_or_null)
                ++(*skipped_bad_or_null);
            continue;
        }
        if(!seen_ids.insert(pMP->mnId).second)
        {
            if(skipped_duplicate)
                ++(*skipped_duplicate);
            continue;
        }

        KeyFrame* pRefKF = access.Reference(pMP);
        if(!pRefKF || access.Bad(pRefKF))
        {
            if(skipped_missing_ref)
                ++(*skipped_missing_ref);
            continue;
        }
        if(pRefKF->mnId > last_first_side_kf_id)
        {
            if(skipped_ref_after_split)
                ++(*skipped_ref_after_split);
            continue;
        }
        result.push_back(pMP);
    }

    return result;
}

void LogTagSegmentMPDistributionAudit(
    const TagSegmentTransactionPlan& plan,
    const std::vector<KeyFrame*>& corridor_kfs,
    const std::vector<MapPoint*>& map_points,
    const std::unordered_set<unsigned long>& corrected_mp_ids,
    const unsigned long split_kf_id, const TagMapValues& access = {})
{
    constexpr size_t kBuckets = 8;
    struct Bucket
    {
        size_t total = 0;
        size_t moved = 0;
        size_t unmoved = 0;
        size_t missing_ref = 0;
        size_t ref_old_side = 0;
        size_t ref_current_side = 0;
        size_t old_side_observations = 0;
        size_t current_side_observations = 0;
        unsigned long min_ref = std::numeric_limits<unsigned long>::max();
        unsigned long max_ref = 0;
    };

    if(corridor_kfs.empty())
    {
        std::cout << "[TagSegmentMPDistributionAudit] execute=0"
                  << " plan_id=" << plan.plan_id
                  << " reason=no_corridor_kfs"
                  << std::endl;
        return;
    }

    unsigned long min_kf = std::numeric_limits<unsigned long>::max();
    unsigned long max_kf = 0;
    for(KeyFrame* pKF : corridor_kfs)
    {
        if(!pKF || access.Bad(pKF))
            continue;
        min_kf = std::min(min_kf, pKF->mnId);
        max_kf = std::max(max_kf, pKF->mnId);
    }
    if(min_kf == std::numeric_limits<unsigned long>::max() || max_kf < min_kf)
    {
        std::cout << "[TagSegmentMPDistributionAudit] execute=0"
                  << " plan_id=" << plan.plan_id
                  << " reason=invalid_corridor_range"
                  << std::endl;
        return;
    }

    std::array<Bucket, kBuckets> buckets;
    size_t total = 0;
    size_t moved = 0;
    size_t unmoved = 0;
    size_t missing_ref = 0;
    size_t old_side_obs_total = 0;
    size_t current_side_obs_total = 0;
    std::unordered_set<unsigned long> seen_mp_ids;
    seen_mp_ids.reserve(map_points.size());

    const unsigned long range = std::max<unsigned long>(1, max_kf - min_kf + 1);
    for(MapPoint* pMP : map_points)
    {
        if(!pMP || access.Bad(pMP))
            continue;
        if(!seen_mp_ids.insert(pMP->mnId).second)
            continue;

        KeyFrame* pRefKF = access.Reference(pMP);
        unsigned long ref_id = pRefKF && !access.Bad(pRefKF) ? pRefKF->mnId : 0;
        size_t bucket_index = 0;
        if(ref_id >= min_kf && ref_id <= max_kf)
        {
            bucket_index =
                std::min(kBuckets - 1,
                         static_cast<size_t>(
                             ((ref_id - min_kf) * kBuckets) / range));
        }
        else if(ref_id > max_kf)
        {
            bucket_index = kBuckets - 1;
        }

        Bucket& bucket = buckets[bucket_index];
        ++bucket.total;
        ++total;
        const bool was_moved =
            corrected_mp_ids.find(pMP->mnId) != corrected_mp_ids.end();
        if(was_moved)
        {
            ++bucket.moved;
            ++moved;
        }
        else
        {
            ++bucket.unmoved;
            ++unmoved;
        }

        if(ref_id == 0)
        {
            ++bucket.missing_ref;
            ++missing_ref;
        }
        else
        {
            bucket.min_ref = std::min(bucket.min_ref, ref_id);
            bucket.max_ref = std::max(bucket.max_ref, ref_id);
            if(ref_id <= split_kf_id)
                ++bucket.ref_old_side;
            else
                ++bucket.ref_current_side;
        }

        const std::map<KeyFrame*, std::tuple<int,int> > observations =
            access.PointObservations(pMP);
        for(const auto& obs : observations)
        {
            KeyFrame* pObsKF = obs.first;
            if(!pObsKF || access.Bad(pObsKF))
                continue;
            if(pObsKF->mnId <= split_kf_id)
            {
                ++bucket.old_side_observations;
                ++old_side_obs_total;
            }
            else
            {
                ++bucket.current_side_observations;
                ++current_side_obs_total;
            }
        }
    }

    std::cout << "[TagSegmentMPDistributionAudit] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " split_kf=" << split_kf_id
              << " corridor_min_kf=" << min_kf
              << " corridor_max_kf=" << max_kf
              << " input_mps=" << map_points.size()
              << " unique_mps=" << total
              << " moved_mps=" << moved
              << " unmoved_mps=" << unmoved
              << " missing_ref=" << missing_ref
              << " old_side_observations=" << old_side_obs_total
              << " current_side_observations=" << current_side_obs_total
              << " buckets=" << kBuckets
              << std::endl;

    for(size_t i = 0; i < kBuckets; ++i)
    {
        const Bucket& bucket = buckets[i];
        const unsigned long bucket_start =
            min_kf + static_cast<unsigned long>((range * i) / kBuckets);
        const unsigned long bucket_end =
            i + 1 == kBuckets ? max_kf :
                min_kf + static_cast<unsigned long>((range * (i + 1)) / kBuckets) - 1;
        std::cout << "[TagSegmentMPDistributionBucket] execute=1"
                  << " plan_id=" << plan.plan_id
                  << " bucket=" << i
                  << " kf_start=" << bucket_start
                  << " kf_end=" << bucket_end
                  << " total=" << bucket.total
                  << " moved=" << bucket.moved
                  << " unmoved=" << bucket.unmoved
                  << " missing_ref=" << bucket.missing_ref
                  << " ref_old_side=" << bucket.ref_old_side
                  << " ref_current_side=" << bucket.ref_current_side
                  << " old_side_obs=" << bucket.old_side_observations
                  << " current_side_obs=" << bucket.current_side_observations
                  << " min_ref="
                  << (bucket.min_ref == std::numeric_limits<unsigned long>::max() ? 0 : bucket.min_ref)
                  << " max_ref=" << bucket.max_ref
                  << std::endl;
    }
}

std::string SummarizeKeyFrameIds(const std::vector<KeyFrame*>& keyframes, const size_t max_ids)
{
    std::ostringstream oss;
    const size_t n = std::min(max_ids, keyframes.size());
    for(size_t i = 0; i < n; ++i)
    {
        if(i > 0)
            oss << ",";
        oss << keyframes[i]->mnId;
    }
    if(keyframes.size() > max_ids)
        oss << ",...";
    return oss.str();
}

std::string SummarizeObservationSpan(const TagObservationKfSpan& span)
{
    std::ostringstream oss;
    oss << "tag=" << span.tag_id
        << " start_kf=" << span.start_kf_id
        << " end_kf=" << span.end_kf_id
        << " start_frame=" << span.start_frame_id
        << " end_frame=" << span.end_frame_id
        << " closed=" << (span.closed ? 1 : 0);
    return oss.str();
}

void ApplyLoopStyleWindowCorrection(Map* pMap,
                                    KeyFrame* pAnchorKF,
                                    const std::vector<KeyFrame*>& scope_kfs,
                                    const std::map<KeyFrame*, Sophus::SE3f>& before_scope_poses,
                                    unsigned long max_ref_kf_id_for_ref_based,
                                    std::unordered_set<unsigned long>* corrected_mp_ids_out,
                                    LoopClosing::KeyFrameAndPose* corrected_sim3_out,
                                    LoopClosing::KeyFrameAndPose* non_corrected_sim3_out,
                                    TagSegmentOptimizer::Result& result,
                                    bool map_update_lock_already_held = false,
                                    TagConnectionUpdate* prepared_connections = nullptr,
                                    const TagMapPreparation* prepared_map = nullptr, const TagMapValues& access = {})
{
    if(!pMap || !pAnchorKF || access.Bad(pAnchorKF))
        return;

    const auto total_t0 = std::chrono::steady_clock::now();
    CorrectedPoseMap corrected_sim3;
    CorrectedPoseMap non_corrected_sim3;
    corrected_sim3.clear();
    non_corrected_sim3.clear();
    for(KeyFrame* pKF : scope_kfs)
    {
        if(!pKF || access.Bad(pKF))
            continue;

        auto before_it = before_scope_poses.find(pKF);
        if(before_it == before_scope_poses.end())
            continue;

        const Sophus::SE3f Tcw_before = before_it->second;
        non_corrected_sim3[pKF] = g2o::Sim3(Tcw_before.unit_quaternion().cast<double>(),
                                            Tcw_before.translation().cast<double>(),
                                            1.0);
    }

    auto anchor_before_it = before_scope_poses.find(pAnchorKF);
    if(anchor_before_it == before_scope_poses.end())
    {
        std::cout << "[TagSegmentBAPropagate] execute=0"
                  << " reason=no_corrected_scope"
                  << " scope_kfs=" << scope_kfs.size()
                  << std::endl;
        return;
    }

    std::unordered_map<unsigned long, double> local_scene_scales_by_kf;
    if(!result.optimized_scene_scales.empty())
    {
        local_scene_scales_by_kf.insert(result.optimized_scene_scales.begin(),
                                        result.optimized_scene_scales.end());
        // Rigid out-of-window propagation retains unit scene scale.
        for(KeyFrame* pKF : scope_kfs)
            if(pKF) local_scene_scales_by_kf.emplace(pKF->mnId, 1.0);
    }
    else
        local_scene_scales_by_kf = EstimateLocalSceneScalesByKF(scope_kfs, before_scope_poses, access);
    int sim3_scaled_kfs = 0;
    double sim3_scene_scale_sum = 0.0;
    double sim3_scene_scale_min = std::numeric_limits<double>::infinity();
    double sim3_scene_scale_max = 0.0;

    for(KeyFrame* pKF : scope_kfs)
    {
        if(!pKF || access.Bad(pKF))
            continue;

        auto before_it = before_scope_poses.find(pKF);
        if(before_it == before_scope_poses.end())
            continue;

        const Sophus::SE3f Tcw_after = access.Pose(pKF);
        double local_scene_scale = 1.0;
        auto scale_it = local_scene_scales_by_kf.find(pKF->mnId);
        if(scale_it != local_scene_scales_by_kf.end() &&
           std::isfinite(scale_it->second) &&
           scale_it->second > 1e-6)
        {
            local_scene_scale = scale_it->second;
        }
        const double corrected_sim3_scale = 1.0 / local_scene_scale;
        const g2o::Sim3 g2oCorrectedSiw(
            Tcw_after.unit_quaternion().cast<double>(),
            corrected_sim3_scale * Tcw_after.translation().cast<double>(),
            corrected_sim3_scale);
        corrected_sim3[pKF] = g2oCorrectedSiw;
        if(std::abs(local_scene_scale - 1.0) > 1e-4)
        {
            ++sim3_scaled_kfs;
            sim3_scene_scale_sum += local_scene_scale;
            sim3_scene_scale_min =
                std::min(sim3_scene_scale_min, local_scene_scale);
            sim3_scene_scale_max =
                std::max(sim3_scene_scale_max, local_scene_scale);
        }

        const double s = g2oCorrectedSiw.scale();
        const Sophus::SE3d correctedTiw(g2oCorrectedSiw.rotation(),
                                        g2oCorrectedSiw.translation() / s);
        access.SetPreviousPose(pKF, before_it->second);
        access.SetPose(pKF, correctedTiw.cast<float>());
        result.non_corrected_poses[pKF->mnId] = before_it->second;
        if(result.corrected_poses.emplace(pKF->mnId, access.Pose(pKF)).second)
            ++result.corrected_kfs;
        else
            result.corrected_poses[pKF->mnId] = access.Pose(pKF);
    }

    const bool bImuInit = access.ImuInitialized(pMap);
    std::unordered_set<unsigned long> corrected_mp_ids;
    corrected_mp_ids.reserve(8192);
    auto rotation_angle_deg = [](const Sophus::SE3f& T) -> float
    {
        const float trace = T.rotationMatrix().trace();
        const float cos_theta = std::max(-1.0f, std::min(1.0f, 0.5f * (trace - 1.0f)));
        return std::acos(cos_theta) * 180.0f / static_cast<float>(M_PI);
    };

    std::unordered_set<unsigned long> prepared_owners;
    if (prepared_map)
        for (const auto& entry : corrected_sim3)
            if (prepared_map->SameTransfer(entry.first->mnId, non_corrected_sim3.at(entry.first), entry.second))
                prepared_owners.insert(entry.first->mnId);
    size_t prepared_points = 0;
    int ref_based_corrected_mps = 0;
    int observer_fallback_corrected_mps = 0;
    const bool tag_handoff_owner_policy =
        max_ref_kf_id_for_ref_based != 0;
    std::vector<KeyFrame*> map_point_owner_kfs = scope_kfs;
    std::sort(map_point_owner_kfs.begin(),
              map_point_owner_kfs.end(),
              [max_ref_kf_id_for_ref_based,
               tag_handoff_owner_policy](KeyFrame* a, KeyFrame* b)
              {
                  if(!a || !b)
                      return a > b;
                  if(tag_handoff_owner_policy)
                  {
                      const bool a_post_anchor =
                          a->mnId > max_ref_kf_id_for_ref_based;
                      const bool b_post_anchor =
                          b->mnId > max_ref_kf_id_for_ref_based;
                      if(a_post_anchor != b_post_anchor)
                          return a_post_anchor > b_post_anchor;
                  }
                  return a->mnId > b->mnId;
              });
    map_point_owner_kfs.erase(
        std::unique(map_point_owner_kfs.begin(),
                    map_point_owner_kfs.end()),
        map_point_owner_kfs.end());

    double map_point_lock_sec = 0.0;
    std::unique_ptr<std::unique_lock<std::mutex>> owned_map_lock;
    {
        const auto lock_t0 = std::chrono::steady_clock::now();
        if(!map_update_lock_already_held && !access.Pending())
            owned_map_lock.reset(new std::unique_lock<std::mutex>(pMap->mMutexMapUpdate));

        for(KeyFrame* pKF : map_point_owner_kfs)
        {
            if(!pKF || access.Bad(pKF))
                continue;
            auto corrected_owner_it = corrected_sim3.find(pKF);
            auto non_corrected_owner_it = non_corrected_sim3.find(pKF);
            if(corrected_owner_it == corrected_sim3.end() ||
               non_corrected_owner_it == non_corrected_sim3.end())
            {
                continue;
            }
            const g2o::Sim3& g2oObservedCorrectedSiw =
                corrected_owner_it->second;
            const g2o::Sim3& g2oObservedSiw =
                non_corrected_owner_it->second;

            const std::vector<MapPoint*> observed_points = access.Slots(pKF);
            for(MapPoint* pMP : observed_points)
            {
                if(!pMP || access.Bad(pMP))
                    continue;
                if(!corrected_mp_ids.insert(pMP->mnId).second)
                    continue;

                KeyFrame* pCorrectionKF = pKF;
                const g2o::Sim3* pCorrectedSiw = &g2oObservedCorrectedSiw;
                const g2o::Sim3* pNonCorrectedSiw = &g2oObservedSiw;

                KeyFrame* pRefKF = access.Reference(pMP);
                bool used_ref_based_correction = false;
                if(pRefKF && !access.Bad(pRefKF) && access.Owner(pRefKF) == pMap)
                {
                    auto corrected_ref_it = corrected_sim3.find(pRefKF);
                    auto non_corrected_ref_it = non_corrected_sim3.find(pRefKF);
                    if(corrected_ref_it != corrected_sim3.end() &&
                       non_corrected_ref_it != non_corrected_sim3.end())
                    {
                        pCorrectionKF = pRefKF;
                        pCorrectedSiw = &corrected_ref_it->second;
                        pNonCorrectedSiw = &non_corrected_ref_it->second;
                        used_ref_based_correction = true;
                    }
                }

                const Eigen::Vector3f initial = access.Position(pMP);
                Eigen::Vector3f corrected_position;
                if (prepared_map && prepared_owners.count(pCorrectionKF->mnId) &&
                    prepared_map->PreparedPosition(pMP->mnId, pCorrectionKF->mnId, initial, corrected_position)) {
                    ++prepared_points;
                } else {
                    corrected_position = pCorrectedSiw->inverse().map(pNonCorrectedSiw->map(initial.cast<double>())).cast<float>();
                }
                access.SetPosition(pMP, corrected_position);
                access.SetOwner(pMP, pAnchorKF->mnId, pCorrectionKF->mnId);
                pMP->UpdateNormalAndDepth(access);
                if(used_ref_based_correction)
                {
                    ++ref_based_corrected_mps;
                    ++result.ref_based_corrected_mps;
                }
                else
                {
                    ++observer_fallback_corrected_mps;
                    ++result.observer_fallback_corrected_mps;
                }
                ++result.corrected_mps;
                RecordCorrectedMapPointId(result, pMP->mnId);
            }

            if(bImuInit)
            {
                const Eigen::Quaternionf Rcor =
                    (g2oObservedCorrectedSiw.rotation().inverse() *
                     g2oObservedSiw.rotation()).cast<float>();
                access.SetVelocity(pKF, Rcor * access.Velocity(pKF));
            }
        }
        map_point_lock_sec = SecondsSince(lock_t0);
    }

    if (prepared_map)
        std::cout << "[TagPointPublication] prepared=" << prepared_points
                  << " total=" << corrected_mp_ids.size() << std::endl;
    result.updated_connections += UpdateConnectionsForKeyFrames(scope_kfs, prepared_connections, access);

    if(corrected_mp_ids_out)
        corrected_mp_ids_out->insert(corrected_mp_ids.begin(), corrected_mp_ids.end());
    if(corrected_sim3_out)
        corrected_sim3_out->insert(corrected_sim3.begin(), corrected_sim3.end());
    if(non_corrected_sim3_out)
        non_corrected_sim3_out->insert(non_corrected_sim3.begin(), non_corrected_sim3.end());
    result.corrected_sim3_entries =
        std::max(result.corrected_sim3_entries, static_cast<int>(corrected_sim3.size()));
    result.non_corrected_sim3_entries =
        std::max(result.non_corrected_sim3_entries, static_cast<int>(non_corrected_sim3.size()));

    std::cout << "[TagSegmentBAPropagate] execute=1"
              << " anchor_kf=" << pAnchorKF->mnId
              << " scope_kfs=" << scope_kfs.size()
              << " corrected_kfs=" << corrected_sim3.size()
              << " corrected_mps=" << corrected_mp_ids.size()
              << " max_ref_kf_id_for_ref_based="
              << max_ref_kf_id_for_ref_based
              << " mp_owner_order="
              << (tag_handoff_owner_policy ?
                      "post_anchor_live_first" :
                      "reference_bootstrap")
              << " ref_override_policy="
              << "reference_if_refkf_corrected_else_observer"
              << " ref_based_mps=" << ref_based_corrected_mps
              << " observer_fallback_mps=" << observer_fallback_corrected_mps
              << std::endl;
    std::cout << "[TagSegmentCorrectedSim3ScaleAudit] execute=1"
              << " anchor_kf=" << pAnchorKF->mnId
              << " scope_kfs=" << scope_kfs.size()
              << " scaled_kfs=" << sim3_scaled_kfs
              << " mean_scene_scale="
              << (sim3_scaled_kfs > 0 ?
                  sim3_scene_scale_sum / sim3_scaled_kfs : 1.0)
              << " min_scene_scale="
              << (sim3_scaled_kfs > 0 ? sim3_scene_scale_min : 1.0)
              << " max_scene_scale="
              << (sim3_scaled_kfs > 0 ? sim3_scene_scale_max : 1.0)
              << " sim3_scale_policy=inverse_local_scene_scale"
              << " reason=loop_style_sim3_must_carry_tag_corridor_scale"
              << std::endl;
    std::cout << "[TagMapUpdateLockTiming] execute=1"
              << " stage=mp_correction"
              << " anchor_kf=" << pAnchorKF->mnId
              << " scope_kfs=" << scope_kfs.size()
              << " owner_kfs=" << map_point_owner_kfs.size()
              << " corrected_mps=" << corrected_mp_ids.size()
              << " lock_already_held="
              << (map_update_lock_already_held ? 1 : 0)
              << " lock_sec=" << map_point_lock_sec
              << " total_sec=" << SecondsSince(total_t0)
              << std::endl;

    if(!scope_kfs.empty())
    {
        std::vector<KeyFrame*> sorted_scope = scope_kfs;
        std::sort(sorted_scope.begin(), sorted_scope.end(),
                  [](KeyFrame* a, KeyFrame* b){ return a && b ? a->mnId < b->mnId : a < b; });

        std::vector<size_t> sample_indices;
        sample_indices.push_back(0);
        sample_indices.push_back(sorted_scope.size() / 2);
        sample_indices.push_back(sorted_scope.size() - 1);
        std::sort(sample_indices.begin(), sample_indices.end());
        sample_indices.erase(std::unique(sample_indices.begin(), sample_indices.end()), sample_indices.end());

        for(size_t idx : sample_indices)
        {
            KeyFrame* pKF = sorted_scope[idx];
            if(!pKF || access.Bad(pKF))
                continue;
            auto before_it = before_scope_poses.find(pKF);
            if(before_it == before_scope_poses.end())
                continue;

            const Sophus::SE3f T_before = before_it->second;
            const Sophus::SE3f T_after = access.Pose(pKF);
            const Sophus::SE3f T_delta = T_after * T_before.inverse();
            std::cout << "[TagSegmentBAPropagateSample]"
                      << " kf=" << pKF->mnId
                      << " frame=" << pKF->mnFrameId
                      << " sample_index=" << idx
                      << " trans_delta_m=" << T_delta.translation().norm()
                      << " rot_delta_deg=" << rotation_angle_deg(T_delta)
                      << std::endl;
        }
    }
}

std::vector<MapPoint*> CollectPureCurrentSideReferenceMapPoints(
    const std::vector<MapPoint*>& map_points,
    Map* pMap,
    const std::unordered_set<unsigned long>& propagated_kf_ids,
    const std::unordered_set<unsigned long>& protected_local_kf_ids,
    const unsigned long split_kf_id,
    const std::unordered_set<unsigned long>& already_corrected_mp_ids,
    size_t& skipped_cross_side,
    size_t& skipped_protected_local,
    size_t& skipped_missing_ref,
    size_t& skipped_already_corrected, const TagMapValues& access = {})
{
    std::vector<MapPoint*> result;
    result.reserve(map_points.size());
    std::unordered_set<unsigned long> seen_ids;
    seen_ids.reserve(map_points.size());

    skipped_cross_side = 0;
    skipped_protected_local = 0;
    skipped_missing_ref = 0;
    skipped_already_corrected = 0;

    for(MapPoint* pMP : map_points)
    {
        if(!pMP || access.Bad(pMP) || access.Owner(pMP) != pMap)
            continue;
        if(!seen_ids.insert(pMP->mnId).second)
            continue;
        if(already_corrected_mp_ids.find(pMP->mnId) != already_corrected_mp_ids.end())
        {
            ++skipped_already_corrected;
            continue;
        }

        KeyFrame* pRefKF = access.Reference(pMP);
        if(!pRefKF || access.Bad(pRefKF) || access.Owner(pRefKF) != pMap)
        {
            ++skipped_missing_ref;
            continue;
        }
        if(pRefKF->mnId <= split_kf_id)
        {
            ++skipped_missing_ref;
            continue;
        }
        if(propagated_kf_ids.find(pRefKF->mnId) == propagated_kf_ids.end())
        {
            ++skipped_missing_ref;
            continue;
        }

        bool has_old_side_obs = false;
        bool touches_protected_local = false;
        const std::map<KeyFrame*, std::tuple<int,int>> observations = access.PointObservations(pMP);
        for(const auto& obs_pair : observations)
        {
            KeyFrame* pObsKF = obs_pair.first;
            if(!pObsKF || access.Bad(pObsKF) || access.Owner(pObsKF) != pMap)
                continue;
            if(pObsKF->mnId <= split_kf_id)
            {
                has_old_side_obs = true;
                break;
            }
            if(protected_local_kf_ids.find(pObsKF->mnId) != protected_local_kf_ids.end())
                touches_protected_local = true;
        }

        if(has_old_side_obs)
        {
            ++skipped_cross_side;
            continue;
        }
        if(touches_protected_local)
        {
            ++skipped_protected_local;
            continue;
        }

        result.push_back(pMP);
    }

    return result;
}

void ApplyReferenceKeyFrameMapPointCorrection(
    Map* pMap,
    KeyFrame* pAnchorKF,
    const std::vector<MapPoint*>& map_points,
    const std::map<KeyFrame*, Sophus::SE3f>& before_scope_poses,
    std::unordered_set<unsigned long>& corrected_mp_ids,
    TagSegmentOptimizer::Result& result, const TagMapValues& access = {})
{
    if(!pMap || !pAnchorKF || access.Bad(pAnchorKF) || map_points.empty())
        return;

    int corrected_count = 0;
    int skipped_missing_ref_pose = 0;

    {
        auto map_lock=access.WriteLock(pMap);

        for(MapPoint* pMP : map_points)
        {
            if(!pMP || access.Bad(pMP) || access.Owner(pMP) != pMap)
                continue;
            if(!corrected_mp_ids.insert(pMP->mnId).second)
                continue;

            KeyFrame* pRefKF = access.Reference(pMP);
            if(!pRefKF || access.Bad(pRefKF) || access.Owner(pRefKF) != pMap)
            {
                corrected_mp_ids.erase(pMP->mnId);
                ++skipped_missing_ref_pose;
                continue;
            }

            auto before_it = before_scope_poses.find(pRefKF);
            if(before_it == before_scope_poses.end())
            {
                corrected_mp_ids.erase(pMP->mnId);
                ++skipped_missing_ref_pose;
                continue;
            }

            const Eigen::Vector3f Xc = before_it->second * access.Position(pMP);
            access.SetPosition(pMP, access.InversePose(pRefKF) * Xc);
            access.SetOwner(pMP, pAnchorKF->mnId, pRefKF->mnId);
            pMP->UpdateNormalAndDepth(access);
            ++result.corrected_mps;
            ++corrected_count;
            RecordCorrectedMapPointId(result, pMP->mnId);
        }
    }

    std::cout << "[TagSegmentBARefMPPropagate] execute=1"
              << " anchor_kf=" << pAnchorKF->mnId
              << " candidates=" << map_points.size()
              << " corrected_mps=" << corrected_count
              << " skipped_missing_ref_pose=" << skipped_missing_ref_pose
              << std::endl;
}

std::vector<KeyFrame*> FilterValidKeyFrames(const std::vector<KeyFrame*>& keyframes, Map* pMap, const TagMapValues& access = {})
{
    std::vector<KeyFrame*> valid;
    valid.reserve(keyframes.size());
    for(KeyFrame* pKF : keyframes)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            continue;
        valid.push_back(pKF);
    }
    return valid;
}

void LogStagePoseDiagnostics(const char* stage,
                             const std::vector<KeyFrame*>& keyframes,
                             const std::map<KeyFrame*, Sophus::SE3f>& before_scope_poses,
                             KeyFrame* pAnchorKF, const TagMapValues& access = {})
{
    if(!stage || !pAnchorKF)
        return;

    auto rotation_angle_deg = [](const Sophus::SE3f& T) -> float
    {
        const float trace = T.rotationMatrix().trace();
        const float cos_theta = std::max(-1.0f, std::min(1.0f, 0.5f * (trace - 1.0f)));
        return std::acos(cos_theta) * 180.0f / static_cast<float>(M_PI);
    };

    for(KeyFrame* pKF : keyframes)
    {
        if(!pKF || access.Bad(pKF))
            continue;

        const Sophus::SE3f T_after = access.Pose(pKF);
        const Sophus::SE3f T_before =
            access.PreviousPose(pKF).matrix3x4().allFinite() ? access.PreviousPose(pKF) : T_after;
        const Sophus::SE3f T_delta = T_after * T_before.inverse();

        float scope_before_delta_m = -1.0f;
        float scope_before_delta_rot_deg = -1.0f;
        auto before_it = before_scope_poses.find(pKF);
        if(before_it != before_scope_poses.end())
        {
            const Sophus::SE3f T_scope_delta = T_after * before_it->second.inverse();
            scope_before_delta_m = T_scope_delta.translation().norm();
            scope_before_delta_rot_deg = rotation_angle_deg(T_scope_delta);
        }

        const Sophus::SE3f T_anchor_rel = T_after * access.InversePose(pAnchorKF);
        std::cout << "[TagSegmentPoseStage]"
                  << " stage=" << stage
                  << " kf=" << pKF->mnId
                  << " frame=" << pKF->mnFrameId
                  << " has_bef_gba=" << (access.PreviousPose(pKF).matrix3x4().allFinite() ? 1 : 0)
                  << " bef_gba_delta_m=" << T_delta.translation().norm()
                  << " bef_gba_delta_rot_deg=" << rotation_angle_deg(T_delta)
                  << " scope_before_delta_m=" << scope_before_delta_m
                  << " scope_before_delta_rot_deg=" << scope_before_delta_rot_deg
                  << " rel_anchor_m=" << T_anchor_rel.translation().norm()
                  << " rel_anchor_rot_deg=" << rotation_angle_deg(T_anchor_rel)
                  << std::endl;
    }
}

int EnforcePostCurrentTailContinuityInOptimizerOutput(
    const TagSegmentOptimizer::Input& input,
    Optimizer::TagLocalWindowOptimizationResult& optimization)
{
    if(!input.current_observation_span.IsValid() ||
       input.first_anchor_last_kf == 0 ||
       input.scale_tagworld_from_s <= 1e-9)
    {
        return 0;
    }

    auto find_kf_by_id = [&](const unsigned long id) -> KeyFrame*
    {
        for(KeyFrame* pKF : input.adjust_kfs)
            if(pKF && !pKF->isBad() && pKF->mnId == id)
                return pKF;
        for(KeyFrame* pKF : input.fixed_kfs)
            if(pKF && !pKF->isBad() && pKF->mnId == id)
                return pKF;
        for(KeyFrame* pKF : input.window_kfs)
            if(pKF && !pKF->isBad() && pKF->mnId == id)
                return pKF;
        return nullptr;
    };

    KeyFrame* pLeftKF = find_kf_by_id(input.first_anchor_last_kf);
    KeyFrame* pRightKF = find_kf_by_id(input.current_observation_span.end_kf_id);
    if(!pLeftKF || !pRightKF)
    {
        std::cout << "[TagSegmentPostTailContinuityOutput] execute=0"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " reason=missing_anchor_kf"
                  << " left_anchor_kf=" << input.first_anchor_last_kf
                  << " right_anchor_kf="
                  << input.current_observation_span.end_kf_id
                  << std::endl;
        return 0;
    }

    auto right_after_it =
        optimization.optimized_keyframe_poses.find(pRightKF->mnId);
    if(right_after_it == optimization.optimized_keyframe_poses.end())
    {
        std::cout << "[TagSegmentPostTailContinuityOutput] execute=0"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " reason=missing_optimized_right_anchor"
                  << " right_anchor_kf=" << pRightKF->mnId
                  << std::endl;
        return 0;
    }

    const g2o::SE3Quat left_before = ConvertTcwSlamToTagWorldQuat(
        pLeftKF->GetPose(),
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s);
    const g2o::SE3Quat left_after = ResolveTagWorldPose(
        pLeftKF,
        input.fixed_pose_overrides_tagworld,
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s);
    const g2o::SE3Quat right_before = ConvertTcwSlamToTagWorldQuat(
        pRightKF->GetPose(),
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s);
    const g2o::SE3Quat right_after = right_after_it->second;

    const Eigen::Vector3d C_left_before = left_before.inverse().translation();
    const Eigen::Vector3d C_left_after = left_after.inverse().translation();
    const Eigen::Vector3d C_right_before = right_before.inverse().translation();
    const Eigen::Vector3d C_right_after = right_after.inverse().translation();
    const Eigen::Vector2d active_delta(
        C_right_before.x() - C_left_before.x(),
        C_right_before.y() - C_left_before.y());
    const Eigen::Vector2d corrected_delta(
        C_right_after.x() - C_left_after.x(),
        C_right_after.y() - C_left_after.y());
    const double active_norm = active_delta.norm();
    const double corrected_norm = corrected_delta.norm();
    if(active_norm <= 1e-9 || corrected_norm <= 1e-9 ||
       !std::isfinite(active_norm) || !std::isfinite(corrected_norm))
    {
        std::cout << "[TagSegmentPostTailContinuityOutput] execute=0"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " reason=degenerate_anchor_span"
                  << " active_span_m=" << active_norm
                  << " corrected_span_m=" << corrected_norm
                  << std::endl;
        return 0;
    }

    const double local_scale = corrected_norm / active_norm;
    const double c = std::max(-1.0, std::min(1.0,
        active_delta.dot(corrected_delta) / (active_norm * corrected_norm)));
    const double s =
        (active_delta.x() * corrected_delta.y() -
         active_delta.y() * corrected_delta.x()) /
        (active_norm * corrected_norm);
    Eigen::Matrix2d R2;
    R2 << c, -s,
          s,  c;
    Eigen::Matrix3d R_world_delta = Eigen::Matrix3d::Identity();
    R_world_delta(0, 0) = R2(0, 0);
    R_world_delta(0, 1) = R2(0, 1);
    R_world_delta(1, 0) = R2(1, 0);
    R_world_delta(1, 1) = R2(1, 1);

    int enforced_tail_kfs = 0;
    double max_optimizer_anchor_delta_m = 0.0;
    double max_enforced_anchor_delta_m = 0.0;
    for(KeyFrame* pKF : input.adjust_kfs)
    {
        if(!pKF || pKF->isBad() ||
           pKF->mnId <= input.current_observation_span.end_kf_id)
        {
            continue;
        }

        auto pose_it = optimization.optimized_keyframe_poses.find(pKF->mnId);
        if(pose_it == optimization.optimized_keyframe_poses.end())
            continue;

        const g2o::SE3Quat before_pose = ConvertTcwSlamToTagWorldQuat(
            pKF->GetPose(),
            input.R_tagworld_from_s,
            input.t_tagworld_from_s,
            input.scale_tagworld_from_s);
        const g2o::SE3Quat optimizer_pose = pose_it->second;
        const Eigen::Vector3d C_before = before_pose.inverse().translation();
        const Eigen::Vector3d C_optimizer =
            optimizer_pose.inverse().translation();
        const Eigen::Vector3d tail_delta_before =
            C_before - C_right_before;

        Eigen::Vector3d C_enforced = C_right_after;
        const Eigen::Vector2d tail_delta_xy(
            tail_delta_before.x(), tail_delta_before.y());
        const Eigen::Vector2d tail_delta_after_xy =
            local_scale * R2 * tail_delta_xy;
        C_enforced.x() += tail_delta_after_xy.x();
        C_enforced.y() += tail_delta_after_xy.y();
        C_enforced.z() += tail_delta_before.z();

        const Eigen::Matrix3d R_before =
            before_pose.rotation().toRotationMatrix();
        const Eigen::Matrix3d R_enforced =
            input.use_rotation_in_transfer ?
                R_before * R_world_delta.transpose() :
                R_before;
        pose_it->second = BuildTagWorldPose(R_enforced, C_enforced);

        const double optimizer_anchor_delta_m =
            (C_optimizer - C_right_after).norm();
        const double enforced_anchor_delta_m =
            (C_enforced - C_right_after).norm();
        max_optimizer_anchor_delta_m =
            std::max(max_optimizer_anchor_delta_m, optimizer_anchor_delta_m);
        max_enforced_anchor_delta_m =
            std::max(max_enforced_anchor_delta_m, enforced_anchor_delta_m);
        ++enforced_tail_kfs;

        std::cout << "[TagSegmentPostTailContinuityOutputAudit]"
                  << " execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " kf=" << pKF->mnId
                  << " frame=" << pKF->mnFrameId
                  << " right_anchor_kf=" << pRightKF->mnId
                  << " before_tail_delta_m=" << tail_delta_before.norm()
                  << " optimizer_anchor_delta_m=" << optimizer_anchor_delta_m
                  << " enforced_anchor_delta_m=" << enforced_anchor_delta_m
                  << " local_scale=" << local_scale
                  << " local_yaw_delta_deg="
                  << std::atan2(s, c) * 180.0 / M_PI
                  << " reason=overwrite_unobserved_tail_in_transaction_output"
                  << std::endl;
    }

    std::cout << "[TagSegmentPostTailContinuityOutput] execute="
              << (enforced_tail_kfs > 0 ? 1 : 0)
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " right_anchor_kf=" << pRightKF->mnId
              << " enforced_tail_kfs=" << enforced_tail_kfs
              << " max_optimizer_anchor_delta_m="
              << max_optimizer_anchor_delta_m
              << " max_enforced_anchor_delta_m="
              << max_enforced_anchor_delta_m
              << " reason=post_current_tail_is_handoff_output_not_free_optimizer_state"
              << std::endl;
    return enforced_tail_kfs;
}

void LogRangingBoundaryRotations(
    const TagSegmentOptimizer::Input& input,
    const TagKeyframePoseMap& after_poses,
    const char* stage)
{
    if(!input.current_observation_span.IsValid() || after_poses.empty())
        return;

    std::map<unsigned long, KeyFrame*> ordered_kfs;
    auto collect = [&](const std::vector<KeyFrame*>& kfs)
    {
        for(KeyFrame* pKF : kfs)
            if(pKF && !pKF->isBad())
                ordered_kfs[pKF->mnId] = pKF;
    };
    collect(input.window_kfs);
    collect(input.fixed_kfs);
    collect(input.adjust_kfs);

    auto emit = [&](KeyFrame* from, KeyFrame* to, const char* side)
    {
        const auto has_after_pose = [&](KeyFrame* pKF)
        {
            return after_poses.count(pKF->mnId) != 0 ||
                std::find(input.fixed_kfs.begin(), input.fixed_kfs.end(), pKF) !=
                    input.fixed_kfs.end();
        };
        if(!has_after_pose(from) || !has_after_pose(to))
            return;
        auto pose_after = [&](KeyFrame* pKF) -> g2o::SE3Quat
        {
            const auto it = after_poses.find(pKF->mnId);
            if(it != after_poses.end())
                return it->second;
            return ResolveTagWorldPose(pKF, input.fixed_pose_overrides_tagworld,
                                       input.R_tagworld_from_s,
                                       input.t_tagworld_from_s,
                                       input.scale_tagworld_from_s);
        };
        const g2o::SE3Quat from_before = ConvertTcwSlamToTagWorldQuat(
            from->GetPose(), input.R_tagworld_from_s,
            input.t_tagworld_from_s, input.scale_tagworld_from_s);
        const g2o::SE3Quat to_before = ConvertTcwSlamToTagWorldQuat(
            to->GetPose(), input.R_tagworld_from_s,
            input.t_tagworld_from_s, input.scale_tagworld_from_s);
        const Eigen::Matrix3d relative_before =
            from_before.rotation().toRotationMatrix() *
            to_before.rotation().toRotationMatrix().transpose();
        const Eigen::Matrix3d relative_after =
            pose_after(from).rotation().toRotationMatrix() *
            pose_after(to).rotation().toRotationMatrix().transpose();
        std::cout << "[TagRangingBoundaryAudit] execute=1"
                  << " stage=" << stage
                  << " side=" << side
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " from_kf=" << from->mnId
                  << " to_kf=" << to->mnId
                  << " relative_rotation_change_deg="
                  << RotationDeltaDeg(relative_before, relative_after)
                  << std::endl;
    };

    const auto start_it = ordered_kfs.find(input.current_observation_span.start_kf_id);
    if(start_it != ordered_kfs.end() && start_it != ordered_kfs.begin())
        emit(std::prev(start_it)->second, start_it->second, "left");
    const auto end_it = ordered_kfs.find(input.current_observation_span.end_kf_id);
    if(end_it != ordered_kfs.end() && std::next(end_it) != ordered_kfs.end())
        emit(end_it->second, std::next(end_it)->second, "right");
}

#include "WindowSim3Integration.inc"
} // namespace

void TagVisualBundleAdjustment::ReprojectionAudit::Capture(
    Map* map,const TagSegmentOptimizer::Result& result,const TagMapValues& access)
{
    // This is still the stopped writer. Resolve each distinct point against
    // the staged poses, replacements and slots before any live object can move.
    std::unordered_map<MapPoint*,std::optional<Eigen::Vector3f>> positions;
    positions.reserve(access.Pending()->points.size());
    views.reserve(result.corrected_poses.size());
    for(auto* kf:access.KeyFrames(map)) {
        if(!kf || access.Bad(kf) || !result.non_corrected_poses.count(kf->mnId)
           || !result.corrected_poses.count(kf->mnId))continue;
        const auto slots=access.Slots(kf);
        views.push_back({access.Pose(kf),kf->mpCamera,{}});
        auto& samples=views.back().samples;
        for(size_t k=0;k<slots.size() && k<kf->mvKeysUn.size();++k) {
            auto* point=slots[k];
            if(!point)continue;
            const auto [it,first]=positions.try_emplace(point);
            if(first && !access.Bad(point))it->second=access.Position(point);
            if(it->second)samples.push_back({*it->second,kf->mvKeysUn[k].pt});
        }
    }
}

void TagVisualBundleAdjustment::ReprojectionAudit::Report(uint64_t plan_id,const char* phase) const
{
    const auto start=std::chrono::steady_clock::now();
    TrialPixelErrors errors;
    for(const auto& v:views)
        for(const auto& p:v.samples)errors.Add(v.pose,v.model,p.world,p.pixel);
    errors.Print(plan_id,capture_s,phase,
        std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count(),
        SecondsSince(start));
}

bool JointCornerJob::Solve(bool* stop)
{
    using namespace WindowSim3Trial;
    const auto& problem=graph;
    const auto plan_id=plan.plan_id;
    const auto left=problem.span.left_end, right=problem.span.right_end;
    Solution primary;
    std::ostringstream details;
    std::ofstream corrections(plan.trial_audit_directory+"/corrections.csv",std::ios::app);
    if(!corrections) throw std::runtime_error("Cannot write corner solve audit");
    if(seed=="range_only" || seed=="range_shared_init") {
        TagCornerRange::FixedWindow fitted;
        if(seed=="range_shared_init") {
            const auto combined=TagSharedRotation::SolveWindow(problem,stop,details);
            fitted=combined.fitted;
            if(fitted.accepted)Dump(combined.prepared,plan.trial_audit_directory+"/shared_prepared_"+std::to_string(plan_id)+".txt");
            std::cout<<details.str();
        } else fitted=TagCornerRange::SolveFixedWindow(problem,stop);
        std::cout<<std::setprecision(17)<<"[FixedRotationWindowFit] plan="<<plan_id
            <<" first_tag="<<plan.first_tag<<" current_tag="<<plan.current_tag
            <<" accepted="<<fitted.accepted<<" raw_stop="<<StopReasonName(fitted.raw.audit.reason)
            <<" seed_stop="<<StopReasonName(fitted.selected.audit.reason)
            <<" raw_gradient="<<fitted.raw.audit.normalized_gradient
            <<" seed_gradient="<<fitted.selected.audit.normalized_gradient
            <<" seed_difference_m="<<fitted.seed_difference_m
            <<" solve_s="<<fitted.raw.elapsed_s+fitted.selected.elapsed_s
            <<" boundary_rotation_source="<<(seed=="range_shared_init" ? "four_corner_position_then_common_rotation" : "visual_and_existing_baseline_transform")<<std::endl;
        if(!fitted.accepted)return false;
        Dump(problem,plan.trial_audit_directory+"/range_accepted_"+std::to_string(plan_id)+".txt");
        AppendSolverAudit(plan.trial_audit_directory,plan_id,0,0,fitted.raw);
        AppendSolverAudit(plan.trial_audit_directory,plan_id,0,1,fitted.selected);
        primary=fitted.selected;
        corrections<<std::setprecision(17)<<plan_id<<",0,"<<plan.sim3_variant<<','<<plan.first_tag<<','<<plan.current_tag
            <<','<<primary.initial_cost<<','<<primary.final_cost<<','<<primary.iterations<<','<<primary.elapsed_s
            <<','<<fitted.raw.elapsed_s<<','<<fitted.seed_difference_m<<"\n";
    } else {
    const Problem interval=Joint::Interval(problem);
    const std::string capture=plan.trial_audit_directory+"/joint_"+std::to_string(left)+"_"+std::to_string(right)+".txt";
    if(!std::ifstream(capture).good()) Dump(problem,capture);
    const auto fitted=Joint::Optimize(interval,seed=="multiview",
                                       max_error_px,min_inlier_ratio,stop,pitch_noise_radius_px,world_up);
    details << std::setprecision(17) << "[JointWindowFit] plan=" << plan_id
        << " first_tag=" << plan.first_tag << " current_tag=" << plan.current_tag
        << " seed=" << seed << " left_kf=" << left << " right_kf=" << right
        << " native_motion_edges=" << problem.links.size() << " active_motion_edges=" << interval.links.size()
        << " attached_motion_edges=" << std::count_if(interval.links.begin(),interval.links.end(),[](const auto& edge){return bool(edge.attached);})
        << " accepted=" << fitted.accepted << " reason=" << fitted.reason
        << " seed_difference_m=" << fitted.seed_difference_m
        << " pitch_model=" << fitted.pitch_decision << " pitch_radius_px=" << pitch_noise_radius_px
        << " pitch_held_px=" << fitted.held_px << " pitch_free_px=" << fitted.free_px
        << " pitch_gap_px=" << fitted.separation_px
        << " solve_s=" << fitted.selected.elapsed_s+fitted.audit_start.elapsed_s+fitted.other_solve_s
        << " selected_iterations=" << fitted.selected.iterations
        << " gradient=" << fitted.selected.audit.normalized_gradient
        << " audit_gradient=" << fitted.audit_start.audit.normalized_gradient;
    for(int side=0;side<2;++side) {
        const char* name=side==0 ? " left_" : " right_";
        const auto& a=fitted.final[side]; const auto& initial=fitted.initial[side];
        const auto& q=fitted.triangulation[side];
        details<<name<<"views="<<initial.views<<name<<"initial_px="<<initial.rmse
                 <<name<<"final_px="<<a.rmse<<name<<"inliers="<<a.inliers
                 <<name<<"edge_ratio="<<a.edge_ratio<<name<<"min_depth="<<a.min_depth
                 <<name<<"triangulation_px="<<q.image_rmse<<name<<"square_fit_m="<<q.fit_m
                 <<name<<"ray_angle_deg="<<q.min_ray_angle_deg<<name<<"board_scale="<<q.visual_to_survey_scale;
    }
    std::cout << details.str() << std::endl;
    if(stop && *stop) return false;
    if(!fitted.accepted) return false;
    Dump(problem,plan.trial_audit_directory+"/joint_accepted_"+std::to_string(plan_id)+".txt");
    AppendSolverAudit(plan.trial_audit_directory,plan_id,0,0,fitted.audit_start);
    AppendSolverAudit(plan.trial_audit_directory,plan_id,0,1,fitted.selected);
    primary=fitted.selected;
    primary.poses=Joint::Publication(problem,fitted.selected);
    corrections << std::setprecision(17)<<plan_id<<",0,"<<plan.sim3_variant<<','<<plan.first_tag<<','<<plan.current_tag
                <<','<<primary.initial_cost<<','<<primary.final_cost<<','<<primary.iterations<<','<<primary.elapsed_s
                <<','<<fitted.audit_start.elapsed_s<<','<<fitted.seed_difference_m<<"\n";
    }
    std::ofstream poses(plan.trial_audit_directory+"/correction_poses.csv",std::ios::app);
    std::ofstream snapshots(plan.trial_audit_directory+"/window_pose_snapshots.csv",std::ios::app);
    if(!poses || !snapshots) throw std::runtime_error("Cannot write solved corner poses");
    poses << std::setprecision(17);
    snapshots << std::setprecision(17);
    for(const auto& node:problem.nodes) {
        const auto& sim=primary.poses.at(node.id);
        const auto pose=Rigid(sim);
        plan.optimization.optimized_keyframe_poses.emplace(node.id,pose);
        plan.optimized_scene_scales.emplace(node.id,1/sim.scale());
        poses << plan_id << ',' << node.id << ',' << node.timestamp << ',' << node.middle
              << ',' << node.right << ',' << sim.scale();
        for(const auto& value:{Rigid(node.before),pose}) {
            const auto c=value.inverse().translation(); const auto q=value.rotation();
            poses << ',' << c.x() << ',' << c.y() << ',' << c.z() << ',' << q.x()
                  << ',' << q.y() << ',' << q.z() << ',' << q.w();
        }
        poses << '\n';
        const auto c=pose.inverse().translation(); const auto q=pose.rotation();
        snapshots << plan_id << ',' << plan.sim3_variant << ",candidate," << node.id << ','
                  << frame_ids.at(node.id) << ',' << node.timestamp << ',' << node.middle << ','
                  << node.right << ',' << c.x() << ',' << c.y() << ',' << c.z() << ','
                  << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    }
    return true;
}

bool TagSegmentOptimizer::CheckJointSnapshot(TagSegmentTransactionPlan& plan, Map* map, bool extend)
{
    using namespace WindowSim3Trial;
    auto stale=[&](const char* reason, unsigned long kf=0) {
        std::cout << "[TagWorkerStale] plan=" << plan.plan_id << " reason=" << reason
                  << " kf=" << kf << std::endl;
        return false;
    };
    if(!map || map->GetId()!=plan.map_id || map->GetLastBigChangeIdx()!=plan.worker_big_change)
        return stale("map_epoch");
    std::map<unsigned long,KeyFrame*> live;
    for(KeyFrame* kf:map->GetAllKeyFrames())
        if(kf && !kf->isBad() && kf->GetMap()==map) live.emplace(kf->mnId,kf);
    // The numerical task owns captured motion measurements and estimates.
    // Accepted fixed history and input identities remain live preconditions.
    if(plan.worker_source_poses.empty()) return stale("empty_numerical_problem");
    size_t variable_updates=0;
    for(const auto& [id,pose]:plan.worker_source_poses) {
        const auto found=live.find(id);
        if(found==live.end()) return stale("source_kf_removed",id);
        const auto current=found->second->GetPose();
        // Compare the stored pose representation without recomputing rotation
        // matrices. Exact comparisons of separately evaluated Eigen matrix
        // expressions can reject identical quaternion/translation inputs.
        const auto fixed=plan.worker_fixed_poses.find(id);
        if(fixed!=plan.worker_fixed_poses.end() &&
           !(current.params().array()==fixed->second.params().array()).all())
            return stale("fixed_boundary_changed",id);
        variable_updates+=!(current.params().array()==pose.params().array()).all();
    }
    std::set<std::pair<unsigned long,unsigned long>> edges;
    for(auto it=plan.worker_source_poses.begin();it!=plan.worker_source_poses.end();++it) {
        if(it!=plan.worker_source_poses.begin()) edges.emplace(std::prev(it)->first,it->first);
        for(auto* other:live.at(it->first)->GetCovisiblesByWeight(100))
            if(other && !other->isBad() && other->mnId!=it->first && plan.worker_source_poses.count(other->mnId))
                edges.insert(std::minmax(it->first,other->mnId));
    }
    for(const auto& edge:plan.worker_source_edges)
        if(!edges.count(edge)) return stale("source_edge_removed",edge.first);
    if(!extend) return true;
    const auto last=plan.worker_source_poses.rbegin()->first;
    std::map<unsigned long,Sophus::SE3f> current;
    for(auto it=live.lower_bound(last);it!=live.end();++it)
        current.emplace(it->first,it->second->GetPose());
    if(!PropagateJointTail(plan,current))return stale("missing_tail_reference",last);
    std::cout << "[TagWorkerTail] plan=" << plan.plan_id << " snapshot_last_kf=" << last
              << " new_kfs=" << current.size()-1 << " variable_estimates_updated=" << variable_updates
              << " publication_reference=" << last << std::endl;
    return true;
}

bool TagSegmentOptimizer::PropagateJointTail(TagSegmentTransactionPlan& plan,
                                             const std::map<unsigned long,Sophus::SE3f>& current)
{
    using namespace WindowSim3Trial;
    if(plan.worker_source_poses.empty())return false;
    const auto last=plan.worker_source_poses.rbegin()->first;
    if(!current.count(last))return false;
    auto before=[&](const Sophus::SE3f& pose) {
        return Pose(ConvertTcwSlamToTagWorldQuat(pose,plan.R_tagworld_from_s,
                    plan.t_tagworld_from_s,plan.scale_tagworld_from_s));
    };
    // CorrectLoop: compose the old relative pose with the corrected reference
    // Sim3. Only the captured solver targets survive a new read of the map.
    auto& poses=plan.optimization.optimized_keyframe_poses;
    auto& scales=plan.optimized_scene_scales;
    const auto corrected_ref=Pose(poses.at(last),1/scales.at(last));
    const auto old_ref_inverse=before(current.at(last)).inverse();
    poses.erase(poses.upper_bound(last),poses.end());
    scales.erase(scales.upper_bound(last),scales.end());
    for(auto* ids:{&plan.adjust_kf_ids,&plan.window_kf_ids})
        ids->erase(std::remove_if(ids->begin(),ids->end(),
                   [last](unsigned long id){return id>last;}),ids->end());
    for(auto it=current.upper_bound(last);it!=current.end();++it) {
        const auto relative=before(it->second)*old_ref_inverse;
        const auto corrected=relative*corrected_ref;
        poses.emplace(it->first,Rigid(corrected));
        scales.emplace(it->first,1/corrected.scale());
        plan.adjust_kf_ids.push_back(it->first);
        plan.window_kf_ids.push_back(it->first);
    }
    return true;
}

bool TagSegmentOptimizer::CancelSim3Plan(uint64_t plan_id, const char* stage,
                                       const std::string& audit_directory,
                                       TagSegmentTransactionPlan& plan, Result& result)
{
    // A cancelled candidate must never survive to the map-write transaction.
    plan = TagSegmentTransactionPlan();
    result = Result();
    result.build_outcome = BuildOutcome::Cancelled;
    result.cancellation_stage = stage;
    if(!audit_directory.empty())
    {
        std::ofstream audit(audit_directory + "/cancellations.csv", std::ios::app);
        if(!audit) throw std::runtime_error("Cannot open Sim3 cancellation audit");
        if(audit.tellp() == 0)
            audit << "plan_id,stage,reason,map_update_applied,queued\n";
        audit << plan_id << ',' << stage << ",external_stop,0,0\n";
        audit.flush();
        if(!audit) throw std::runtime_error("Cannot write Sim3 cancellation audit");
    }
    std::cout << "[Sim3WindowCancelled] plan_id=" << plan_id
              << " stage=" << stage << " reason=external_stop"
              << " map_update_applied=0 queued=0 pending_pair_preserved=1" << std::endl;
    return false;
}

bool TagSegmentOptimizer::BuildPlan(const Input& input,
                                    Map* pMap,
                                    bool* pbStopFlag,
                                    uint64_t plan_id,
                                    TagSegmentTransactionPlan& plan,
                                    Result& result, JointCornerJob* job)
{
    if((input.sim3_variant == 1 || input.sim3_variant == 3) && pbStopFlag && *pbStopFlag)
        return CancelSim3Plan(plan_id, "before_ranging", input.sim3_audit_directory, plan, result);
    if(input.adjust_kfs.empty() || input.observations.empty() ||
       input.scale_tagworld_from_s <= 1e-9)
    {
        std::cout << "[TagSegmentBA] skip"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " reason=empty_inputs"
                  << " fixed=" << input.fixed_kfs.size()
                  << " adjust=" << input.adjust_kfs.size()
                  << " observations=" << input.observations.size()
                  << std::endl;
        return false;
    }

    TagKeyframePoseMap initial_pose_overrides_tagworld;
    std::set<unsigned long> measured_current_kfs;
    double unchanged_post_scene_scale=std::numeric_limits<double>::quiet_NaN();
    TagKeyframePoseMap sim3_before;
    if(input.sim3_variant || !input.sim3_audit_directory.empty())
        for(const auto& group:{input.window_kfs,input.adjust_kfs,input.fixed_kfs})
            for(KeyFrame* kf:group) if(kf && !kf->isBad())
                sim3_before[kf->mnId]=ConvertTcwSlamToTagWorldQuat(kf->GetPose(),
                    input.R_tagworld_from_s,input.t_tagworld_from_s,input.scale_tagworld_from_s);
    const bool is_pair_transfer_case =
        input.first_tag >= 0 &&
        input.current_tag >= 0 &&
        input.first_tag != input.current_tag;
    const bool used_tag_span_relation_transfer =
        BuildTransferredTagSpanRelationOverrides(
            input, pbStopFlag, initial_pose_overrides_tagworld,
            &unchanged_post_scene_scale,
            input.sim3_variant == 1 ? &measured_current_kfs : nullptr);
    const bool used_rigid_span_bootstrap =
        (is_pair_transfer_case || used_tag_span_relation_transfer) ? false :
        BuildRigidCurrentSpanBootstrapOverrides(
            input, pbStopFlag, initial_pose_overrides_tagworld);
    if(is_pair_transfer_case && !used_tag_span_relation_transfer)
    {
        std::cout << "[TagSpanRelationTransfer] execute=0"
                  << " reason=pair_transfer_required_no_fallback"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << std::endl;
    }

    if((input.sim3_variant == 1 || input.sim3_variant == 3) && pbStopFlag && *pbStopFlag)
        return CancelSim3Plan(plan_id, "after_ranging", input.sim3_audit_directory, plan, result);
    if(input.sim3_variant!=0)
        return BuildSim3TrialPlan(input,pMap,pbStopFlag,plan_id,
                                  initial_pose_overrides_tagworld,sim3_before,plan,result,
                                  unchanged_post_scene_scale, measured_current_kfs, job);

    LogTagWindowPoseSnapshot(input,plan_id,"before",sim3_before);
    LogTagWindowPoseSnapshot(input,plan_id,"geometric",initial_pose_overrides_tagworld,true);

    const std::vector<TagLocalWindowLoopEdgeConstraint>
        loop_edge_constraints =
            BuildTagLoopEdgeRelativeConstraints(input, pMap, plan_id);

    const auto trial_legacy_optimization_start=std::chrono::steady_clock::now();
    bool ok = Optimizer::OptimizeTagLocalPoseWindow(
        input.adjust_kfs,
        input.fixed_kfs,
        input.observations,
        input.R_tagworld_from_s,
        input.t_tagworld_from_s,
        input.scale_tagworld_from_s,
        initial_pose_overrides_tagworld,
        input.fixed_pose_overrides_tagworld,
        input.adjust_pose_prior_weights,
        loop_edge_constraints,
        pbStopFlag,
        result.optimization,
        20,
        std::sqrt(5.991),
        5.991,
        10000.0,
        input.height_prior_enabled,
        input.camera_minus_tag_height_m,
        input.height_prior_sigma_m,
        input.height_prior_axis_tagworld,
        !input.use_corner_observations_in_ba);
    if(!input.sim3_audit_directory.empty())
        std::cout << "[TrialLegacyOptimization] plan_id=" << plan_id
                  << " elapsed_s=" << SecondsSince(trial_legacy_optimization_start) << std::endl;
    LogRangingBoundaryRotations(input, initial_pose_overrides_tagworld, "seed");
    LogRangingBoundaryRotations(input, result.optimization.optimized_keyframe_poses,
                               "optimized_before_tail");
    const int enforced_post_current_tail_kfs =
        used_tag_span_relation_transfer ?
            EnforcePostCurrentTailContinuityInOptimizerOutput(
                input, result.optimization) :
            0;
    LogRangingBoundaryRotations(input, result.optimization.optimized_keyframe_poses,
                               "final_after_tail");
    LogTagWindowPoseSnapshot(input,plan_id,"candidate",result.optimization.optimized_keyframe_poses);
    const bool optimizer_ok = ok;
    const bool hard_anchor_pair_commit =
        is_pair_transfer_case &&
        used_tag_span_relation_transfer &&
        !initial_pose_overrides_tagworld.empty();
    size_t hard_anchor_seed_adjust_kfs = 0;
    size_t hard_anchor_seed_missing_adjust_kfs = 0;
    if(hard_anchor_pair_commit)
    {
        for(KeyFrame* pKF : input.adjust_kfs)
        {
            if(!pKF || pKF->isBad())
                continue;
            ++hard_anchor_seed_adjust_kfs;
            if(initial_pose_overrides_tagworld.find(pKF->mnId) ==
               initial_pose_overrides_tagworld.end())
                ++hard_anchor_seed_missing_adjust_kfs;
        }
    }

    size_t hard_anchor_missing_optimizer_seed_poses = 0;
    const bool hard_anchor_relation_seed_transaction_commit = false;
    bool hard_anchor_stop_requested = false;
    if(hard_anchor_pair_commit)
    {
        const size_t optimizer_pose_count =
            result.optimization.optimized_keyframe_poses.size();
        for(KeyFrame* pKF : input.adjust_kfs)
        {
            if(!pKF || pKF->isBad())
                continue;
            auto override_it = initial_pose_overrides_tagworld.find(pKF->mnId);
            if(override_it == initial_pose_overrides_tagworld.end())
                continue;
            if(result.optimization.optimized_keyframe_poses.find(pKF->mnId) ==
               result.optimization.optimized_keyframe_poses.end())
                ++hard_anchor_missing_optimizer_seed_poses;
        }
        const bool optimizer_pose_complete =
            !result.optimization.optimized_keyframe_poses.empty() &&
            hard_anchor_missing_optimizer_seed_poses == 0;
        const bool relation_seed_complete =
            hard_anchor_seed_adjust_kfs > 0 &&
            hard_anchor_seed_missing_adjust_kfs == 0;
        const bool stop_requested = pbStopFlag && *pbStopFlag;
        hard_anchor_stop_requested = stop_requested;
        ok = !stop_requested && optimizer_pose_complete;
        std::cout << "[TagSegmentHardAnchorCommit]"
                  << " execute=" << (ok ? 1 : 0)
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " optimizer_ok=" << (optimizer_ok ? 1 : 0)
                  << " stop_requested=" << (stop_requested ? 1 : 0)
                  << " relation_transfer=1"
                  << " committed_optimizer_poses="
                  << (hard_anchor_relation_seed_transaction_commit ?
                          static_cast<size_t>(0) :
                          result.optimization.optimized_keyframe_poses.size())
                  << " optimizer_pose_count=" << optimizer_pose_count
                  << " committed_relation_seed_poses="
                  << (hard_anchor_relation_seed_transaction_commit ?
                          result.optimization.optimized_keyframe_poses.size() :
                          static_cast<size_t>(0))
                  << " missing_optimizer_seed_poses="
                  << hard_anchor_missing_optimizer_seed_poses
                  << " relation_seed_complete="
                  << (relation_seed_complete ? 1 : 0)
                  << " relation_seed_used_as_initial_only="
                  << (hard_anchor_relation_seed_transaction_commit ? 0 : 1)
                  << " relation_seed_used_as_transaction="
                  << (hard_anchor_relation_seed_transaction_commit ? 1 : 0)
                  << " enforced_post_current_tail_kfs="
                  << enforced_post_current_tail_kfs
                  << " seed_adjust_kfs=" << hard_anchor_seed_adjust_kfs
                  << " seed_missing_adjust_kfs="
                  << hard_anchor_seed_missing_adjust_kfs
                  << " reason="
                  << (ok ?
                          "optimizer_transaction_output_pending_endpoint_policy" :
                          "optimizer_output_required_relation_seed_initial_only")
                  << std::endl;
    }

    if(!result.optimization.optimized_keyframe_poses.empty())
    {
        LogPoseMapObservationResiduals(
            "optimizer_output_before_acceptance",
            input,
            result.optimization.optimized_keyframe_poses);
        LogTagRelativeSideAudit(
            "optimizer_output_before_acceptance",
            input,
            result.optimization.optimized_keyframe_poses);
    }

    result.ok = ok;

    if(!ok)
    {
        std::cout << "[TagSegmentBA] skip"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " first_kf=" << input.first_kf
                  << " current_kf=" << input.current_kf
                  << " reason=optimizer_failed"
                  << " fixed=" << input.fixed_kfs.size()
                  << " adjust=" << input.adjust_kfs.size()
                  << " observations=" << input.observations.size()
                  << " optimizer_edges=" << result.optimization.edges
                  << " acceptance_edges="
                  << result.optimization.acceptance_edges
                  << " tag_center_only_edges="
                  << result.optimization.tag_center_only_edges
                  << " relative_edges=" << result.optimization.relative_edges
                  << " loop_edge_relative_edges="
                  << result.optimization.loop_edge_relative_edges
                  << " height_prior_edges="
                  << result.optimization.height_prior_edges
                  << " initial_rmse_px="
                  << result.optimization.initial_rmse_px
                  << " acceptance_initial_rmse_px="
                  << result.optimization.acceptance_initial_rmse_px
                  << std::endl;
        return false;
    }

    result.required_inliers = std::max(
        8,
        static_cast<int>(std::ceil(
            input.min_inlier_ratio *
            static_cast<double>(result.optimization.acceptance_edges))));
    const bool enough_inliers =
        result.optimization.acceptance_inliers >= result.required_inliers;
    const bool good_final_rmse =
        result.optimization.acceptance_final_rmse_px <= input.max_final_rmse_px;
    const bool pixel_improved =
        result.optimization.acceptance_final_rmse_px <=
        result.optimization.acceptance_initial_rmse_px;
    const bool height_improved =
        result.optimization.height_prior_edges > 0 &&
        result.optimization.final_height_rmse_m + 1e-6 <
        result.optimization.initial_height_rmse_m;
    const bool improved = pixel_improved || height_improved;
    const bool shift_ok = result.optimization.max_center_shift_m <= input.max_center_shift_m;
    const bool rotation_ok =
        result.optimization.max_rotation_delta_deg <= input.max_rotation_delta_deg;
    const int low_risk_min_inliers =
        std::max(8, static_cast<int>(std::ceil(
            0.5 * static_cast<double>(result.optimization.acceptance_edges))));
    const bool low_risk_small_shift =
        result.optimization.max_center_shift_m <= 0.25;
    const bool low_risk_small_rotation =
        result.optimization.max_rotation_delta_deg <= 1.0;
    const bool low_risk_good_final_rmse =
        result.optimization.acceptance_final_rmse_px <=
        std::min(input.max_final_rmse_px, 3.0);
    const bool low_risk_acceptance =
        !enough_inliers &&
        result.optimization.acceptance_edges >= 12 &&
        result.optimization.acceptance_inliers >= low_risk_min_inliers &&
        low_risk_small_shift &&
        low_risk_small_rotation &&
        low_risk_good_final_rmse;
    const bool acceptance_gate_satisfied =
        improved &&
        (enough_inliers || low_risk_acceptance) &&
        good_final_rmse &&
        shift_ok &&
        rotation_ok;
    const int required_segment_inliers =
        std::max(8, static_cast<int>(std::ceil(
            input.min_inlier_ratio *
            static_cast<double>(result.optimization.edges))));
    const bool enough_segment_inliers =
        result.optimization.inliers >= required_segment_inliers;
    struct ResidualSummary
    {
        int count = 0;
        double mean_edge_sum = 0.0;
        double initial_rmse_sum = 0.0;
        double final_rmse_sum = 0.0;
        double centered_rmse_sum = 0.0;
        double edge_ratio_sum = 0.0;
        double max_final_rmse = 0.0;
    };
    std::map<int, ResidualSummary> residuals_by_tag;
    for(const auto& residual : result.optimization.observation_residuals)
    {
        ResidualSummary& summary = residuals_by_tag[residual.tag_id];
        ++summary.count;
        summary.mean_edge_sum += residual.mean_edge_px;
        summary.initial_rmse_sum += residual.initial_identity_rmse_px;
        summary.final_rmse_sum += residual.final_identity_rmse_px;
        summary.centered_rmse_sum += residual.final_centered_rmse_px;
        summary.edge_ratio_sum += residual.final_projected_to_detected_edge_ratio;
        summary.max_final_rmse =
            std::max(summary.max_final_rmse, residual.final_identity_rmse_px);

        std::cout << "[TagSegmentBAObservationResidual]"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " kf=" << residual.keyframe_id
                  << " tag=" << residual.tag_id
                  << " mean_edge_px=" << residual.mean_edge_px
                  << " initial_identity_rmse_px=" << residual.initial_identity_rmse_px
                  << " final_identity_rmse_px=" << residual.final_identity_rmse_px
                  << " final_centered_rmse_px=" << residual.final_centered_rmse_px
                  << " final_mean_error_px=(" << residual.final_mean_error_x_px
                  << "," << residual.final_mean_error_y_px << ")"
                  << " final_projected_to_detected_edge_ratio="
                  << residual.final_projected_to_detected_edge_ratio
                  << " final_view_angle_deg=" << residual.final_view_angle_deg
                  << std::endl;
    }

    for(const auto& tag_pair : residuals_by_tag)
    {
        const ResidualSummary& summary = tag_pair.second;
        const double inv_count = summary.count > 0 ?
            1.0 / static_cast<double>(summary.count) : 0.0;
        std::cout << "[TagSegmentBAResidualSummary]"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " tag=" << tag_pair.first
                  << " observations=" << summary.count
                  << " mean_edge_px=" << summary.mean_edge_sum * inv_count
                  << " mean_initial_identity_rmse_px=" << summary.initial_rmse_sum * inv_count
                  << " mean_final_identity_rmse_px=" << summary.final_rmse_sum * inv_count
                  << " mean_final_centered_rmse_px=" << summary.centered_rmse_sum * inv_count
                  << " mean_projected_to_detected_edge_ratio=" << summary.edge_ratio_sum * inv_count
                  << " max_final_identity_rmse_px=" << summary.max_final_rmse
                  << std::endl;
    }

    const bool optimizer_output_valid =
        result.optimization.acceptance_observations > 0 &&
        result.optimization.acceptance_edges > 0 &&
        std::isfinite(result.optimization.acceptance_initial_rmse_px) &&
        std::isfinite(result.optimization.acceptance_final_rmse_px) &&
        std::isfinite(result.optimization.final_rmse_px) &&
        std::isfinite(result.optimization.max_center_shift_m) &&
        std::isfinite(result.optimization.max_rotation_delta_deg);

    const auto first_tag_summary_it = residuals_by_tag.find(input.first_tag);
    const auto current_tag_summary_it = residuals_by_tag.find(input.current_tag);
    const bool endpoint_summaries_valid =
        first_tag_summary_it != residuals_by_tag.end() &&
        current_tag_summary_it != residuals_by_tag.end() &&
        first_tag_summary_it->second.count > 0 &&
        current_tag_summary_it->second.count > 0;
    const double first_tag_mean_edge_px =
        endpoint_summaries_valid ?
            first_tag_summary_it->second.mean_edge_sum /
                static_cast<double>(first_tag_summary_it->second.count) :
            0.0;
    const double current_tag_mean_edge_px =
        endpoint_summaries_valid ?
            current_tag_summary_it->second.mean_edge_sum /
                static_cast<double>(current_tag_summary_it->second.count) :
            0.0;
    const double first_tag_mean_final_identity_rmse_px =
        endpoint_summaries_valid ?
            first_tag_summary_it->second.final_rmse_sum /
                static_cast<double>(first_tag_summary_it->second.count) :
            std::numeric_limits<double>::infinity();
    const double current_tag_mean_final_identity_rmse_px =
        endpoint_summaries_valid ?
            current_tag_summary_it->second.final_rmse_sum /
                static_cast<double>(current_tag_summary_it->second.count) :
            std::numeric_limits<double>::infinity();
    const double first_tag_identity_cap_px =
        std::max(20.0, first_tag_mean_edge_px * 0.35);
    const double current_tag_identity_cap_px =
        std::max(8.0, current_tag_mean_edge_px * 0.25);
    const bool first_tag_identity_ok =
        endpoint_summaries_valid &&
        std::isfinite(first_tag_mean_final_identity_rmse_px) &&
        first_tag_mean_final_identity_rmse_px <= first_tag_identity_cap_px;
    const bool current_tag_identity_ok =
        endpoint_summaries_valid &&
        std::isfinite(current_tag_mean_final_identity_rmse_px) &&
        current_tag_mean_final_identity_rmse_px <=
            current_tag_identity_cap_px;
    const bool endpoint_identity_gate_satisfied =
        endpoint_summaries_valid &&
        first_tag_identity_ok &&
        current_tag_identity_ok;
    const double first_tag_max_final_identity_rmse_px =
        endpoint_summaries_valid ?
            first_tag_summary_it->second.max_final_rmse :
            std::numeric_limits<double>::infinity();
    const double current_tag_max_final_identity_rmse_px =
        endpoint_summaries_valid ?
            current_tag_summary_it->second.max_final_rmse :
            std::numeric_limits<double>::infinity();
    const double first_tag_max_identity_cap_px =
        std::max(first_tag_identity_cap_px, first_tag_mean_edge_px * 0.45);
    const double current_tag_max_identity_cap_px =
        std::max(12.0, current_tag_mean_edge_px * 0.35);
    const bool endpoint_max_identity_gate_satisfied =
        endpoint_summaries_valid &&
        std::isfinite(first_tag_max_final_identity_rmse_px) &&
        std::isfinite(current_tag_max_final_identity_rmse_px) &&
        first_tag_max_final_identity_rmse_px <= first_tag_max_identity_cap_px &&
        current_tag_max_final_identity_rmse_px <=
            current_tag_max_identity_cap_px;
    const bool center_only_endpoint_gate_satisfied =
        !input.use_corner_observations_in_ba &&
        optimizer_output_valid &&
        good_final_rmse &&
        shift_ok &&
        rotation_ok &&
        std::isfinite(result.optimization.mean_projected_to_detected_edge_ratio) &&
        result.optimization.mean_projected_to_detected_edge_ratio >= 0.75 &&
        result.optimization.mean_projected_to_detected_edge_ratio <= 1.35 &&
        result.optimization.acceptance_inliers >=
            std::max(3, input.current_tag_observations);
    const bool endpoint_commit_gate_satisfied =
        input.use_corner_observations_in_ba ?
            (endpoint_identity_gate_satisfied &&
             endpoint_max_identity_gate_satisfied) :
            center_only_endpoint_gate_satisfied;
    const bool segment_continuity_gate_satisfied =
        improved &&
        enough_segment_inliers &&
        good_final_rmse &&
        shift_ok &&
        rotation_ok &&
        endpoint_commit_gate_satisfied;
    const bool dual_anchor_observation_gate_satisfied =
        is_pair_transfer_case &&
        used_tag_span_relation_transfer &&
        input.first_tag_observations >= 3 &&
        input.current_tag_observations >= 3 &&
        improved &&
        good_final_rmse &&
        shift_ok &&
        rotation_ok &&
        endpoint_commit_gate_satisfied &&
        result.optimization.inliers >=
            std::max(8, result.optimization.acceptance_inliers);

    const bool hard_anchor_seed_complete =
        hard_anchor_pair_commit &&
        hard_anchor_seed_adjust_kfs > 0 &&
        hard_anchor_seed_missing_adjust_kfs == 0;
    const bool hard_anchor_optimizer_pose_complete =
        hard_anchor_pair_commit &&
        !result.optimization.optimized_keyframe_poses.empty() &&
        hard_anchor_missing_optimizer_seed_poses == 0;
    const bool hard_anchor_optimizer_structural_commit =
        hard_anchor_pair_commit &&
        hard_anchor_seed_complete &&
        hard_anchor_optimizer_pose_complete &&
        optimizer_output_valid;
    const bool hard_anchor_structural_commit =
        hard_anchor_pair_commit &&
        hard_anchor_seed_complete &&
        !hard_anchor_stop_requested &&
        !initial_pose_overrides_tagworld.empty();
    const bool hard_anchor_metric_commit =
        hard_anchor_optimizer_structural_commit &&
        good_final_rmse &&
        shift_ok &&
        rotation_ok &&
        endpoint_commit_gate_satisfied;
    const bool forced_tag_observation_commit =
        optimizer_output_valid &&
        (acceptance_gate_satisfied ||
         segment_continuity_gate_satisfied ||
         dual_anchor_observation_gate_satisfied) &&
        endpoint_commit_gate_satisfied;
    const bool hard_anchor_optimizer_transaction_commit =
        hard_anchor_optimizer_structural_commit &&
        !hard_anchor_stop_requested;
    const bool hard_anchor_structural_transaction_commit =
        hard_anchor_optimizer_transaction_commit;
    bool apply = hard_anchor_pair_commit ?
                 hard_anchor_structural_transaction_commit :
                 forced_tag_observation_commit;
    bool hard_anchor_relation_seed_fallback = false;
    if(hard_anchor_structural_commit && !hard_anchor_metric_commit)
    {
        std::cout << "[TagSegmentHardAnchorMetricDiagnostic] execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " first_kf=" << input.first_kf
                  << " current_kf=" << input.current_kf
                  << " commit="
                  << (hard_anchor_optimizer_transaction_commit ? 1 : 0)
                  << " gate_policy=mandatory_structural_transaction"
                  << " metric_gate_diagnostic_only=1"
                  << " seed_poses="
                  << result.optimization.optimized_keyframe_poses.size()
                  << " seed_adjust_kfs=" << hard_anchor_seed_adjust_kfs
                  << " seed_missing_adjust_kfs="
                  << hard_anchor_seed_missing_adjust_kfs
                  << " missing_optimizer_seed_poses="
                  << hard_anchor_missing_optimizer_seed_poses
                  << " good_final_rmse=" << (good_final_rmse ? 1 : 0)
                  << " shift_ok=" << (shift_ok ? 1 : 0)
                  << " rotation_ok=" << (rotation_ok ? 1 : 0)
                  << " endpoint_commit_gate_satisfied="
                  << (endpoint_commit_gate_satisfied ? 1 : 0)
                  << " endpoint_identity_gate_satisfied="
                  << (endpoint_identity_gate_satisfied ? 1 : 0)
                  << " endpoint_max_identity_gate_satisfied="
                  << (endpoint_max_identity_gate_satisfied ? 1 : 0)
                  << " reason=hard_tag_metric_gate_diagnostic_only_structural_transaction_controls_apply"
                  << std::endl;
    }
    else if(!apply && hard_anchor_pair_commit)
    {
        std::cout << "[TagSegmentHardAnchorFallback] execute=0"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " first_kf=" << input.first_kf
                  << " current_kf=" << input.current_kf
                  << " seed_adjust_kfs=" << hard_anchor_seed_adjust_kfs
                  << " seed_missing_adjust_kfs="
                  << hard_anchor_seed_missing_adjust_kfs
                  << " missing_optimizer_seed_poses="
                  << hard_anchor_missing_optimizer_seed_poses
                  << " optimizer_output_valid="
                  << (optimizer_output_valid ? 1 : 0)
                  << " hard_anchor_seed_complete="
                  << (hard_anchor_seed_complete ? 1 : 0)
                  << " hard_anchor_optimizer_pose_complete="
                  << (hard_anchor_optimizer_pose_complete ? 1 : 0)
                  << " reason=required_transaction_structurally_invalid"
                  << std::endl;
    }

    std::cout << "[TagSegmentBA] execute"
              << " first_tag=" << input.first_tag
              << " current_tag=" << input.current_tag
              << " first_kf=" << input.first_kf
              << " first_anchor_last_kf=" << input.first_anchor_last_kf
              << " current_kf=" << input.current_kf
              << " first_span=[" << SummarizeObservationSpan(input.first_observation_span) << "]"
              << " current_span=[" << SummarizeObservationSpan(input.current_observation_span) << "]"
              << " first_frame=" << input.first_frame
              << " current_frame=" << input.current_frame
              << " active_tags=" << input.active_tags
              << " fixed=" << input.fixed_kfs.size()
              << " adjust=" << input.adjust_kfs.size()
              << " window_kfs=" << input.window_kfs.size()
              << " tag_span_relation_transfer="
              << (used_tag_span_relation_transfer ? 1 : 0)
              << " rigid_span_bootstrap=" << (used_rigid_span_bootstrap ? 1 : 0)
              << " use_tag_orientation_in_anchor="
              << (input.use_tag_orientation_in_anchor ? 1 : 0)
              << " use_corner_observations_in_ba="
              << (input.use_corner_observations_in_ba ? 1 : 0)
              << " loop_edge_constraints_enabled="
              << (input.loop_edge_constraints_enabled ? 1 : 0)
              << " loop_edge_constraint_weight="
              << input.loop_edge_constraint_weight
              << " tag_observation_model=" << TagObservationModelLabel(input)
              << " observations=" << result.optimization.observations
              << " first_tag_observations=" << input.first_tag_observations
              << " current_tag_observations=" << input.current_tag_observations
              << " edges=" << result.optimization.edges
              << " inliers=" << result.optimization.inliers
              << " acceptance_observations=" << result.optimization.acceptance_observations
              << " acceptance_edges=" << result.optimization.acceptance_edges
              << " acceptance_inliers=" << result.optimization.acceptance_inliers
              << " required_inliers=" << result.required_inliers
              << " tag_center_only_edges="
              << result.optimization.tag_center_only_edges
              << " relative_edge_policy=temporal_spanning_covisibility_plus_loop_optional"
              << " relative_edges=" << result.optimization.relative_edges
              << " temporal_relative_edges="
              << result.optimization.temporal_relative_edges
              << " spanning_tree_edges="
              << result.optimization.spanning_tree_edges
              << " covisibility_edges="
              << result.optimization.covisibility_edges
              << " loop_edge_relative_edges="
              << result.optimization.loop_edge_relative_edges
              << " pose_prior_edges=" << result.optimization.pose_prior_edges
              << " pose_prior_weight_sum=" << result.optimization.pose_prior_weight_sum
              << " max_pose_prior_weight=" << result.optimization.max_pose_prior_weight
              << " height_prior_edges=" << result.optimization.height_prior_edges
              << " initial_rmse_px=" << result.optimization.initial_rmse_px
              << " final_rmse_px=" << result.optimization.final_rmse_px
              << " initial_height_rmse_m="
              << result.optimization.initial_height_rmse_m
              << " final_height_rmse_m="
              << result.optimization.final_height_rmse_m
              << " max_abs_final_height_error_m="
              << result.optimization.max_abs_final_height_error_m
              << " acceptance_initial_rmse_px="
              << result.optimization.acceptance_initial_rmse_px
              << " acceptance_final_rmse_px="
              << result.optimization.acceptance_final_rmse_px
              << " max_center_shift_m=" << result.optimization.max_center_shift_m
              << " max_rotation_delta_deg=" << result.optimization.max_rotation_delta_deg
              << " first_tag_mean_edge_px=" << first_tag_mean_edge_px
              << " first_tag_mean_final_identity_rmse_px="
              << first_tag_mean_final_identity_rmse_px
              << " first_tag_identity_cap_px="
              << first_tag_identity_cap_px
              << " current_tag_mean_edge_px=" << current_tag_mean_edge_px
              << " current_tag_mean_final_identity_rmse_px="
              << current_tag_mean_final_identity_rmse_px
              << " current_tag_identity_cap_px="
              << current_tag_identity_cap_px
              << " first_tag_max_final_identity_rmse_px="
              << first_tag_max_final_identity_rmse_px
              << " first_tag_max_identity_cap_px="
              << first_tag_max_identity_cap_px
              << " current_tag_max_final_identity_rmse_px="
              << current_tag_max_final_identity_rmse_px
              << " current_tag_max_identity_cap_px="
              << current_tag_max_identity_cap_px
              << " pixel_improved=" << (pixel_improved ? 1 : 0)
              << " height_improved=" << (height_improved ? 1 : 0)
              << " improved=" << (improved ? 1 : 0)
              << " enough_inliers=" << (enough_inliers ? 1 : 0)
              << " low_risk_acceptance=" << (low_risk_acceptance ? 1 : 0)
              << " acceptance_gate_satisfied="
              << (acceptance_gate_satisfied ? 1 : 0)
              << " required_segment_inliers=" << required_segment_inliers
              << " enough_segment_inliers=" << (enough_segment_inliers ? 1 : 0)
              << " segment_continuity_gate_satisfied="
              << (segment_continuity_gate_satisfied ? 1 : 0)
              << " good_final_rmse=" << (good_final_rmse ? 1 : 0)
              << " shift_ok=" << (shift_ok ? 1 : 0)
              << " rotation_ok=" << (rotation_ok ? 1 : 0)
              << " endpoint_identity_gate_satisfied="
              << (endpoint_identity_gate_satisfied ? 1 : 0)
              << " first_tag_identity_ok="
              << (first_tag_identity_ok ? 1 : 0)
              << " current_tag_identity_ok="
              << (current_tag_identity_ok ? 1 : 0)
              << " endpoint_max_identity_gate_satisfied="
              << (endpoint_max_identity_gate_satisfied ? 1 : 0)
              << " center_only_endpoint_gate_satisfied="
              << (center_only_endpoint_gate_satisfied ? 1 : 0)
              << " endpoint_commit_gate_satisfied="
              << (endpoint_commit_gate_satisfied ? 1 : 0)
              << " dual_anchor_observation_gate_satisfied="
              << (dual_anchor_observation_gate_satisfied ? 1 : 0)
              << " hard_anchor_pair_commit="
              << (hard_anchor_pair_commit ? 1 : 0)
              << " hard_anchor_structural_commit="
              << (hard_anchor_structural_commit ? 1 : 0)
              << " hard_anchor_metric_commit="
              << (hard_anchor_metric_commit ? 1 : 0)
              << " hard_anchor_structural_transaction_commit="
              << (hard_anchor_structural_transaction_commit ? 1 : 0)
              << " hard_anchor_gate_policy="
              << (hard_anchor_pair_commit ?
                      "mandatory_structural_transaction" :
                      "metric_acceptance")
              << " metric_gate_diagnostic_only="
              << (hard_anchor_pair_commit ? 1 : 0)
              << " hard_anchor_relation_seed_fallback="
              << (hard_anchor_relation_seed_fallback ? 1 : 0)
              << " hard_anchor_relation_seed_transaction_commit="
              << (hard_anchor_relation_seed_transaction_commit ? 1 : 0)
              << " hard_anchor_seed_adjust_kfs="
              << hard_anchor_seed_adjust_kfs
              << " hard_anchor_seed_missing_adjust_kfs="
              << hard_anchor_seed_missing_adjust_kfs
              << " hard_anchor_seed_complete="
              << (hard_anchor_seed_complete ? 1 : 0)
              << " hard_anchor_missing_optimizer_seed_poses="
              << hard_anchor_missing_optimizer_seed_poses
              << " hard_anchor_optimizer_pose_complete="
              << (hard_anchor_optimizer_pose_complete ? 1 : 0)
              << " first_tag_identity_cap_px=" << first_tag_identity_cap_px
              << " current_tag_identity_cap_px=" << current_tag_identity_cap_px
              << " optimizer_output_valid=" << (optimizer_output_valid ? 1 : 0)
              << " forced_tag_observation_commit="
              << (forced_tag_observation_commit ? 1 : 0)
              << " apply=" << (apply ? 1 : 0)
              << std::endl;

    if(!optimizer_output_valid && !hard_anchor_relation_seed_transaction_commit)
    {
        std::cout << "[TagSegmentBA] skip"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " first_kf=" << input.first_kf
                  << " current_kf=" << input.current_kf
                  << " reason=invalid_optimizer_output"
                  << " acceptance_observations="
                  << result.optimization.acceptance_observations
                  << " acceptance_edges=" << result.optimization.acceptance_edges
                  << " acceptance_initial_rmse_px="
                  << result.optimization.acceptance_initial_rmse_px
                  << " acceptance_final_rmse_px="
                  << result.optimization.acceptance_final_rmse_px
                  << " total_final_rmse_px="
                  << result.optimization.final_rmse_px
                  << " max_center_shift_m="
                  << result.optimization.max_center_shift_m
                  << " max_rotation_delta_deg="
                  << result.optimization.max_rotation_delta_deg
                  << std::endl;
        return false;
    }
    if(!apply)
    {
        if(hard_anchor_pair_commit)
        {
            std::cout << "[TagSegmentHardAnchorInvalid] execute=0"
                      << " first_tag=" << input.first_tag
                      << " current_tag=" << input.current_tag
                      << " first_kf=" << input.first_kf
                      << " current_kf=" << input.current_kf
                      << " optimizer_output_valid="
                      << (optimizer_output_valid ? 1 : 0)
                      << " hard_anchor_seed_complete="
                      << (hard_anchor_seed_complete ? 1 : 0)
                      << " hard_anchor_missing_optimizer_seed_poses="
                      << hard_anchor_missing_optimizer_seed_poses
                      << " hard_anchor_optimizer_pose_complete="
                      << (hard_anchor_optimizer_pose_complete ? 1 : 0)
                      << " hard_anchor_structural_commit="
                      << (hard_anchor_structural_commit ? 1 : 0)
                      << " acceptance_gate_satisfied="
                      << (acceptance_gate_satisfied ? 1 : 0)
                      << " segment_continuity_gate_satisfied="
                      << (segment_continuity_gate_satisfied ? 1 : 0)
                      << " dual_anchor_observation_gate_satisfied="
                      << (dual_anchor_observation_gate_satisfied ? 1 : 0)
                      << " endpoint_identity_gate_satisfied="
                      << (endpoint_identity_gate_satisfied ? 1 : 0)
                      << " endpoint_max_identity_gate_satisfied="
                      << (endpoint_max_identity_gate_satisfied ? 1 : 0)
                      << " center_only_endpoint_gate_satisfied="
                      << (center_only_endpoint_gate_satisfied ? 1 : 0)
                      << " endpoint_commit_gate_satisfied="
                      << (endpoint_commit_gate_satisfied ? 1 : 0)
                      << " acceptance_inliers="
                      << result.optimization.acceptance_inliers
                      << " required_inliers=" << result.required_inliers
                      << " acceptance_final_rmse_px="
                      << result.optimization.acceptance_final_rmse_px
                      << " final_rmse_px="
                      << result.optimization.final_rmse_px
                      << " reason=hard_anchor_structural_gate_failed_keep_pending"
                      << std::endl;
        }
        return true;
    }

    if(input.current_observation_span.IsValid() &&
       !result.optimization.optimized_keyframe_poses.empty())
    {
        std::vector<KeyFrame*> ordered_adjust_kfs;
        ordered_adjust_kfs.reserve(input.adjust_kfs.size());
        for(KeyFrame* pKF : input.adjust_kfs)
        {
            if(pKF && !pKF->isBad())
                ordered_adjust_kfs.push_back(pKF);
        }
        std::sort(ordered_adjust_kfs.begin(),
                  ordered_adjust_kfs.end(),
                  [](const KeyFrame* a, const KeyFrame* b)
                  {
                      return a->mnId < b->mnId;
                  });

        auto find_adjust_kf_by_id =
            [&](const unsigned long kf_id) -> KeyFrame*
        {
            for(KeyFrame* pKF : ordered_adjust_kfs)
            {
                if(pKF && pKF->mnId == kf_id)
                    return pKF;
            }
            return nullptr;
        };

        auto find_prev_adjust_kf =
            [&](const unsigned long kf_id) -> KeyFrame*
        {
            KeyFrame* pPrev = nullptr;
            for(KeyFrame* pKF : ordered_adjust_kfs)
            {
                if(!pKF || pKF->mnId >= kf_id)
                    break;
                pPrev = pKF;
            }
            return pPrev;
        };

        auto find_next_adjust_kf =
            [&](const unsigned long kf_id) -> KeyFrame*
        {
            for(KeyFrame* pKF : ordered_adjust_kfs)
            {
                if(pKF && pKF->mnId > kf_id)
                    return pKF;
            }
            return nullptr;
        };

        auto log_boundary_pair =
            [&](const char* boundary, KeyFrame* pA, KeyFrame* pB)
        {
            if(!pA || !pB)
                return;
            auto after_a_it =
                result.optimization.optimized_keyframe_poses.find(pA->mnId);
            auto after_b_it =
                result.optimization.optimized_keyframe_poses.find(pB->mnId);
            if(after_a_it == result.optimization.optimized_keyframe_poses.end() ||
               after_b_it == result.optimization.optimized_keyframe_poses.end())
            {
                std::cout << "[TagSegmentCurrentSpanBoundaryAudit]"
                          << " execute=0"
                          << " first_tag=" << input.first_tag
                          << " current_tag=" << input.current_tag
                          << " boundary=" << boundary
                          << " kf_a=" << pA->mnId
                          << " kf_b=" << pB->mnId
                          << " reason=missing_optimized_boundary_pose"
                          << std::endl;
                return;
            }

            const g2o::SE3Quat before_a =
                ConvertTcwSlamToTagWorldQuat(
                    pA->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s);
            const g2o::SE3Quat before_b =
                ConvertTcwSlamToTagWorldQuat(
                    pB->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s);
            const Eigen::Vector3d C_before_a =
                before_a.inverse().translation();
            const Eigen::Vector3d C_before_b =
                before_b.inverse().translation();
            const Eigen::Vector3d C_after_a =
                after_a_it->second.inverse().translation();
            const Eigen::Vector3d C_after_b =
                after_b_it->second.inverse().translation();
            const double before_dist_m =
                (C_before_b - C_before_a).norm();
            const double after_dist_m =
                (C_after_b - C_after_a).norm();
            const double before_rot_deg =
                RotationDeltaDeg(before_a.rotation().toRotationMatrix(),
                                 before_b.rotation().toRotationMatrix());
            const double after_rot_deg =
                RotationDeltaDeg(after_a_it->second.rotation().toRotationMatrix(),
                                 after_b_it->second.rotation().toRotationMatrix());
            std::cout << "[TagSegmentCurrentSpanBoundaryAudit]"
                      << " execute=1"
                      << " first_tag=" << input.first_tag
                      << " current_tag=" << input.current_tag
                      << " boundary=" << boundary
                      << " kf_a=" << pA->mnId
                      << " kf_b=" << pB->mnId
                      << " frame_a=" << pA->mnFrameId
                      << " frame_b=" << pB->mnFrameId
                      << " before_dist_m=" << before_dist_m
                      << " after_dist_m=" << after_dist_m
                      << " dist_delta_m=" << (after_dist_m - before_dist_m)
                      << " before_rot_deg=" << before_rot_deg
                      << " after_rot_deg=" << after_rot_deg
                      << " rot_delta_deg=" << (after_rot_deg - before_rot_deg)
                      << " reason=current_span_boundary_continuity_audit"
                      << std::endl;
        };

        KeyFrame* pStartKF =
            find_adjust_kf_by_id(input.current_observation_span.start_kf_id);
        KeyFrame* pEndKF =
            find_adjust_kf_by_id(input.current_observation_span.end_kf_id);
        log_boundary_pair("before_current_span",
                          find_prev_adjust_kf(
                              input.current_observation_span.start_kf_id),
                          pStartKF);
        log_boundary_pair("after_current_span",
                          pEndKF,
                          find_next_adjust_kf(
                              input.current_observation_span.end_kf_id));

        int continuity_pairs = 0;
        double mean_abs_dist_delta_m = 0.0;
        double max_abs_dist_delta_m = 0.0;
        double max_abs_rot_delta_deg = 0.0;
        unsigned long max_dist_kf_a = 0;
        unsigned long max_dist_kf_b = 0;
        unsigned long max_dist_frame_a = 0;
        unsigned long max_dist_frame_b = 0;
        const char* max_dist_region = "unknown";
        auto classify_pair_region =
            [&](const unsigned long kf_a,
                const unsigned long kf_b) -> const char*
        {
            if(kf_b < input.current_observation_span.start_kf_id)
                return "pre_current_corridor";
            if(kf_a > input.current_observation_span.end_kf_id)
                return "post_current_tail";
            if(kf_a >= input.current_observation_span.start_kf_id &&
               kf_b <= input.current_observation_span.end_kf_id)
                return "current_observation_span";
            if(kf_a < input.current_observation_span.start_kf_id &&
               kf_b >= input.current_observation_span.start_kf_id)
                return "before_current_boundary";
            if(kf_a <= input.current_observation_span.end_kf_id &&
               kf_b > input.current_observation_span.end_kf_id)
                return "after_current_boundary";
            return "mixed";
        };

        for(size_t idx = 1; idx < ordered_adjust_kfs.size(); ++idx)
        {
            KeyFrame* pA = ordered_adjust_kfs[idx - 1];
            KeyFrame* pB = ordered_adjust_kfs[idx];
            if(!pA || !pB)
                continue;
            auto after_a_it =
                result.optimization.optimized_keyframe_poses.find(pA->mnId);
            auto after_b_it =
                result.optimization.optimized_keyframe_poses.find(pB->mnId);
            if(after_a_it == result.optimization.optimized_keyframe_poses.end() ||
               after_b_it == result.optimization.optimized_keyframe_poses.end())
            {
                continue;
            }

            const g2o::SE3Quat before_a =
                ConvertTcwSlamToTagWorldQuat(
                    pA->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s);
            const g2o::SE3Quat before_b =
                ConvertTcwSlamToTagWorldQuat(
                    pB->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s);
            const double before_dist_m =
                (before_b.inverse().translation() -
                 before_a.inverse().translation()).norm();
            const double after_dist_m =
                (after_b_it->second.inverse().translation() -
                 after_a_it->second.inverse().translation()).norm();
            const double before_rot_deg =
                RotationDeltaDeg(before_a.rotation().toRotationMatrix(),
                                 before_b.rotation().toRotationMatrix());
            const double after_rot_deg =
                RotationDeltaDeg(after_a_it->second.rotation().toRotationMatrix(),
                                 after_b_it->second.rotation().toRotationMatrix());
            const double abs_dist_delta_m =
                std::abs(after_dist_m - before_dist_m);
            const double abs_rot_delta_deg =
                std::abs(after_rot_deg - before_rot_deg);
            mean_abs_dist_delta_m += abs_dist_delta_m;
            max_abs_rot_delta_deg =
                std::max(max_abs_rot_delta_deg, abs_rot_delta_deg);
            ++continuity_pairs;
            if(abs_dist_delta_m > max_abs_dist_delta_m)
            {
                max_abs_dist_delta_m = abs_dist_delta_m;
                max_dist_kf_a = pA->mnId;
                max_dist_kf_b = pB->mnId;
                max_dist_frame_a = pA->mnFrameId;
                max_dist_frame_b = pB->mnFrameId;
                max_dist_region = classify_pair_region(pA->mnId, pB->mnId);
            }
        }
        if(continuity_pairs > 0)
            mean_abs_dist_delta_m /=
                static_cast<double>(continuity_pairs);
        std::cout << "[TagSegmentPathContinuityAudit]"
                  << " execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " pairs=" << continuity_pairs
                  << " current_span_start_kf="
                  << input.current_observation_span.start_kf_id
                  << " current_span_end_kf="
                  << input.current_observation_span.end_kf_id
                  << " mean_abs_dist_delta_m="
                  << mean_abs_dist_delta_m
                  << " max_abs_dist_delta_m="
                  << max_abs_dist_delta_m
                  << " max_abs_rot_delta_deg="
                  << max_abs_rot_delta_deg
                  << " max_dist_pair_kf_a=" << max_dist_kf_a
                  << " max_dist_pair_kf_b=" << max_dist_kf_b
                  << " max_dist_pair_frame_a=" << max_dist_frame_a
                  << " max_dist_pair_frame_b=" << max_dist_frame_b
                  << " max_dist_pair_region=" << max_dist_region
                  << " reason=whole_transaction_neighbor_continuity_audit"
                  << std::endl;

        int direction_triples = 0;
        double mean_abs_turn_delta_deg = 0.0;
        double max_abs_turn_delta_deg = 0.0;
        unsigned long max_turn_kf_a = 0;
        unsigned long max_turn_kf_b = 0;
        unsigned long max_turn_kf_c = 0;
        unsigned long max_turn_frame_a = 0;
        unsigned long max_turn_frame_b = 0;
        unsigned long max_turn_frame_c = 0;
        const char* max_turn_region = "unknown";
        auto classify_triple_region =
            [&](const unsigned long kf_a,
                const unsigned long kf_c) -> const char*
        {
            if(kf_c < input.current_observation_span.start_kf_id)
                return "pre_current_corridor";
            if(kf_a > input.current_observation_span.end_kf_id)
                return "post_current_tail";
            if(kf_a >= input.current_observation_span.start_kf_id &&
               kf_c <= input.current_observation_span.end_kf_id)
                return "current_observation_span";
            if(kf_a < input.current_observation_span.start_kf_id &&
               kf_c >= input.current_observation_span.start_kf_id)
                return "before_current_boundary";
            if(kf_a <= input.current_observation_span.end_kf_id &&
               kf_c > input.current_observation_span.end_kf_id)
                return "after_current_boundary";
            return "mixed";
        };
        auto turn_angle_deg =
            [](const Eigen::Vector3d& v0,
               const Eigen::Vector3d& v1) -> double
        {
            const double n0 = v0.norm();
            const double n1 = v1.norm();
            if(n0 <= 1e-9 || n1 <= 1e-9 ||
               !std::isfinite(n0) || !std::isfinite(n1))
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            const double c =
                std::max(-1.0, std::min(1.0, v0.dot(v1) / (n0 * n1)));
            return std::acos(c) * 180.0 / M_PI;
        };
        for(size_t idx = 2; idx < ordered_adjust_kfs.size(); ++idx)
        {
            KeyFrame* pA = ordered_adjust_kfs[idx - 2];
            KeyFrame* pB = ordered_adjust_kfs[idx - 1];
            KeyFrame* pC = ordered_adjust_kfs[idx];
            if(!pA || !pB || !pC)
                continue;
            auto after_a_it =
                result.optimization.optimized_keyframe_poses.find(pA->mnId);
            auto after_b_it =
                result.optimization.optimized_keyframe_poses.find(pB->mnId);
            auto after_c_it =
                result.optimization.optimized_keyframe_poses.find(pC->mnId);
            if(after_a_it == result.optimization.optimized_keyframe_poses.end() ||
               after_b_it == result.optimization.optimized_keyframe_poses.end() ||
               after_c_it == result.optimization.optimized_keyframe_poses.end())
            {
                continue;
            }

            const Eigen::Vector3d before_a =
                ConvertTcwSlamToTagWorldQuat(
                    pA->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s).inverse().translation();
            const Eigen::Vector3d before_b =
                ConvertTcwSlamToTagWorldQuat(
                    pB->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s).inverse().translation();
            const Eigen::Vector3d before_c =
                ConvertTcwSlamToTagWorldQuat(
                    pC->GetPose(),
                    input.R_tagworld_from_s,
                    input.t_tagworld_from_s,
                    input.scale_tagworld_from_s).inverse().translation();
            const Eigen::Vector3d after_a =
                after_a_it->second.inverse().translation();
            const Eigen::Vector3d after_b =
                after_b_it->second.inverse().translation();
            const Eigen::Vector3d after_c =
                after_c_it->second.inverse().translation();
            const double before_turn_deg =
                turn_angle_deg(before_b - before_a, before_c - before_b);
            const double after_turn_deg =
                turn_angle_deg(after_b - after_a, after_c - after_b);
            if(!std::isfinite(before_turn_deg) ||
               !std::isfinite(after_turn_deg))
            {
                continue;
            }

            const double abs_turn_delta_deg =
                std::abs(after_turn_deg - before_turn_deg);
            mean_abs_turn_delta_deg += abs_turn_delta_deg;
            ++direction_triples;
            if(abs_turn_delta_deg > max_abs_turn_delta_deg)
            {
                max_abs_turn_delta_deg = abs_turn_delta_deg;
                max_turn_kf_a = pA->mnId;
                max_turn_kf_b = pB->mnId;
                max_turn_kf_c = pC->mnId;
                max_turn_frame_a = pA->mnFrameId;
                max_turn_frame_b = pB->mnFrameId;
                max_turn_frame_c = pC->mnFrameId;
                max_turn_region =
                    classify_triple_region(pA->mnId, pC->mnId);
            }
        }
        if(direction_triples > 0)
            mean_abs_turn_delta_deg /=
                static_cast<double>(direction_triples);
        std::cout << "[TagSegmentDirectionContinuityAudit]"
                  << " execute=1"
                  << " first_tag=" << input.first_tag
                  << " current_tag=" << input.current_tag
                  << " triples=" << direction_triples
                  << " current_span_start_kf="
                  << input.current_observation_span.start_kf_id
                  << " current_span_end_kf="
                  << input.current_observation_span.end_kf_id
                  << " mean_abs_turn_delta_deg="
                  << mean_abs_turn_delta_deg
                  << " max_abs_turn_delta_deg="
                  << max_abs_turn_delta_deg
                  << " max_turn_kf_a=" << max_turn_kf_a
                  << " max_turn_kf_b=" << max_turn_kf_b
                  << " max_turn_kf_c=" << max_turn_kf_c
                  << " max_turn_frame_a=" << max_turn_frame_a
                  << " max_turn_frame_b=" << max_turn_frame_b
                  << " max_turn_frame_c=" << max_turn_frame_c
                  << " max_turn_region=" << max_turn_region
                  << " reason=whole_transaction_direction_continuity_audit"
                  << std::endl;
    }

    if(!pMap)
        return false;

    plan.plan_id = plan_id;
    plan.map_id = pMap->GetId();
    plan.map_change_index = pMap->GetMapChangeIndex();
    plan.first_tag = input.first_tag;
    plan.current_tag = input.current_tag;
    plan.first_kf = input.first_kf;
    plan.first_anchor_last_kf = input.first_anchor_last_kf;
    plan.current_kf = input.current_kf;
    plan.main_kf = input.main_kf;
    plan.matched_kf = input.matched_kf;
    plan.use_tag_orientation_in_anchor = input.use_tag_orientation_in_anchor;
    plan.use_corner_observations_in_ba = input.use_corner_observations_in_ba;
    plan.used_tag_span_relation_transfer = used_tag_span_relation_transfer;
    plan.used_rigid_span_bootstrap = used_rigid_span_bootstrap;
    plan.first_frame = input.first_frame;
    plan.current_frame = input.current_frame;
    plan.active_tags = input.active_tags;
    plan.first_tag_observations = input.first_tag_observations;
    plan.current_tag_observations = input.current_tag_observations;
    plan.event_policy = input.event_policy;
    plan.trial_audit_directory = input.sim3_audit_directory;
    plan.move_map_points = input.move_map_points;
    plan.use_rotation_in_transfer = input.use_rotation_in_transfer;
    plan.R_tagworld_from_s = input.R_tagworld_from_s;
    plan.t_tagworld_from_s = input.t_tagworld_from_s;
    plan.scale_tagworld_from_s = input.scale_tagworld_from_s;
    plan.first_observation_span = input.first_observation_span;
    plan.current_observation_span = input.current_observation_span;
    plan.fixed_pose_overrides_tagworld = input.fixed_pose_overrides_tagworld;
    plan.required_inliers = result.required_inliers;
    plan.observations = input.observations;
    plan.optimization = result.optimization;

    plan.fixed_kf_ids.reserve(input.fixed_kfs.size());
    for(KeyFrame* pKF : input.fixed_kfs)
        if(pKF && !pKF->isBad())
            plan.fixed_kf_ids.push_back(pKF->mnId);

    plan.adjust_kf_ids.reserve(input.adjust_kfs.size());
    for(KeyFrame* pKF : input.adjust_kfs)
        if(pKF && !pKF->isBad())
            plan.adjust_kf_ids.push_back(pKF->mnId);

    plan.window_kf_ids.reserve(input.window_kfs.size());
    for(KeyFrame* pKF : input.window_kfs)
        if(pKF && !pKF->isBad())
            plan.window_kf_ids.push_back(pKF->mnId);

    std::cout << "[TagSegmentBAPlan] queued=1"
              << " plan_id=" << plan.plan_id
              << " map_id=" << plan.map_id
              << " map_change_index=" << plan.map_change_index
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " event=" << plan.event_policy
              << " first_kf=" << plan.first_kf
              << " matched_kf=" << plan.matched_kf
              << " current_kf=" << plan.current_kf
              << " first_span=[" << SummarizeObservationSpan(plan.first_observation_span) << "]"
              << " current_span=[" << SummarizeObservationSpan(plan.current_observation_span) << "]"
              << " fixed=" << plan.fixed_kf_ids.size()
              << " adjust=" << plan.adjust_kf_ids.size()
              << " window_kfs=" << plan.window_kf_ids.size()
              << " tag_span_relation_transfer="
              << (plan.used_tag_span_relation_transfer ? 1 : 0)
              << " rigid_span_bootstrap="
              << (plan.used_rigid_span_bootstrap ? 1 : 0)
              << " use_tag_orientation_in_anchor="
              << (plan.use_tag_orientation_in_anchor ? 1 : 0)
              << " use_corner_observations_in_ba="
              << (plan.use_corner_observations_in_ba ? 1 : 0)
              << " observations=" << plan.observations.size()
              << std::endl;
    return true;
}

#include "LegacyWindowPlanAudit.inc"

bool TagSegmentOptimizer::ApplyBootstrapPlan(const TagSegmentTransactionPlan& plan,
                                             Map* pMap,
                                             Result& result)
{
    result.ok = true;
    result.required_inliers = plan.required_inliers;
    result.optimization = plan.optimization;
    result.optimized_scene_scales = plan.optimized_scene_scales;

    if(!pMap)
        return false;

    std::unordered_map<unsigned long, KeyFrame*> keyframes_by_id;
    const std::vector<KeyFrame*> all_map_kfs = pMap->GetAllKeyFrames();
    for(KeyFrame* pKF : all_map_kfs)
    {
        if(pKF && !pKF->isBad() && pKF->GetMap() == pMap)
            keyframes_by_id[pKF->mnId] = pKF;
    }

    std::vector<KeyFrame*> adjust_kfs;
    adjust_kfs.reserve(plan.adjust_kf_ids.size());
    for(unsigned long id : plan.adjust_kf_ids)
    {
        auto it = keyframes_by_id.find(id);
        if(it == keyframes_by_id.end())
            return false;
        adjust_kfs.push_back(it->second);
    }
    if(adjust_kfs.empty())
        return false;

    KeyFrame* pMainKF = nullptr;
    auto main_it = keyframes_by_id.find(plan.main_kf);
    if(main_it != keyframes_by_id.end())
        pMainKF = main_it->second;
    if(!pMainKF)
    {
        auto current_it = keyframes_by_id.find(plan.current_kf);
        if(current_it != keyframes_by_id.end())
            pMainKF = current_it->second;
    }
    if(!pMainKF || pMainKF->isBad())
        return false;

    KeyFrame* pMatchedKF = nullptr;
    auto matched_it = keyframes_by_id.find(plan.matched_kf);
    if(matched_it != keyframes_by_id.end())
        pMatchedKF = matched_it->second;
    if(!pMatchedKF || pMatchedKF->isBad())
        return false;

    std::sort(adjust_kfs.begin(), adjust_kfs.end(),
              [](KeyFrame* a, KeyFrame* b){ return a && b ? a->mnId < b->mnId : a < b; });

    std::vector<KeyFrame*> propagation_kfs;
    propagation_kfs.reserve(all_map_kfs.size());
    for(KeyFrame* pKF : all_map_kfs)
    {
        if(!pKF || pKF->isBad() || pKF->GetMap() != pMap)
            continue;
        if(pKF->mnId <= pMainKF->mnId)
            continue;
        propagation_kfs.push_back(pKF);
    }
    std::sort(propagation_kfs.begin(), propagation_kfs.end(),
              [](KeyFrame* a, KeyFrame* b){ return a && b ? a->mnId < b->mnId : a < b; });

    std::vector<KeyFrame*> scope_kfs = adjust_kfs;
    scope_kfs.reserve(adjust_kfs.size() + propagation_kfs.size());
    for(KeyFrame* pKF : propagation_kfs)
        scope_kfs.push_back(pKF);

    std::map<KeyFrame*, Sophus::SE3f> before_scope_poses;
    before_scope_poses[pMatchedKF] = pMatchedKF->GetPose();
    for(KeyFrame* pKF : scope_kfs)
    {
        if(!pKF || pKF->isBad() || pKF->GetMap() != pMap)
            continue;
        before_scope_poses[pKF] = pKF->GetPose();
    }

    size_t protected_observation_kfs = 0;
    const std::vector<KeyFrame*> warp_scope_kfs =
        BuildProtectedWarpScope(adjust_kfs, plan, &protected_observation_kfs);
    LogWarpScopeSummary("bootstrap", plan, protected_observation_kfs, warp_scope_kfs,
                        pMatchedKF, pMainKF);

    double bootstrap_pose_apply_lock_sec = 0.0;
    {
        const auto lock_t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> map_lock(pMap->mMutexMapUpdate);
        Optimizer::ApplyTagLocalPoseWindowResult(
            adjust_kfs,
            plan.optimization,
            plan.R_tagworld_from_s,
            plan.t_tagworld_from_s,
            plan.scale_tagworld_from_s);

        std::cout << "[TagSegmentWholeSegmentWarp] execute=0"
                  << " reason=transaction_corrected_pose_map_owns_final_shape"
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " from_kf=" << pMatchedKF->mnId
                  << " to_kf=" << pMainKF->mnId
                  << " skipped_kfs=" << warp_scope_kfs.size()
                  << std::endl;
        std::cout << "[TagSegmentCurrentSpanBridge] execute=0"
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " span="
                  << SummarizeObservationSpan(plan.current_observation_span)
                  << " reason=transaction_corrected_pose_map_owns_current_observation_span"
                  << std::endl;

        for(KeyFrame* pKF : adjust_kfs)
        {
            if(!pKF || pKF->isBad())
                continue;
            auto before_it = before_scope_poses.find(pKF);
            if(before_it != before_scope_poses.end())
                pKF->mTcwBefGBA = before_it->second;
            if(result.corrected_poses.emplace(pKF->mnId, pKF->GetPose()).second)
                ++result.corrected_kfs;
            else
                result.corrected_poses[pKF->mnId] = pKF->GetPose();
            if(before_it != before_scope_poses.end())
                result.non_corrected_poses[pKF->mnId] = before_it->second;
        }

        auto anchor_before_it = before_scope_poses.find(pMainKF);
        if(anchor_before_it != before_scope_poses.end())
        {
            const Sophus::SE3f Tcw_anchor_before = anchor_before_it->second;
            const Sophus::SE3f Twc_anchor_before = Tcw_anchor_before.inverse();
            const Sophus::SE3f Tcw_anchor_after = pMainKF->GetPose();
            int propagated_kfs = 0;
            for(KeyFrame* pKF : propagation_kfs)
            {
                if(!pKF || pKF->isBad())
                    continue;
                auto before_it = before_scope_poses.find(pKF);
                if(before_it == before_scope_poses.end())
                    continue;

                const Sophus::SE3f Tic_before = before_it->second * Twc_anchor_before;
                const Sophus::SE3f Tcw_after = Tic_before * Tcw_anchor_after;
                pKF->mTcwBefGBA = before_it->second;
                pKF->SetPose(Tcw_after);
                if(result.corrected_poses.emplace(pKF->mnId, pKF->GetPose()).second)
                    ++result.corrected_kfs;
                else
                    result.corrected_poses[pKF->mnId] = pKF->GetPose();
                ++propagated_kfs;
            }

            std::cout << "[TagFirstBootstrapPropagate] execute=1"
                      << " anchor_kf=" << pMainKF->mnId
                      << " propagated_kfs=" << propagated_kfs
                      << std::endl;
        }
        else
        {
            std::cout << "[TagFirstBootstrapPropagate] execute=0"
                      << " reason=no_anchor_before_pose"
                      << " anchor_kf=" << pMainKF->mnId
                      << std::endl;
        }

        bootstrap_pose_apply_lock_sec = SecondsSince(lock_t0);
    }

    LogPostApplyObservationPoseResiduals("bootstrap_after_apply", plan, keyframes_by_id);
    std::cout << "[TagMapUpdateLockTiming] execute=1"
              << " stage=bootstrap_pose_apply"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " adjusted_kfs=" << adjust_kfs.size()
              << " propagated_kfs=" << propagation_kfs.size()
              << " lock_sec=" << bootstrap_pose_apply_lock_sec
              << std::endl;

    if(plan.move_map_points)
    {
        std::unordered_set<unsigned long> corrected_mp_ids;
        LoopClosing::KeyFrameAndPose corrected_sim3;
        LoopClosing::KeyFrameAndPose non_corrected_sim3;
        ApplyLoopStyleWindowCorrection(pMap,
                                       pMainKF,
                                       scope_kfs,
                                       before_scope_poses,
                                       0,
                                       &corrected_mp_ids,
                                       &corrected_sim3,
                                       &non_corrected_sim3,
                                       result);
    }
    else
    {
        result.updated_connections += UpdateConnectionsForKeyFrames(scope_kfs);
    }

    double bootstrap_big_change_lock_sec = 0.0;
    {
        const auto lock_t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> map_lock(pMap->mMutexMapUpdate);
        pMap->InformNewBigChange();
        pMap->IncreaseChangeIndex();
        bootstrap_big_change_lock_sec = SecondsSince(lock_t0);
    }
    std::cout << "[TagMapUpdateLockTiming] execute=1"
              << " stage=bootstrap_big_change"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " lock_sec=" << bootstrap_big_change_lock_sec
              << std::endl;

    result.applied = true;
    std::cout << "[TagFirstBootstrapApply] execute=1"
              << " plan_id=" << plan.plan_id
              << " tag=" << plan.current_tag
              << " init_kf=" << pMatchedKF->mnId
              << " main_kf=" << pMainKF->mnId
              << " adjust_kfs=" << adjust_kfs.size()
              << " propagation_kfs=" << propagation_kfs.size()
              << " corrected_kfs=" << result.corrected_kfs
              << " corrected_mps=" << result.corrected_mps
              << " move_map_points=" << (plan.move_map_points ? 1 : 0)
              << std::endl;
    return true;
}

bool TagSegmentOptimizer::ApplyPlan(const TagSegmentTransactionPlan& plan,
                                    Map* pMap,
                                    Tracking* pTracker,
                                    Result& result)
{
    if (plan.online_map_update_enabled && !pTracker) return false;
    return ApplyMapPlan(plan,pMap,result);
}

bool TagSegmentOptimizer::ApplyMapPlan(const TagSegmentTransactionPlan& plan,
                                       Map* pMap, Result& result, std::ostream* staged_audit, const TagMapValues& access,
                                       TagVisualBundleAdjustment::Work* visual_ba)
{
    if(visual_ba && visual_ba->solved) {
        if(!TagVisualBundleAdjustment::WriteBack(plan,pMap,result,access,*visual_ba))return false;
        NormalizeCorrectedMapPointIds(result);
        PopulateTagSegmentCorrectionField(plan,result);
        LogTrialMapDiagnostics(plan,result,pMap,staged_audit,access,visual_ba);
        return true;
    }
    if(visual_ba && visual_ba->selection && visual_ba->publication) {
        if(!TagVisualBundleAdjustment::WriteCorrection(plan,pMap,result,access,*visual_ba))return false;
        NormalizeCorrectedMapPointIds(result);
        PopulateTagSegmentCorrectionField(plan,result);
        LogTrialMapDiagnostics(plan,result,pMap,staged_audit,access,visual_ba);
        return true;
    }
    result.ok = true;
    result.required_inliers = plan.required_inliers;
    result.optimization = plan.optimization;
    result.optimized_scene_scales = plan.optimized_scene_scales;
    if(!plan.worker_source_poses.empty())
        result.publication_reference_kf=plan.worker_source_poses.rbegin()->first;

    if(!pMap)
        return false;

    if (access.Pending() && !plan.prepared_map) return false;
    std::unique_ptr<TagConnectionUpdate> prepared_connections;
    if (plan.prepared_map)
        prepared_connections.reset(new TagConnectionUpdate(*plan.prepared_map, pMap, access));
    std::unordered_map<unsigned long, KeyFrame*> keyframes_by_id;
    const std::vector<KeyFrame*> all_map_kfs = access.KeyFrames(pMap);
    for(KeyFrame* pKF : all_map_kfs)
    {
        if(pKF && !access.Bad(pKF) && access.Owner(pKF) == pMap)
            keyframes_by_id[pKF->mnId] = pKF;
    }

    std::vector<KeyFrame*> adjust_kfs;
    std::vector<KeyFrame*> fixed_kfs;
    std::vector<KeyFrame*> window_kfs;
    adjust_kfs.reserve(plan.adjust_kf_ids.size());
    fixed_kfs.reserve(plan.fixed_kf_ids.size());
    window_kfs.reserve(plan.window_kf_ids.size());

    auto resolve_kfs = [&](const std::vector<unsigned long>& ids, std::vector<KeyFrame*>& out) -> bool
    {
        for(unsigned long id : ids)
        {
            auto it = keyframes_by_id.find(id);
            if(it == keyframes_by_id.end())
                return false;
            out.push_back(it->second);
        }
        return true;
    };

    if(!resolve_kfs(plan.adjust_kf_ids, adjust_kfs) ||
       !resolve_kfs(plan.fixed_kf_ids, fixed_kfs) ||
       !resolve_kfs(plan.window_kf_ids, window_kfs))
    {
        return false;
    }

    KeyFrame* pMainKF = nullptr;
    auto main_it = keyframes_by_id.find(plan.main_kf);
    if(main_it != keyframes_by_id.end())
        pMainKF = main_it->second;
    if(!pMainKF)
    {
        auto current_it = keyframes_by_id.find(plan.current_kf);
        if(current_it != keyframes_by_id.end())
            pMainKF = current_it->second;
    }
    if(!pMainKF)
        return false;

    KeyFrame* pMatchedKF = nullptr;
    auto matched_it = keyframes_by_id.find(plan.matched_kf);
    if(matched_it != keyframes_by_id.end())
        pMatchedKF = matched_it->second;
    if(!pMatchedKF)
    {
        auto first_anchor_last_it = keyframes_by_id.find(plan.first_anchor_last_kf);
        if(first_anchor_last_it != keyframes_by_id.end())
            pMatchedKF = first_anchor_last_it->second;
    }
    if(!pMatchedKF)
    {
        auto first_it = keyframes_by_id.find(plan.first_kf);
        if(first_it != keyframes_by_id.end())
            pMatchedKF = first_it->second;
    }
    if(!pMatchedKF)
        return false;

    int restored_fixed_anchor_kfs = 0;
    double restored_fixed_anchor_max_delta_m = 0.0;
    if(!plan.fixed_pose_overrides_tagworld.empty())
    {
        auto map_lock=access.WriteLock(pMap);
        for(KeyFrame* pKF : fixed_kfs)
        {
            if(!pKF || access.Bad(pKF))
                continue;
            auto override_it = plan.fixed_pose_overrides_tagworld.find(pKF->mnId);
            if(override_it == plan.fixed_pose_overrides_tagworld.end())
                continue;

            const Sophus::SE3f Tcw_before = access.Pose(pKF);
            const Eigen::Matrix3d R_tagworld_from_s =
                ToEigenMatrix(plan.R_tagworld_from_s);
            const Eigen::Vector3d t_tagworld_from_s =
                ToEigenVector(plan.t_tagworld_from_s);
            const Sophus::SE3f Tcw_after = BuildSlamPoseFromTagWorldCamera(
                override_it->second.rotation().toRotationMatrix(),
                override_it->second.inverse().translation(),
                R_tagworld_from_s,
                t_tagworld_from_s,
                plan.scale_tagworld_from_s);
            access.SetPreviousPose(pKF, Tcw_before);
            access.SetPose(pKF, Tcw_after);
            restored_fixed_anchor_max_delta_m =
                std::max(restored_fixed_anchor_max_delta_m,
                         static_cast<double>(
                             (Tcw_after.inverse().translation() -
                              Tcw_before.inverse().translation()).norm()));
            ++restored_fixed_anchor_kfs;
        }
    }
    std::cout << "[TagSegmentFixedAnchorRestore] execute="
              << (restored_fixed_anchor_kfs > 0 ? 1 : 0)
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " restored_kfs=" << restored_fixed_anchor_kfs
              << " max_center_delta_m=" << restored_fixed_anchor_max_delta_m
              << std::endl;

    std::sort(adjust_kfs.begin(), adjust_kfs.end(),
              [](KeyFrame* a, KeyFrame* b){ return a && b ? a->mnId < b->mnId : a < b; });
    KeyFrame* pSplitCurrentKF = pMainKF;
    const unsigned long current_side_first_kf =
        plan.first_anchor_last_kf < plan.current_kf ? plan.first_anchor_last_kf + 1 : plan.first_kf;
    for(KeyFrame* pKF : adjust_kfs)
    {
        if(pKF && !access.Bad(pKF) && pKF->mnId >= current_side_first_kf)
        {
            pSplitCurrentKF = pKF;
            break;
        }
    }

    const unsigned long fixed_adjust_split_kf =
        plan.first_anchor_last_kf > 0 ? plan.first_anchor_last_kf :
        (plan.first_kf > 0 ? plan.first_kf - 1 : 0);
    const std::vector<KeyFrame*> split_current_connected_kfs =
        CollectCovisibleNeighborhoodKFs(pSplitCurrentKF, pMap, access);
    const std::vector<KeyFrame*> current_side_subgraph_kfs =
        MergeUniqueKeyFrames(adjust_kfs,
                             split_current_connected_kfs,
                             pMap,
                             current_side_first_kf,
                             plan.current_kf, access);
    const std::vector<KeyFrame*> handoff_subgraph_kfs =
        CollectCovisibleNeighborhoodKFs(pMainKF, pMap, access);
    const std::vector<MapPoint*> current_side_subgraph_mps =
        CollectMapPointsFromKeyFrames(current_side_subgraph_kfs, pMap, access);
    std::vector<KeyFrame*> matched_side_range_kfs = fixed_kfs;
    if(matched_side_range_kfs.empty() && fixed_adjust_split_kf >= plan.first_kf)
    {
        matched_side_range_kfs =
            CollectKeyFramesInIdRange(pMap, all_map_kfs, plan.first_kf, fixed_adjust_split_kf, access);
    }
    const std::vector<KeyFrame*> matched_side_boundary_kfs =
        CollectCovisibleNeighborhoodKFs(pMatchedKF, pMap, access);
    const unsigned long fixed_side_first_kf =
        matched_side_range_kfs.empty() ? 0 : matched_side_range_kfs.front()->mnId;
    std::vector<KeyFrame*> fixed_side_scope_kfs =
        MergeUniqueKeyFrames(matched_side_range_kfs,
                             {},
                             pMap,
                             fixed_side_first_kf,
                             fixed_adjust_split_kf, access);
    if(fixed_side_scope_kfs.empty())
        fixed_side_scope_kfs = fixed_kfs;

    // Keep pose ownership and bridge/fuse input separate. The left side pose
    // scope must stay fixed, but loop-style fuse needs every old-side covisible
    // candidate it can read without crossing into the corrected current side.
    size_t matched_side_boundary_old_side_kept = 0;
    size_t matched_side_boundary_current_side_rejected = 0;
    for(KeyFrame* pBoundaryKF : matched_side_boundary_kfs)
    {
        if(!pBoundaryKF || access.Bad(pBoundaryKF) || access.Owner(pBoundaryKF) != pMap)
            continue;
        if(pBoundaryKF->mnId <= fixed_adjust_split_kf)
            ++matched_side_boundary_old_side_kept;
        else
            ++matched_side_boundary_current_side_rejected;
    }
    std::vector<KeyFrame*> matched_side_connected_kfs =
        MergeUniqueKeyFrames(fixed_side_scope_kfs,
                             matched_side_boundary_kfs,
                             pMap,
                             0,
                             fixed_adjust_split_kf, access);
    if(matched_side_connected_kfs.empty())
        matched_side_connected_kfs = fixed_side_scope_kfs;
    std::vector<MapPoint*> matched_side_connected_mps =
        CollectMapPointsFromKeyFrames(matched_side_connected_kfs, pMap, access);
    const size_t matched_side_raw_mps = matched_side_connected_mps.size();
    size_t matched_side_skipped_bad_or_null = 0;
    size_t matched_side_skipped_duplicate = 0;
    size_t matched_side_skipped_missing_ref = 0;
    size_t matched_side_skipped_ref_after_split = 0;
    matched_side_connected_mps =
        FilterMapPointsByReferenceSplit(matched_side_connected_mps,
                                        fixed_adjust_split_kf,
                                        &matched_side_skipped_bad_or_null,
                                        &matched_side_skipped_duplicate,
                                        &matched_side_skipped_missing_ref,
                                        &matched_side_skipped_ref_after_split, access);
    std::cout << "[TagSegmentCurrentSideSubgraph] execute=1"
              << " anchor_kf=" << pSplitCurrentKF->mnId
              << " anchor_frame=" << pSplitCurrentKF->mnFrameId
              << " kfs=" << current_side_subgraph_kfs.size()
              << " mps=" << current_side_subgraph_mps.size()
              << " first_kf=" << (current_side_subgraph_kfs.empty() ? 0 : current_side_subgraph_kfs.front()->mnId)
              << " last_kf=" << (current_side_subgraph_kfs.empty() ? 0 : current_side_subgraph_kfs.back()->mnId)
              << " sample_ids=[" << SummarizeKeyFrameIds(current_side_subgraph_kfs) << "]"
              << std::endl;
    std::cout << "[TagSegmentMatchedSideSubgraph] execute=1"
              << " anchor_kf=" << pMatchedKF->mnId
              << " anchor_frame=" << pMatchedKF->mnFrameId
              << " kfs=" << matched_side_connected_kfs.size()
              << " mps=" << matched_side_connected_mps.size()
              << " first_kf=" << (matched_side_connected_kfs.empty() ? 0 : matched_side_connected_kfs.front()->mnId)
              << " last_kf=" << (matched_side_connected_kfs.empty() ? 0 : matched_side_connected_kfs.back()->mnId)
              << " sample_ids=[" << SummarizeKeyFrameIds(matched_side_connected_kfs) << "]"
              << std::endl;
    std::cout << "[TagSegmentMatchedSideInputBuild] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " matched_kf=" << pMatchedKF->mnId
              << " fixed_adjust_split_kf=" << fixed_adjust_split_kf
              << " fixed_kfs=" << fixed_kfs.size()
              << " matched_side_range_kfs=" << matched_side_range_kfs.size()
              << " matched_side_boundary_kfs=" << matched_side_boundary_kfs.size()
              << " matched_side_boundary_old_side_kept="
              << matched_side_boundary_old_side_kept
              << " matched_side_boundary_current_side_rejected="
              << matched_side_boundary_current_side_rejected
              << " fixed_side_first_kf=" << fixed_side_first_kf
              << " fixed_pose_scope_kfs=" << fixed_side_scope_kfs.size()
              << " bridge_fuse_source_kfs=" << matched_side_connected_kfs.size()
              << " merged_kfs=" << matched_side_connected_kfs.size()
              << " raw_mps_from_merged_kfs=" << matched_side_raw_mps
              << " filtered_mps=" << matched_side_connected_mps.size()
              << " skipped_bad_or_null=" << matched_side_skipped_bad_or_null
              << " skipped_duplicate=" << matched_side_skipped_duplicate
              << " skipped_missing_ref=" << matched_side_skipped_missing_ref
              << " skipped_ref_after_split=" << matched_side_skipped_ref_after_split
              << " source_policy=separate_fixed_pose_scope_and_readonly_bridge_fuse_scope"
              << std::endl;

    const std::vector<KeyFrame*> first_tag_bridge_kfs =
        CollectTagObservationKeyFrames(plan, keyframes_by_id, plan.first_tag, false, access);
    std::vector<KeyFrame*> current_tag_bridge_kfs =
        CollectTagObservationKeyFrames(plan, keyframes_by_id, plan.current_tag, true, access);
    if(current_tag_bridge_kfs.empty())
        current_tag_bridge_kfs.push_back(pMainKF);
    std::cout << "[TagSegmentStrongScope] execute=1"
              << " first_tag_kfs=" << first_tag_bridge_kfs.size()
              << " current_tag_kfs=" << current_tag_bridge_kfs.size()
              << " current_ids=[" << SummarizeKeyFrameIds(current_tag_bridge_kfs) << "]"
              << std::endl;

    unsigned long first_current_tag_kf_id = std::numeric_limits<unsigned long>::max();
    for(KeyFrame* pKF : current_tag_bridge_kfs)
        if(pKF)
            first_current_tag_kf_id = std::min(first_current_tag_kf_id, pKF->mnId);
    const unsigned long current_side_min_kf =
        first_current_tag_kf_id == std::numeric_limits<unsigned long>::max() ?
            pMainKF->mnId : first_current_tag_kf_id;
    std::cout << "[TagSegmentRecoveryScopeRemoved] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " current_tag_min_kf=" << current_side_min_kf
              << " reason=transaction_handoff_only_no_recovery_scope"
              << std::endl;

    std::vector<KeyFrame*> stage_debug_kfs;
    for(KeyFrame* pKF : current_tag_bridge_kfs)
    {
        if(!pKF)
            continue;
        stage_debug_kfs.push_back(pKF);
    }
    if(pSplitCurrentKF)
        stage_debug_kfs.push_back(pSplitCurrentKF);
    for(KeyFrame* pKF : first_tag_bridge_kfs)
    {
        if(!pKF)
            continue;
        stage_debug_kfs.push_back(pKF);
    }
    std::sort(stage_debug_kfs.begin(), stage_debug_kfs.end(),
              [](KeyFrame* a, KeyFrame* b){ return a->mnId < b->mnId; });
    stage_debug_kfs.erase(std::unique(stage_debug_kfs.begin(), stage_debug_kfs.end()),
                          stage_debug_kfs.end());

    std::vector<KeyFrame*> optimized_scope_kfs;
    std::vector<KeyFrame*> propagation_scope_kfs;
    std::map<KeyFrame*, Sophus::SE3f> before_scope_poses;
    std::unordered_set<unsigned long> optimized_scope_ids;
    std::unordered_set<unsigned long> propagation_scope_ids;
    optimized_scope_kfs.reserve(adjust_kfs.size());
    auto cache_before_pose = [&](KeyFrame* pKF)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            return;
        before_scope_poses[pKF] = access.Pose(pKF);
    };
    auto add_optimized_kf = [&](KeyFrame* pKF)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            return;
        if(!optimized_scope_ids.insert(pKF->mnId).second)
            return;
        optimized_scope_kfs.push_back(pKF);
        cache_before_pose(pKF);
    };
    auto add_propagation_kf = [&](KeyFrame* pKF)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            return;
        if(optimized_scope_ids.find(pKF->mnId) != optimized_scope_ids.end())
            return;
        if(pKF->mnId <= pMainKF->mnId)
            return;
        if(!propagation_scope_ids.insert(pKF->mnId).second)
            return;
        propagation_scope_kfs.push_back(pKF);
        cache_before_pose(pKF);
    };
    for(KeyFrame* pKF : adjust_kfs)
        add_optimized_kf(pKF);
    for(KeyFrame* pKF : fixed_kfs)
        cache_before_pose(pKF);
    if(optimized_scope_kfs.empty())
    {
        add_optimized_kf(pMainKF);
    }

    for(KeyFrame* pKF : handoff_subgraph_kfs)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            continue;
        add_propagation_kf(pKF);
    }
    cache_before_pose(pMatchedKF);
    cache_before_pose(pMainKF);
    std::sort(propagation_scope_kfs.begin(), propagation_scope_kfs.end(),
              [](KeyFrame* a, KeyFrame* b){ return a->mnId < b->mnId; });

    std::cout << "[TagSegmentHandoffScope] execute=1"
              << " optimized_kfs=" << optimized_scope_kfs.size()
              << " propagation_kfs=" << propagation_scope_kfs.size()
              << " current_side_kfs=" << handoff_subgraph_kfs.size()
              << " first_current_tag_kf="
              << (first_current_tag_kf_id == std::numeric_limits<unsigned long>::max() ? 0 : first_current_tag_kf_id)
              << " ids=[" << SummarizeKeyFrameIds(propagation_scope_kfs) << "]"
              << std::endl;

    size_t protected_observation_kfs = 0;
    const std::vector<KeyFrame*> warp_scope_kfs =
        BuildProtectedWarpScope(optimized_scope_kfs, plan, &protected_observation_kfs, access);
    LogWarpScopeSummary("handoff", plan, protected_observation_kfs, warp_scope_kfs,
                        pMatchedKF, pMainKF, pMainKF);

    LoopClosing::KeyFrameAndPose corrected_sim3;
    LoopClosing::KeyFrameAndPose non_corrected_sim3;
    std::unordered_set<unsigned long> locally_corrected_mp_ids;
    std::vector<KeyFrame*> map_point_correction_scope_kfs;
    std::unordered_set<unsigned long> map_point_scope_ids;
    map_point_correction_scope_kfs.reserve(optimized_scope_kfs.size() +
                                           propagation_scope_kfs.size());
    auto add_map_point_scope_kf = [&](KeyFrame* pKF)
    {
        if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
            return;
        if(!map_point_scope_ids.insert(pKF->mnId).second)
            return;
        map_point_correction_scope_kfs.push_back(pKF);
    };
    for(KeyFrame* pKF : optimized_scope_kfs)
        add_map_point_scope_kf(pKF);
    for(KeyFrame* pKF : propagation_scope_kfs)
        add_map_point_scope_kf(pKF);
    std::sort(map_point_correction_scope_kfs.begin(), map_point_correction_scope_kfs.end(),
              [](KeyFrame* a, KeyFrame* b){ return a && b ? a->mnId < b->mnId : a < b; });

    double pose_apply_lock_sec = 0.0;
    double map_point_correction_total_sec = 0.0;
    {
        const auto lock_t0 = std::chrono::steady_clock::now();
        auto map_lock=access.WriteLock(pMap);
        Optimizer::ApplyTagLocalPoseWindowResult(
            optimized_scope_kfs,
            plan.optimization,
            plan.R_tagworld_from_s,
            plan.t_tagworld_from_s,
            plan.scale_tagworld_from_s, access);

        std::cout << "[TagSegmentWholeSegmentWarp] execute=0"
                  << " reason=transaction_corrected_pose_map_owns_final_shape"
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " from_kf=" << pMatchedKF->mnId
                  << " to_kf=" << pMainKF->mnId
                  << " skipped_kfs=" << warp_scope_kfs.size()
                  << std::endl;
        std::cout << "[TagSegmentCurrentSpanBridge] execute=0"
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " span="
                  << SummarizeObservationSpan(plan.current_observation_span)
                  << " reason=transaction_corrected_pose_map_owns_current_observation_span"
                  << std::endl;
        if(!plan.use_rotation_in_transfer)
        {
            std::cout << "[TagSegmentCurrentSpanPlanarize]"
                      << " execute=0"
                      << " plan_id=" << plan.plan_id
                      << " first_tag=" << plan.first_tag
                      << " current_tag=" << plan.current_tag
                      << " span=" << SummarizeObservationSpan(plan.current_observation_span)
                      << " endpoint_kf=" << pMainKF->mnId
                      << " planarized_kfs=0"
                      << " reason=disabled_preserve_current_tag_visual_handoff"
                      << std::endl;
        }

        for(KeyFrame* pKF : optimized_scope_kfs)
        {
            if(!pKF || access.Bad(pKF))
                continue;
            auto before_it = before_scope_poses.find(pKF);
            if(before_it != before_scope_poses.end())
                access.SetPreviousPose(pKF, before_it->second);
            if(result.corrected_poses.emplace(pKF->mnId, access.Pose(pKF)).second)
                ++result.corrected_kfs;
            else
                result.corrected_poses[pKF->mnId] = access.Pose(pKF);
        }

        int anchored_fixed_kfs = 0;
        for(KeyFrame* pKF : fixed_kfs)
        {
            if(!pKF || access.Bad(pKF) || access.Owner(pKF) != pMap)
                continue;
            auto before_it = before_scope_poses.find(pKF);
            if(before_it != before_scope_poses.end())
                access.SetPreviousPose(pKF, before_it->second);
            if(result.corrected_poses.emplace(pKF->mnId, access.Pose(pKF)).second)
                ++result.corrected_kfs;
            else
                result.corrected_poses[pKF->mnId] = access.Pose(pKF);
            if(before_it != before_scope_poses.end())
                result.non_corrected_poses[pKF->mnId] = before_it->second;
            ++anchored_fixed_kfs;
        }
        std::cout << "[TagSegmentFixedAnchorSyncScope] execute=1"
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " fixed_anchor_kfs=" << anchored_fixed_kfs
                  << " reason=include_fixed_side_in_frame_history_sync"
                  << std::endl;

        auto anchor_before_it = before_scope_poses.find(pMainKF);
        if(anchor_before_it != before_scope_poses.end())
        {
            int propagated_handoff_kfs = 0;
            if(!plan.use_rotation_in_transfer)
            {
                std::cout << "[TagSegmentPlanarPropagation] execute=0"
                          << " plan_id=" << plan.plan_id
                          << " first_tag=" << plan.first_tag
                          << " current_tag=" << plan.current_tag
                          << " reason=disabled_for_handoff_relative_se3_continuity"
                          << std::endl;
            }

            {
                const Sophus::SE3f Tcw_anchor_before = anchor_before_it->second;
                const Sophus::SE3f Twc_anchor_before = Tcw_anchor_before.inverse();
                const Sophus::SE3f Tcw_anchor_after = access.Pose(pMainKF);
                for(KeyFrame* pKF : propagation_scope_kfs)
                {
                    if(!pKF || access.Bad(pKF))
                        continue;
                    if(optimized_scope_ids.find(pKF->mnId) != optimized_scope_ids.end())
                        continue;
                    auto before_it = before_scope_poses.find(pKF);
                    if(before_it == before_scope_poses.end())
                        continue;

                    const Sophus::SE3f Tic_before =
                        before_it->second * Twc_anchor_before;
                    const Sophus::SE3f Tcw_after = Tic_before * Tcw_anchor_after;
                    access.SetPreviousPose(pKF, before_it->second);
                    access.SetPose(pKF, Tcw_after);
                    if(result.corrected_poses.emplace(pKF->mnId, access.Pose(pKF)).second)
                        ++result.corrected_kfs;
                    else
                        result.corrected_poses[pKF->mnId] = access.Pose(pKF);
                    result.non_corrected_poses[pKF->mnId] = before_it->second;
                    ++propagated_handoff_kfs;
                }
            }
            std::cout << "[TagSegmentHandoffPropagate] execute=1"
                      << " anchor_kf=" << pMainKF->mnId
                      << " use_rotation=" << (plan.use_rotation_in_transfer ? 1 : 0)
                      << " rotation_source=rigid_current_anchor_se3"
                      << " propagated_kfs=" << propagated_handoff_kfs
                      << std::endl;
        }
        else
        {
            std::cout << "[TagSegmentHandoffPropagate] execute=0"
                      << " reason=no_anchor_before_pose"
                      << " anchor_kf=" << pMainKF->mnId
                      << std::endl;
        }

        if(plan.online_map_update_enabled && plan.move_map_points)
        {
            const auto mp_t0 = std::chrono::steady_clock::now();
            const unsigned long max_ref_kf_id_for_ref_based =
                plan.current_kf != 0 ?
                    plan.current_kf :
                    (pMainKF ? pMainKF->mnId : 0);
            ApplyLoopStyleWindowCorrection(pMap,
                                           pMainKF,
                                           map_point_correction_scope_kfs,
                                           before_scope_poses,
                                           max_ref_kf_id_for_ref_based,
                                           &locally_corrected_mp_ids,
                                           &corrected_sim3,
                                           &non_corrected_sim3,
                                           result,
                                           true, prepared_connections.get(), plan.prepared_map.get(), access);
            map_point_correction_total_sec = SecondsSince(mp_t0);
        }

        pose_apply_lock_sec = SecondsSince(lock_t0);
    }
    std::cout << "[TagMapUpdateLockTiming] execute=1"
              << " stage=pose_apply_handoff"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " optimized_kfs=" << optimized_scope_kfs.size()
              << " propagation_kfs=" << propagation_scope_kfs.size()
              << " lock_sec=" << pose_apply_lock_sec
              << std::endl;

    if(!plan.online_map_update_enabled)
    {
        // R5 retains the exact keyframe pose stage, but none of the Chapter-VI writers.
        for(const auto& entry : before_scope_poses)
            if(result.corrected_poses.count(entry.first->mnId))
                result.non_corrected_poses[entry.first->mnId] = entry.second;
        PopulateTagSegmentCorrectionField(plan, result);
        result.applied = true;
        LogTrialMapDiagnostics(plan, result, pMap, staged_audit, access);
        std::cout << "[TagSegmentBAApply] execute=1"
                  << " plan_id=" << plan.plan_id
                  << " first_tag=" << plan.first_tag
                  << " current_tag=" << plan.current_tag
                  << " corrected_kfs=" << result.corrected_kfs
                  << " corrected_mps=0 move_map_points=0"
                  << " fuse_pass1_replaces=0 fuse_pass2_replaces=0 updated_connections=0"
                  << " essential_graph=0 online_map_update=0 keyframe_poses_written=1"
                  << " scope=R5_keyframe_pose_only" << std::endl;
        return true;
    }

    LogStagePoseDiagnostics("after_ba_window", stage_debug_kfs, before_scope_poses, pMainKF, access);
    LogPostApplyObservationPoseResiduals("handoff_after_apply", plan, keyframes_by_id, access);
    if(plan.move_map_points)
        LogStagePoseDiagnostics("after_ba_propagate", stage_debug_kfs, before_scope_poses, pMainKF, access);

    size_t skipped_cross_side_ref_mps = 0;
    size_t skipped_protected_local_ref_mps = 0;
    size_t skipped_missing_ref_mps = 0;
    size_t skipped_already_corrected_ref_mps = 0;
    const std::vector<MapPoint*> pure_current_side_ref_mps =
        CollectPureCurrentSideReferenceMapPoints(current_side_subgraph_mps,
                                                pMap,
                                                propagation_scope_ids,
                                                map_point_scope_ids,
                                                fixed_adjust_split_kf,
                                                locally_corrected_mp_ids,
                                                skipped_cross_side_ref_mps,
                                                skipped_protected_local_ref_mps,
                                                skipped_missing_ref_mps,
                                                skipped_already_corrected_ref_mps, access);
    std::cout << "[TagSegmentBARefMPCandidates] execute=1"
              << " total_current_side_mps=" << current_side_subgraph_mps.size()
              << " candidates=" << pure_current_side_ref_mps.size()
              << " skipped_cross_side=" << skipped_cross_side_ref_mps
              << " skipped_protected_local=" << skipped_protected_local_ref_mps
              << " skipped_missing_ref=" << skipped_missing_ref_mps
              << " skipped_already_corrected=" << skipped_already_corrected_ref_mps
              << std::endl;
    if(plan.move_map_points && !pure_current_side_ref_mps.empty())
    {
        ApplyReferenceKeyFrameMapPointCorrection(pMap,
                                                pMainKF,
                                                pure_current_side_ref_mps,
                                                before_scope_poses,
                                                locally_corrected_mp_ids,
                                                result, access);
    }

    const std::vector<KeyFrame*> valid_scope_kfs = FilterValidKeyFrames(current_side_subgraph_kfs, pMap, access);
    std::vector<MapPoint*> unified_current_side_mps =
        CollectMapPointsFromKeyFrames(valid_scope_kfs, pMap, access);
    LogTagSegmentMPDistributionAudit(plan,
                                     valid_scope_kfs,
                                     unified_current_side_mps,
                                     locally_corrected_mp_ids,
                                     fixed_adjust_split_kf, access);
    std::vector<MapPoint*> matched_side_fuse_mps = matched_side_connected_mps;
    if(matched_side_fuse_mps.empty())
        matched_side_fuse_mps = CollectMapPointsFromKeyFrames(fixed_kfs, pMap, access);

    LogMapPointAnchorSummary("matched_side_fuse_input", matched_side_fuse_mps, fixed_adjust_split_kf, access);
    const size_t cross_side_obs_before_fuse =
        LogCrossSideObservationSummary("before_fuse", valid_scope_kfs, fixed_adjust_split_kf, access);
    result.valid_scope_kfs = static_cast<int>(valid_scope_kfs.size());
    result.current_side_scope_kfs =
        static_cast<int>(current_side_subgraph_kfs.size());
    result.current_side_scope_mps =
        static_cast<int>(unified_current_side_mps.size());
    result.matched_side_scope_kfs =
        static_cast<int>(matched_side_connected_kfs.size());
    result.matched_side_scope_mps =
        static_cast<int>(matched_side_fuse_mps.size());
    result.cross_side_obs_before_fuse =
        static_cast<int>(cross_side_obs_before_fuse);

    const auto graph_ops_t0 = std::chrono::steady_clock::now();
    const int normalized_refs_before =
        NormalizeMapPointReferencesForMap(pMap, unified_current_side_mps, access);

    result.updated_connections += UpdateConnectionsForKeyFrames(valid_scope_kfs, prepared_connections.get(), access);
    result.fused_replacements_pass1 =
        SearchAndFuseCurrentPoses(valid_scope_kfs,
                                  matched_side_fuse_mps,
                                  &result.fused_replacement_pairs_pass1, plan.prepared_map.get(), access);
    result.fuse_pass1_status =
        FuseStatus(matched_side_fuse_mps, result.fused_replacements_pass1);
    const int normalized_refs_mid =
        NormalizeMapPointReferencesForMap(pMap, unified_current_side_mps, access);
    result.updated_connections += UpdateConnectionsForKeyFrames(valid_scope_kfs, prepared_connections.get(), access);
    const size_t cross_side_obs_after_fuse_pass1 =
        LogCrossSideObservationSummary("after_fuse_pass1", valid_scope_kfs, fixed_adjust_split_kf, access);
    result.cross_side_obs_after_fuse_pass1 =
        static_cast<int>(cross_side_obs_after_fuse_pass1);

    // The first fusion pass may add observations to these candidates. Refresh
    // their normals and depth ranges before the second pass.
    {
        auto map_lock=access.WriteLock(pMap);
        for(MapPoint* pMP : matched_side_fuse_mps)
        {
            if(!pMP || access.Bad(pMP) || access.Owner(pMP) != pMap)
                continue;
            if(access.Pending()) {
                // Keep this existing refresh BETWEEN the two fusion passes.
                TagMapWrites::FusionOperation operation{};
                operation.refresh_normal=pMP;
                access.Pending()->fusion_operations.push_back(std::move(operation));
            }
            pMP->UpdateNormalAndDepth(access);
        }
    }
    result.essential_graph_status = "removed";

    result.fused_replacements_pass2 =
        SearchAndFuseCurrentPoses(valid_scope_kfs,
                                  matched_side_fuse_mps,
                                  &result.fused_replacement_pairs_pass2, plan.prepared_map.get(), access);
    result.fuse_pass2_status =
        FuseStatus(matched_side_fuse_mps, result.fused_replacements_pass2);
    const int normalized_refs_after =
        NormalizeMapPointReferencesForMap(pMap, unified_current_side_mps, access);
    result.updated_connections += UpdateConnectionsForKeyFrames(valid_scope_kfs, prepared_connections.get(), access);
    const size_t cross_side_obs_after_fuse_pass2 =
        LogCrossSideObservationSummary("after_fuse_pass2", valid_scope_kfs, fixed_adjust_split_kf, access);
    result.cross_side_obs_after_fuse_pass2 =
        static_cast<int>(cross_side_obs_after_fuse_pass2);
    if (prepared_connections)
        std::cout << "[TagConnectionPublication] plan=" << plan.plan_id
                  << " rows=" << prepared_connections->rows
                  << " unchanged_slots=" << prepared_connections->unchanged
                  << " changed_slots=" << prepared_connections->changed << std::endl;
    if (plan.sim3_variant==1 && plan.move_map_points && access.Pending()) {
        if (!visual_ba) throw std::logic_error("Tag visual BA requires an explicit worker phase");
        TagVisualBundleAdjustment::ReadCorrectionInput(plan,pMap,result,access,*visual_ba);
    }
    NormalizeCorrectedMapPointIds(result);
    PopulateTagSegmentCorrectionField(plan, result);
    const size_t field_fuse_count =
        static_cast<size_t>(result.correction_field.fuse_pass1_replaces +
                            result.correction_field.fuse_pass2_replaces);
    std::cout << "[TagSegmentCorrectionFieldAudit] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " event=" << plan.event_policy
              << " field_before_poses=" << result.correction_field.before_poses.size()
              << " field_after_poses=" << result.correction_field.after_poses.size()
              << " field_corrected_kf_ids=" << result.correction_field.corrected_kf_ids.size()
              << " field_corrected_mp_ids=" << result.correction_field.corrected_mp_ids.size()
              << " field_fuse_pairs=" << result.correction_field.fuse_pairs.size()
              << " field_fuse_pass1_replaces=" << result.correction_field.fuse_pass1_replaces
              << " field_fuse_pass2_replaces=" << result.correction_field.fuse_pass2_replaces
              << " field_loop_connection_kfs=" << result.correction_field.loop_connection_kfs
              << " field_loop_connection_edges=" << result.correction_field.loop_connection_edges
              << " result_corrected_kfs=" << result.corrected_kfs
              << " result_corrected_mps=" << result.corrected_mps
              << " result_corrected_mp_ids=" << result.corrected_mp_ids.size()
              << " result_fuse_replacements="
              << (result.fused_replacements_pass1 + result.fused_replacements_pass2)
              << " result_loop_connection_kfs=" << result.loop_connection_kfs
              << " result_loop_connection_edges=" << result.loop_connection_edges
              << " pose_count_match="
              << (result.correction_field.after_poses.size() == result.corrected_poses.size() ? 1 : 0)
              << " non_corrected_count_match="
              << (result.correction_field.before_poses.size() == result.non_corrected_poses.size() ? 1 : 0)
              << " corrected_kf_count_match="
              << (result.correction_field.corrected_kf_ids.size() == result.corrected_poses.size() ? 1 : 0)
              << " corrected_mp_id_count_match="
              << (result.correction_field.corrected_mp_ids.size() == result.corrected_mp_ids.size() ? 1 : 0)
              << " fuse_pair_count_match="
              << (result.correction_field.fuse_pairs.size() == field_fuse_count ? 1 : 0)
              << " loop_connection_count_match="
              << ((result.correction_field.loop_connection_kfs == result.loop_connection_kfs &&
                   result.correction_field.loop_connection_edges == result.loop_connection_edges) ? 1 : 0)
              << " essential_graph="
              << (result.correction_field.essential_graph_optimized ? 1 : 0)
              << " essential_graph_status=" << result.correction_field.essential_graph_status
              << " reason=tag_segment_result_normalized_to_correction_field"
              << std::endl;
    LogTagLoopOverlapEdgeAudit(plan, pMap, result, access);
    LogTrialMapDiagnostics(plan,result,pMap,staged_audit, access);
    std::cout << "[TagMapUpdateLockTiming] execute=1"
              << " stage=fuse_connections_total"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " valid_scope_kfs=" << valid_scope_kfs.size()
              << " current_side_mps=" << unified_current_side_mps.size()
              << " matched_side_mps=" << matched_side_fuse_mps.size()
              << " map_point_correction_total_sec="
              << map_point_correction_total_sec
              << " total_sec=" << SecondsSince(graph_ops_t0)
              << std::endl;

    double final_big_change_lock_sec = 0.0;
    {
        const auto lock_t0 = std::chrono::steady_clock::now();
        auto map_lock=access.WriteLock(pMap);
        if (!access.Pending()) {
            pMap->InformNewBigChange();
            pMap->IncreaseChangeIndex();
        }
        final_big_change_lock_sec = SecondsSince(lock_t0);
    }
    std::cout << "[TagMapUpdateLockTiming] execute=1"
              << " stage=final_big_change"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " lock_sec=" << final_big_change_lock_sec
              << std::endl;

    result.applied = true;
    std::cout << "[TagSegmentBAApply] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " first_kf=" << plan.first_kf
              << " current_kf=" << plan.current_kf
              << " corrected_kfs=" << result.corrected_kfs
              << " corrected_mps=" << result.corrected_mps
              << " ref_based_corrected_mps="
              << result.ref_based_corrected_mps
              << " observer_fallback_corrected_mps="
              << result.observer_fallback_corrected_mps
              << " move_map_points=" << (plan.move_map_points ? 1 : 0)
              << " corrected_scope_kfs=" << valid_scope_kfs.size()
              << " current_side_scope_kfs=" << current_side_subgraph_kfs.size()
              << " current_side_scope_mps=" << unified_current_side_mps.size()
              << " matched_kf=" << pMatchedKF->mnId
              << " matched_side_scope_kfs=" << matched_side_connected_kfs.size()
              << " matched_side_scope_mps=" << matched_side_fuse_mps.size()
              << " normalized_mp_refs=" << (normalized_refs_before + normalized_refs_mid + normalized_refs_after)
              << " fuse_pass1_replaces=" << result.fused_replacements_pass1
              << " fuse_pass2_replaces=" << result.fused_replacements_pass2
              << " updated_connections=" << result.updated_connections
              << " essential_graph=" << (result.essential_graph_optimized ? 1 : 0)
              << std::endl;
    std::cout << "[TagCorrectionTransactionResult] execute=1"
              << " plan_id=" << plan.plan_id
              << " first_tag=" << plan.first_tag
              << " current_tag=" << plan.current_tag
              << " event=" << plan.event_policy
              << " corrected_pose_map=" << result.corrected_poses.size()
              << " non_corrected_pose_map=" << result.non_corrected_poses.size()
              << " corrected_sim3=" << result.corrected_sim3_entries
              << " non_corrected_sim3=" << result.non_corrected_sim3_entries
              << " corrected_mps=" << result.corrected_mps
              << " corrected_mp_ids=" << result.corrected_mp_ids.size()
              << " ref_based_corrected_mps="
              << result.ref_based_corrected_mps
              << " observer_fallback_corrected_mps="
              << result.observer_fallback_corrected_mps
              << " valid_scope_kfs=" << result.valid_scope_kfs
              << " current_side_scope_kfs=" << result.current_side_scope_kfs
              << " current_side_scope_mps=" << result.current_side_scope_mps
              << " matched_side_scope_kfs=" << result.matched_side_scope_kfs
              << " matched_side_scope_mps=" << result.matched_side_scope_mps
              << " fuse_pass1_replaces=" << result.fused_replacements_pass1
              << " fuse_pass1_status=" << result.fuse_pass1_status
              << " fuse_pass2_replaces=" << result.fused_replacements_pass2
              << " fuse_pass2_status=" << result.fuse_pass2_status
              << " cross_side_obs_before_fuse="
              << result.cross_side_obs_before_fuse
              << " cross_side_obs_after_fuse_pass1="
              << result.cross_side_obs_after_fuse_pass1
              << " cross_side_obs_after_fuse_pass2="
              << result.cross_side_obs_after_fuse_pass2
              << " loop_connection_kfs=" << result.loop_connection_kfs
              << " loop_connection_edges=" << result.loop_connection_edges
              << " essential_graph="
              << (result.essential_graph_optimized ? 1 : 0)
              << " essential_graph_status="
              << result.essential_graph_status
              << " recovery_scope_removed=1"
              << " note=transaction_output_only"
              << std::endl;
    return true;
}

} // namespace ORB_SLAM3
