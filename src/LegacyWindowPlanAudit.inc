bool TagSegmentOptimizer::BuildLegacyPlanForAudit(const Input& input,
                                    Map* pMap,
                                    bool* pbStopFlag,
                                    uint64_t plan_id,
                                    TagSegmentTransactionPlan& plan,
                                    Result& result)
{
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
    const bool is_pair_transfer_case =
        input.first_tag >= 0 &&
        input.current_tag >= 0 &&
        input.first_tag != input.current_tag;
    const bool used_tag_span_relation_transfer =
        BuildTransferredTagSpanRelationOverrides(
            input, pbStopFlag, initial_pose_overrides_tagworld);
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

    const std::vector<TagLocalWindowLoopEdgeConstraint>
        loop_edge_constraints =
            BuildTagLoopEdgeRelativeConstraints(input, pMap, plan_id);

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

