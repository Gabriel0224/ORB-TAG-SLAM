// Included inside TagSegmentOptimizer's anonymous namespace to reuse the unchanged ranging solver.
void LogTagWindowPoseSnapshot(const TagSegmentOptimizer::Input& input,uint64_t plan_id,
                              const char* state,const TagKeyframePoseMap& values,
                              bool include_fixed_geometry=false)
{
    if(input.sim3_audit_directory.empty()) return;
    std::ofstream out(input.sim3_audit_directory+"/window_pose_snapshots.csv",std::ios::app);
    if(!out) throw std::runtime_error("Cannot write original window pose snapshots");
    if(out.tellp()==0)
        out<<"plan_id,variant,state,kf,frame,timestamp,middle,right,cx,cy,cz,qx,qy,qz,qw\n";
    std::map<unsigned long,KeyFrame*> frames;
    for(const auto& group:{input.window_kfs,input.adjust_kfs,input.fixed_kfs})
        for(KeyFrame* kf:group) if(kf && !kf->isBad()) frames[kf->mnId]=kf;
    for(const auto& row:frames) {
        const auto found=values.find(row.first);
        if(found==values.end() && !include_fixed_geometry) continue;
        const auto pose=found!=values.end() ? found->second:
            ResolveTagWorldPose(row.second,input.fixed_pose_overrides_tagworld,
                input.R_tagworld_from_s,input.t_tagworld_from_s,input.scale_tagworld_from_s);
        const auto c=pose.inverse().translation(); const auto q=pose.rotation();
        const bool middle=row.first>input.first_anchor_last_kf &&
            row.first<input.current_observation_span.start_kf_id;
        out<<std::setprecision(17)<<plan_id<<','<<input.sim3_variant<<','<<state<<','<<row.first
           <<','<<row.second->mnFrameId<<','<<row.second->mTimeStamp<<','<<middle<<','
           <<IsWithinObservationSpan(row.first,input.current_observation_span)<<','
           <<c.x()<<','<<c.y()<<','<<c.z()<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<'\n';
    }
}

void TransferBracketedObservationGaps(const TagSegmentOptimizer::Input& input,
                                     const std::map<unsigned long, KeyFrame*>& kfs,
                                     const std::set<unsigned long>& measured_targets,
                                     const TagKeyframePoseMap& before, double scene_scale,
                                     TagKeyframePoseMap& geometric, uint64_t plan_id)
{
    const auto& span = input.current_observation_span;
    std::set<unsigned long> observed, anchors;
    for(const auto& observation : input.observations) {
        const auto id = observation.keyframe_id;
        if(observation.tag_id != input.current_tag || !IsWithinObservationSpan(id, span))
            continue;
        observed.insert(id);
        if(measured_targets.count(id) && kfs.count(id))
            anchors.insert(id);
    }

    std::ofstream observations(input.sim3_audit_directory + "/bracket_observations.csv", std::ios::app);
    std::ofstream gaps(input.sim3_audit_directory + "/bracketed_gaps.csv", std::ios::app);
    if(!observations || !gaps)
        throw std::runtime_error("Cannot write bracketed observation audit");
    if(observations.tellp() == 0)
        observations << "plan,current_tag,kf,frame,t,observed,accepted_range\n";
    if(gaps.tellp() == 0)
        gaps << "plan,first_tag,current_tag,kf,t,left_kf,left_t,right_kf,right_t,weight,scene_scale,"
                "before_e,before_n,before_z,target_e,target_n,target_z\n";
    observations << std::setprecision(17);
    gaps << std::setprecision(17);

    for(auto it = kfs.lower_bound(span.start_kf_id); it != kfs.end() && it->first <= span.end_kf_id; ++it) {
        const auto id = it->first;
        const double time = it->second->mTimeStamp;
        observations << plan_id << ',' << input.current_tag << ',' << id << ',' << it->second->mnFrameId
                     << ',' << time << ',' << observed.count(id) << ',' << anchors.count(id) << '\n';
        if(observed.count(id))
            continue;
        const auto next = anchors.upper_bound(id);
        if(next == anchors.begin() || next == anchors.end())
            continue;
        const auto left = *std::prev(next), right = *next;
        const double left_time = kfs.at(left)->mTimeStamp, right_time = kfs.at(right)->mTimeStamp;
        if(!(left_time < time && time < right_time))
            continue;
        const double weight = (time - left_time) / (right_time - left_time);
        const auto& original = before.at(id);
        const Eigen::Vector3d original_center = original.inverse().translation();
        // Rotate each original visual displacement into its endpoint's corrected world frame.
        auto world_rotation = [&](unsigned long anchor) -> Eigen::Quaterniond {
            return (geometric.at(anchor).rotation().conjugate() * before.at(anchor).rotation()).normalized();
        };
        auto center_from = [&](unsigned long anchor, const Eigen::Quaterniond& rotation) -> Eigen::Vector3d {
            const Eigen::Vector3d offset = original_center - before.at(anchor).inverse().translation();
            return geometric.at(anchor).inverse().translation() + scene_scale * (rotation * offset);
        };
        const auto left_rotation = world_rotation(left), right_rotation = world_rotation(right);
        const Eigen::Vector3d center = (1.0-weight)*center_from(left, left_rotation)
                                       + weight*center_from(right, right_rotation);
        const Eigen::Quaterniond rotation =
            (original.rotation() * left_rotation.slerp(weight, right_rotation).conjugate()).normalized();
        if(!center.allFinite() || !rotation.coeffs().allFinite())
            throw std::runtime_error("Nonfinite bracketed visual pose");
        geometric[id] = g2o::SE3Quat(rotation, -(rotation * center));
        gaps << plan_id << ',' << input.first_tag << ',' << input.current_tag << ',' << id << ',' << time
             << ',' << left << ',' << left_time << ',' << right << ',' << right_time << ',' << weight
             << ',' << scene_scale << ',' << original_center.x() << ',' << original_center.y() << ',' << original_center.z()
             << ',' << center.x() << ',' << center.y() << ',' << center.z() << '\n';
    }
}

void CaptureWindowPlan(const TagSegmentOptimizer::Input& input, Map* map, uint64_t plan_id,
                       const WindowSim3Trial::Problem& problem, TagSegmentTransactionPlan& plan)
{
    plan.plan_id=plan_id; plan.map_id=map->GetId(); plan.map_change_index=map->GetMapChangeIndex();
    plan.first_tag=input.first_tag; plan.current_tag=input.current_tag;
    plan.first_kf=input.first_kf; plan.first_anchor_last_kf=input.first_anchor_last_kf;
    plan.current_kf=input.current_kf; plan.main_kf=input.main_kf; plan.matched_kf=input.matched_kf;
    plan.first_frame=input.first_frame; plan.current_frame=input.current_frame;
    plan.active_tags=input.active_tags; plan.first_tag_observations=input.first_tag_observations;
    plan.current_tag_observations=input.current_tag_observations; plan.event_policy=input.event_policy;
    plan.move_map_points=input.move_map_points; plan.use_rotation_in_transfer=input.use_rotation_in_transfer;
    plan.use_tag_orientation_in_anchor=input.use_tag_orientation_in_anchor;
    plan.use_corner_observations_in_ba=input.use_corner_observations_in_ba;
    plan.used_tag_span_relation_transfer=true; plan.R_tagworld_from_s=input.R_tagworld_from_s;
    plan.t_tagworld_from_s=input.t_tagworld_from_s; plan.scale_tagworld_from_s=input.scale_tagworld_from_s;
    plan.first_observation_span=input.first_observation_span; plan.current_observation_span=input.current_observation_span;
    plan.fixed_pose_overrides_tagworld=input.fixed_pose_overrides_tagworld;
    plan.observations=input.observations;
    plan.sim3_variant=input.sim3_variant;
    plan.trial_audit_directory=input.sim3_audit_directory;
    for(const auto& n:problem.nodes) { plan.adjust_kf_ids.push_back(n.id); plan.window_kf_ids.push_back(n.id); }
}

bool BuildSim3TrialPlan(const TagSegmentOptimizer::Input& input, Map* map,
                       bool* stop, uint64_t plan_id, TagKeyframePoseMap& geometric,
                       const TagKeyframePoseMap& before,
                       TagSegmentTransactionPlan& plan, TagSegmentOptimizer::Result& result,
                       double unchanged_post_scene_scale,
                       const std::set<unsigned long>& measured_current_kfs, JointCornerJob* worker_job)
{
    using namespace WindowSim3Trial;
    const auto started = std::chrono::steady_clock::now();
    const bool strict=input.sim3_variant==1;
    const bool geometry_only=input.sim3_variant==3;
    const bool joint=input.joint_corner_seed!="off";
    const bool guarded=strict || geometry_only;
    auto cancelled=[&](const char* stage) {
        return TagSegmentOptimizer::CancelSim3Plan(plan_id,stage,input.sim3_audit_directory,plan,result);
    };
    auto require_finite_solver=[&](const Solution& solution) {
        if(!solution.finite || !solution.audit.finite_trials || solution.audit.linear_failures ||
           solution.audit.reason==StopReason::StructureFailure ||
           solution.audit.reason==StopReason::LinearFailure || solution.audit.reason==StopReason::Nonfinite)
            throw std::runtime_error("Sim3 solver failed; not an expected cancellation");
    };
    if(guarded && stop && *stop) return cancelled("before_problem");
    if(!map || geometric.empty() || input.sim3_audit_directory.empty())
        throw std::runtime_error("Sim3 trial requires a complete ranging seed and audit directory");
    std::map<unsigned long, KeyFrame*> kfs;
    for(const auto& group : {input.window_kfs,input.adjust_kfs,input.fixed_kfs})
        for(KeyFrame* kf : group)
            if(kf && !kf->isBad() && kf->GetMap()==map) kfs[kf->mnId]=kf;
    const unsigned long left = input.first_anchor_last_kf;
    const unsigned long right = input.current_observation_span.end_kf_id;
    if(!kfs.count(left) || !kfs.count(right) || !geometric.count(right))
        throw std::runtime_error("Sim3 trial missing boundary keyframe");
    const bool first = input.event_policy=="first_extended_segment";
    auto raw_pose = [&](KeyFrame* kf) {
        return before.at(kf->mnId);
    };
    auto seed_pose = [&](KeyFrame* kf) {
        auto it=geometric.find(kf->mnId);
        if(it!=geometric.end()) return it->second;
        return ResolveTagWorldPose(kf,input.fixed_pose_overrides_tagworld,
                                  input.R_tagworld_from_s,input.t_tagworld_from_s,
                                  input.scale_tagworld_from_s);
    };
    const auto lb=raw_pose(kfs.at(left)).inverse().translation();
    const auto rb=raw_pose(kfs.at(right)).inverse().translation();
    const auto la=seed_pose(kfs.at(left)).inverse().translation();
    const auto ra=seed_pose(kfs.at(right)).inverse().translation();
    const double lambda_post=guarded ? unchanged_post_scene_scale:
        (ra-la).head<2>().norm()/(rb-lb).head<2>().norm();
    if(!std::isfinite(lambda_post) || lambda_post<=1e-9)
        throw std::runtime_error("Sim3 trial has degenerate endpoint scale");
    if(strict)
        TransferBracketedObservationGaps(input, kfs, measured_current_kfs, before,
                                       lambda_post, geometric, plan_id);
    Problem problem;
    problem.height_sigma=input.height_prior_sigma_m;
    std::map<unsigned long,size_t> indices;
    for(const auto& row:kfs) {
        Node n; n.id=row.first; n.timestamp=row.second->mTimeStamp;
        n.before=Pose(raw_pose(row.second)); n.geometric=Pose(seed_pose(row.second));
        n.target=n.geometric;
        n.right=IsWithinObservationSpan(n.id,input.current_observation_span);
        n.middle=n.id>left && n.id<input.current_observation_span.start_kf_id;
        const bool left_span=IsWithinObservationSpan(n.id,input.first_observation_span);
        if(!first && n.id<=left) {
            // Preserve the already accepted left context, including KL's scale and orientation.
            n.fixed=true; n.target=Pose(seed_pose(row.second),1);
        }
        if(n.right && input.sim3_variant==1) {
            n.fixed=true; n.target=Pose(seed_pose(row.second),1/lambda_post);
        }
        if((n.right && input.sim3_variant==2) || (first && left_span))
            n.position_prior=true;
        n.fixed_scale=first && n.id==kfs.begin()->first;
        if(n.fixed_scale) n.geometric=Pose(Rigid(n.geometric),1);
        for(const auto& obs:input.observations) if(obs.keyframe_id==n.id &&
            obs.has_observed_camera_z_tagworld && input.height_prior_enabled) {
            n.height_prior=true; n.height=obs.observed_camera_z_tagworld;
            n.height_axis=input.height_prior_axis_tagworld; break;
        }
        indices[n.id]=problem.nodes.size(); problem.nodes.push_back(n);
    }
    if(guarded) MidOnly::Configure(problem,left,right,lambda_post);
    LogTagWindowPoseSnapshot(input,plan_id,"before",before);
    LogTagWindowPoseSnapshot(input,plan_id,"geometric",geometric,true);
    std::set<std::pair<unsigned long,unsigned long> > inserted;
    auto add_link=[&](unsigned long i,unsigned long j,const char* kind) {
        if(i==j || !indices.count(i) || !indices.count(j)) return;
        const auto key=std::minmax(i,j);
        if(!inserted.insert(key).second) return;
        Link e; e.i=i; e.j=j; e.kind=kind;
        e.measurement=problem.nodes[indices.at(i)].before*problem.nodes[indices.at(j)].before.inverse();
        problem.links.push_back(e);
    };
    // Guarded windows use temporal and strong covisibility edges only.
    if(!guarded) for(const auto& row:kfs) {
        KeyFrame* parent=row.second->GetParent();
        if(parent) add_link(row.first,parent->mnId,"tree");
    }
    for(auto it=std::next(kfs.begin());it!=kfs.end();++it)
        add_link(std::prev(it)->first,it->first,"temporal");
    for(const auto& row:kfs)
        for(KeyFrame* other:row.second->GetCovisiblesByWeight(100))
            if(other && !other->isBad()) add_link(row.first,other->mnId,"covisibility");
    if(first && input.sim3_variant==2) {
        std::vector<Eigen::Vector3d,Eigen::aligned_allocator<Eigen::Vector3d> > centers;
        for(const auto& n:problem.nodes) if(n.position_prior) centers.push_back(Center(n.target));
        if(centers.size()<3) throw std::runtime_error("Sim3 first extension has insufficient position anchors");
        Eigen::Matrix<double,3,Eigen::Dynamic> a(3,centers.size());
        for(size_t k=0;k<centers.size();++k) a.col(k)=centers[k];
        a.colwise()-=a.rowwise().mean().eval();
        Eigen::JacobiSVD<Eigen::Matrix<double,3,Eigen::Dynamic> > svd(a,Eigen::ComputeFullU);
        if(svd.singularValues()[1]<=1e-6*svd.singularValues()[0]) {
            problem.twist_gauge=true; problem.gauge_id=kfs.begin()->first;
            problem.gauge_axis=svd.matrixU().col(0);
            problem.gauge_rotation=problem.nodes.front().before.rotation().toRotationMatrix();
        }
    }
    std::cout << std::setprecision(17) << "[Sim3WindowDefinition] plan_id=" << plan_id
              << " variant=" << input.sim3_variant << " nodes=" << problem.nodes.size()
              << " edges=" << problem.links.size() << " first_extension=" << first
              << " lambda_post=" << lambda_post << " vertex_right_scale=" << 1/lambda_post
              << " position_information=" << problem.position_information
              << " height_sigma=" << problem.height_sigma << " twist_gauge=" << problem.twist_gauge
              << " method=" << (input.joint_corner_seed=="range_shared_init" ? "four_corner_position_with_fixed_slam_rotation" :
                                  (input.joint_corner_seed=="range_only" ? "fixed_rotation_four_corner_range" :
                                   (joint ? "joint_survey_corners" : (strict ? "V2_mid_only":(geometry_only ? "geometry_only":"experimental")))))
              << " production_seed=" << (guarded ? "geometric":"pre_correction")
              << " relative_source=pre_correction iterations_requested=" << (joint && input.joint_corner_seed!="range_only" && input.joint_corner_seed!="range_shared_init" ? 80 : 20) << std::endl;
    std::ofstream corrections(input.sim3_audit_directory+"/corrections.csv",std::ios::app);
    std::ofstream poses(input.sim3_audit_directory+"/correction_poses.csv",std::ios::app);
    if(!corrections || !poses) throw std::runtime_error("Cannot open Sim3 audit files");
    Solution primary;
    if(joint) {
        problem.span={input.first_observation_span.start_kf_id, left,
                      input.current_observation_span.start_kf_id, right, first};
        std::set<std::pair<unsigned long,int>> seen;
        for(const auto& observation:input.observations) {
            const auto id=observation.keyframe_id;
            const bool on_left=observation.tag_id==input.first_tag && IsWithinObservationSpan(id,input.first_observation_span);
            const bool on_right=observation.tag_id==input.current_tag && IsWithinObservationSpan(id,input.current_observation_span);
            if((!on_left && !on_right) || !kfs.count(id) || !seen.emplace(id,observation.tag_id).second) continue;
            auto* camera=kfs.at(id)->mpCamera;
            if(!camera || camera->GetType()!=GeometricCamera::CAM_PINHOLE)
                throw std::runtime_error("Joint corner model requires rectified pinhole measurements");
            SurveyView view;
            view.id=id; view.left=on_left; view.tag=observation.tag_id;
            view.world=observation.points_tagworld; view.image=observation.observations_px;
            for(int k=0;k<4;++k) view.intrinsic[k]=camera->getParameter(k);
            problem.survey.push_back(view);
        }
        JointCornerJob synchronous;
        JointCornerJob& job=worker_job ? *worker_job : synchronous;
        CaptureWindowPlan(input, map, plan_id, problem, plan);
        job.seed=input.joint_corner_seed;
        job.pitch_noise_radius_px=input.joint_pitch_noise_radius_px;
        job.world_up=input.height_prior_axis_tagworld;
        job.max_error_px=input.max_final_rmse_px;
        job.min_inlier_ratio=input.min_inlier_ratio;
        for(const auto& row:kfs) job.frame_ids.emplace(row.first, row.second->mnFrameId);
        if(worker_job) {
            plan.worker_big_change=map->GetLastBigChangeIdx();
            for(const auto& row:kfs) plan.worker_source_poses.emplace(row.first,row.second->GetPose());
            if(!first) for(const auto& row:kfs)
                if(row.first<=left) plan.worker_fixed_poses.emplace(row.first,row.second->GetPose());
            for(const auto& link:problem.links)
                plan.worker_source_edges.insert(std::minmax(link.i,link.j));
        }
        job.graph=std::move(problem);
        if(worker_job) {
            result.build_outcome=TagSegmentOptimizer::BuildOutcome::Prepared;
            return true;
        }
        job.plan=std::move(plan);
        if(!job.Solve(stop)) {
            if(stop && *stop) return cancelled("joint_optimization");
            return false;
        }
        plan=std::move(job.plan);
        result.optimization=plan.optimization;
        result.optimized_scene_scales=plan.optimized_scene_scales;
        result.ok=true;
        result.build_outcome=TagSegmentOptimizer::BuildOutcome::Ready;
        return true;
    }
    if(geometry_only) {
        Dump(problem,input.sim3_audit_directory+"/window_"+std::to_string(plan_id)+"_geometry_only.txt");
        for(const auto& n:problem.nodes) primary.poses[n.id]=n.fixed ? n.target:n.geometric;
        primary.finite=true;
        std::cout<<"[Sim3WindowGeometryOnly] plan_id="<<plan_id
            <<" optimization_requested=0 solver_calls=0 stop=not_applicable"<<std::endl;
    }
    for(int pass=0;!joint && !geometry_only && pass<(input.sim3_variant==2 ? 2:1);++pass) {
        Dump(problem,input.sim3_audit_directory+"/window_"+std::to_string(plan_id)+"_pass_"+std::to_string(pass)+".txt");
        const auto mode=strict ? SolverMode::StrictV1:SolverMode::Unchanged;
        if(strict && stop && *stop) return cancelled("before_raw");
        const Solution raw=Solve(problem,false,stop,mode);
        if(strict) AppendSolverAudit(input.sim3_audit_directory,plan_id,pass,0,raw);
        if(strict) require_finite_solver(raw);
        if(strict && ((stop && *stop) || raw.audit.reason==StopReason::ExternalStop))
            return cancelled("after_raw");
        const Solution seeded=Solve(problem,true,stop,mode);
        if(strict) AppendSolverAudit(input.sim3_audit_directory,plan_id,pass,1,seeded);
        if(strict) require_finite_solver(seeded);
        if(strict && ((stop && *stop) || seeded.audit.reason==StopReason::ExternalStop))
            return cancelled("after_geometric");
        if(!raw.finite || !seeded.finite || (!strict && stop && *stop))
            throw std::runtime_error("Sim3 solver failed or was interrupted");
        if(strict && (!CanApplyV1(raw) || !CanApplyV1(seeded))) {
            std::cout<<"[Sim3WindowRefused] plan_id="<<plan_id<<" pass="<<pass
                <<" raw_reason="<<StopReasonName(raw.audit.reason)<<" seed_reason="<<StopReasonName(seeded.audit.reason)
                <<" map_update_applied=0"<<std::endl;
            throw std::runtime_error("V1 window did not converge for both seeds; refusing map application");
        }
        double max_center=0,max_rotation=0,max_scale=0;
        for(const auto& n:problem.nodes) {
            const auto& a=raw.poses.at(n.id); const auto& b=seeded.poses.at(n.id);
            max_center=std::max(max_center,(Center(a)-Center(b)).norm());
            max_rotation=std::max(max_rotation,Eigen::AngleAxisd(a.rotation().toRotationMatrix()*
                b.rotation().toRotationMatrix().transpose()).angle()*180/M_PI);
            max_scale=std::max(max_scale,std::abs(a.scale()-b.scale()));
        }
        if(strict && (!std::isfinite(max_center) || max_center>=0.1)) {
            std::cout<<"[Sim3WindowRefused] plan_id="<<plan_id<<" pass="<<pass
                <<" reason=seed_inconsistency max_center_m="<<max_center<<" map_update_applied=0"<<std::endl;
            throw std::runtime_error("V2 seed centers differ by at least 0.1 m; refusing map application");
        }
        primary=strict ? seeded:raw;
        std::cout << "[Sim3WindowSolve] plan_id=" << plan_id << " pass=" << pass
                  << " initial_cost=" << primary.initial_cost << " final_cost=" << primary.final_cost
                  << " iterations=" << primary.iterations << " solve_s=" << primary.elapsed_s
                  << " audit_solve_s=" << (strict ? raw.elapsed_s:seeded.elapsed_s) << " seed_difference_m=" << max_center
                  << " seed_difference_deg=" << max_rotation << " seed_difference_scale=" << max_scale
                  << " converged_seeds=" << (max_center<=1e-4 && max_rotation<=1e-3 && max_scale<=1e-5)
                  << " similarity_mean_m=" << primary.similarity_mean_m
                  << " similarity_max_m=" << primary.similarity_max_m
                  << " degenerate_similarity=" << (primary.similarity_max_m<=1e-4) << std::endl;
        if(strict) std::cout<<"[Sim3WindowConvergence] plan_id="<<plan_id<<" pass="<<pass
            <<" raw_stop="<<StopReasonName(raw.audit.reason)<<" seeded_stop="<<StopReasonName(seeded.audit.reason)
            <<" raw_gradient="<<raw.audit.normalized_gradient<<" seeded_gradient="<<seeded.audit.normalized_gradient
            <<" threshold=1e-6 certified="<<(CanApplyV1(raw) && CanApplyV1(seeded))<<std::endl;
        for(const auto& kind:primary.initial_costs)
            std::cout << "[Sim3WindowCost] plan_id=" << plan_id << " pass=" << pass
                      << " kind=" << kind.first << " initial=" << kind.second
                      << " final=" << primary.final_costs.at(kind.first) << std::endl;
        corrections << std::setprecision(17) << plan_id << ',' << pass << ',' << input.sim3_variant
                    << ',' << input.first_tag << ',' << input.current_tag << ',' << primary.initial_cost
                    << ',' << primary.final_cost << ',' << primary.iterations << ',' << primary.elapsed_s
                    << ',' << (strict ? raw.elapsed_s:seeded.elapsed_s) << ',' << max_center << ',' << max_rotation << ','
                    << max_scale << ',' << primary.similarity_mean_m << ',' << primary.similarity_max_m << '\n';
        if(input.sim3_variant==2 && pass==0) {
            TagKeyframePoseMap optimized_right;
            for(const auto& n:problem.nodes) if(n.right) optimized_right[n.id]=Rigid(primary.poses.at(n.id));
            std::vector<KeyFrame*> span;
            TagLocalWindowObservationVector observations;
            TagKeyframePoseMap initial,targets;
            Optimizer::TagLocalWindowOptimizationResult ranging;
            if(!BuildCurrentSpanBootstrapTargets(input,stop,span,observations,initial,targets,
                                                 ranging,&optimized_right))
                throw std::runtime_error("V2 reranging failed");
            for(auto& n:problem.nodes) if(n.right) {
                if(!targets.count(n.id)) throw std::runtime_error("V2 reranging missed a right keyframe");
                n.target=Pose(targets.at(n.id));
            }
        }
    }
    if(guarded && stop && *stop) return cancelled("before_plan");
    result.optimization.optimized_keyframe_poses.clear();
    for(const auto& n:problem.nodes) {
        const auto& optimized=primary.poses.at(n.id);
        result.optimization.optimized_keyframe_poses[n.id]=
            geometry_only || (strict && !joint && !n.middle) ? seed_pose(kfs.at(n.id)):Rigid(optimized);
        if(!geometry_only) result.optimized_scene_scales[n.id]=1/optimized.scale();
        const auto b=Rigid(n.before); const auto a=Rigid(optimized);
        poses << std::setprecision(17) << plan_id << ',' << n.id << ',' << n.timestamp << ','
              << n.middle << ',' << n.right << ',' << optimized.scale();
        for(const auto& p:{b,a}) {
            const auto c=p.inverse().translation(); const auto q=p.rotation();
            poses << ',' << c.x() << ',' << c.y() << ',' << c.z() << ',' << q.x() << ',' << q.y()
                  << ',' << q.z() << ',' << q.w();
        }
        poses << '\n';
    }
    LogTagWindowPoseSnapshot(input,plan_id,"candidate",result.optimization.optimized_keyframe_poses);
    result.ok=true;
    CaptureWindowPlan(input, map, plan_id, problem, plan);
    plan.optimization=result.optimization;
    plan.optimized_scene_scales=result.optimized_scene_scales;
    if(guarded && stop && *stop) return cancelled("plan_ready");
    if(guarded) result.build_outcome=TagSegmentOptimizer::BuildOutcome::Ready;
    std::cout << "[Sim3WindowPlan] plan_id=" << plan_id << " variant=" << input.sim3_variant
              << " total_build_s=" << SecondsSince(started) << " queued=1" << std::endl;
    return true;
}

void WriteTrialPoseRows(const TagSegmentTransactionPlan& plan,
                        const TagSegmentOptimizer::Result& result, Map* map,
                        std::ostream& poses, const TagMapValues& access)
{
    for(KeyFrame* kf:access.KeyFrames(map)) {
        if(!kf || access.Bad(kf))continue;
        const auto old=result.non_corrected_poses.find(kf->mnId);
        const auto updated=result.corrected_poses.find(kf->mnId);
        if(old==result.non_corrected_poses.end() || updated==result.corrected_poses.end())continue;
        poses << std::setprecision(17) << plan.plan_id << ',' << kf->mnId << ',' << kf->mTimeStamp;
        for(const auto& p:{old->second,updated->second}) {
            const auto world=ConvertTcwSlamToTagWorldQuat(p,plan.R_tagworld_from_s,
                             plan.t_tagworld_from_s,plan.scale_tagworld_from_s);
            const auto c=world.inverse().translation(); const auto q=world.rotation();
            poses << ',' << c.x() << ',' << c.y() << ',' << c.z() << ',' << q.x() << ',' << q.y()
                  << ',' << q.z() << ',' << q.w();
        }
        poses << '\n';
    }
}

struct TrialPixelErrors {
    double sum=0,max_error=0;
    size_t count=0;
    void Add(const Sophus::SE3f& pose,GeometricCamera* model,const Eigen::Vector3f& world,
             const cv::Point2f& observed) {
        const Eigen::Vector3f camera=pose*world;
        if(camera.z()<=0 || !camera.allFinite())return;
        const Eigen::Vector2f projected=model->project(camera);
        const double e=std::hypot(projected.x()-observed.x,projected.y()-observed.y);
        sum+=e*e; max_error=std::max(max_error,e); ++count;
    }
    void Print(uint64_t plan_id,double capture_s,const char* phase=nullptr,
               int64_t post_ns=0,double post_s=0) const {
        std::ostringstream line;
        line<<std::setprecision(17)<<"[TrialPostCorrectionReprojection] plan_id="<<plan_id
            <<" observations="<<count<<" rmse_px="<<(count ? std::sqrt(sum/count) : -1)
            <<" max_px="<<max_error<<" diagnostic_s="<<capture_s+post_s
            <<" scope=retained_natural_feature_associations";
        if(phase)line<<" phase="<<phase<<" capture_ms="<<1000*capture_s
                     <<" post_ms="<<1000*post_s<<" post_ns="<<post_ns;
        std::cout<<line.str()<<std::endl;
    }
};

void LogTrialMapDiagnostics(const TagSegmentTransactionPlan& plan,
                           const TagSegmentOptimizer::Result& result, Map* map, std::ostream* staged_audit, const TagMapValues& access = {},
                            TagVisualBundleAdjustment::Work* publication = nullptr)
{
    if(plan.trial_audit_directory.empty()) return;
    const auto started=std::chrono::steady_clock::now();
    auto lock=access.WriteLock(map);
    std::ofstream file;
    if (!staged_audit) file.open(plan.trial_audit_directory+"/applied_poses.csv",std::ios::app);
    std::ostream& poses = staged_audit ? *staged_audit : file;
    WriteTrialPoseRows(plan,result,map,poses,access);
    if(publication) {
        auto& audit=publication->reprojection.emplace();
        audit.Capture(map,result,access);
        audit.capture_s=SecondsSince(started);
        return;
    }
    TrialPixelErrors errors;
    for(KeyFrame* kf:access.KeyFrames(map)) {
        if(!kf || access.Bad(kf)) continue;
        const auto old=result.non_corrected_poses.find(kf->mnId);
        const auto updated=result.corrected_poses.find(kf->mnId);
        if(old==result.non_corrected_poses.end() || updated==result.corrected_poses.end()) continue;
        const auto points=access.Slots(kf); const auto tcw=access.Pose(kf);
        for(size_t k=0;k<points.size() && k<kf->mvKeysUn.size();++k) {
            MapPoint* point=points[k]; if(!point || access.Bad(point)) continue;
            errors.Add(tcw,kf->mpCamera,access.Position(point),kf->mvKeysUn[k].pt);
        }
    }
    errors.Print(plan.plan_id,SecondsSince(started));
}
