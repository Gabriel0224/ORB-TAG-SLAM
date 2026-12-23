#include "TagVisualBundleAdjustment.h"
#include "TagMapWrites.h"
#include "TagMapPreparation.h"
#include "Thirdparty/g2o/g2o/core/hyper_graph_action.h"
#include "KeyFrame.h"
#include "MapPoint.h"
#include "Map.h"
#include "OptimizableTypes.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace ORB_SLAM3::TagVisualBundleAdjustment {
Solution Solve(const Graph& graph, const std::atomic<bool>* live) {
    if(live && !live->load(std::memory_order_acquire)) {Solution value;value.cancelled=true;return value;}
    const auto started = std::chrono::steady_clock::now();
    g2o::SparseOptimizer optimizer;
    bool cancelled=false;
    struct Cancellation : g2o::HyperGraphAction {
        const std::atomic<bool>* live;bool& stop;
        Cancellation(const std::atomic<bool>* l,bool& s):live(l),stop(s){}
        g2o::HyperGraphAction* operator()(const g2o::HyperGraph*,Parameters* = nullptr) override {
            if(live && !live->load(std::memory_order_acquire))stop=true;
            return this;
        }
    } cancellation(live,cancelled);
    if(live) {optimizer.setForceStopFlag(&cancelled);optimizer.addPreIterationAction(&cancellation);}
    auto* linear = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>;
    auto* block = new g2o::BlockSolver_6_3(linear);
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(block));
    std::map<unsigned long,g2o::VertexSE3Expmap*> cameras;
    std::map<unsigned long,g2o::VertexSBAPointXYZ*> points;
    std::vector<ORB_SLAM3::EdgeSE3ProjectXYZ*> edges;
    int next = 0, free = 0;
    for (const auto& [id,camera] : graph.cameras) {
        auto* vertex = new g2o::VertexSE3Expmap;
        vertex->setId(next++);
        vertex->setEstimate(g2o::SE3Quat(camera.pose.unit_quaternion(),camera.pose.translation()));
        vertex->setFixed(camera.fixed);
        optimizer.addVertex(vertex); cameras[id] = vertex; free += !camera.fixed;
    }
    if (!free || graph.points.empty() || graph.observations.empty())
        throw std::runtime_error("Tag visual BA has no constrained variable graph");
    for (const auto& [id,position] : graph.points) {
        auto* vertex = new g2o::VertexSBAPointXYZ;
        vertex->setId(next++); vertex->setEstimate(position); vertex->setMarginalized(true);
        optimizer.addVertex(vertex); points[id] = vertex;
    }
    for (const auto& observation : graph.observations) {
        auto* edge = new ORB_SLAM3::EdgeSE3ProjectXYZ;
        edge->setVertex(0,points.at(observation.point));
        edge->setVertex(1,cameras.at(observation.camera));
        edge->setMeasurement(observation.pixel);
        edge->setInformation(Eigen::Matrix2d::Identity()*observation.information);
        edge->pCamera = graph.cameras.at(observation.camera).model;
        auto* robust = new g2o::RobustKernelHuber;
        robust->setDelta(std::sqrt(5.991)); edge->setRobustKernel(robust);
        optimizer.addEdge(edge); edges.push_back(edge);
    }
    // Surveyed corners are immutable numerical vertices, not MapPoints. Their
    // optimizer IDs never enter the native point-ID result/publication table.
    std::map<std::pair<int,int>,g2o::VertexSBAPointXYZ*> surveyed;
    size_t survey_edges=0;
    for(const auto& view:graph.surveyed) {
        const auto camera=cameras.find(view.keyframe_id);
        if(camera==cameras.end())throw std::logic_error("Survey camera is absent from the native BA graph");
        for(int k=0;k<4;++k) {
            const auto key=std::make_pair(view.tag_id,k);
            auto point=surveyed.find(key);
            if(point==surveyed.end()) {
                auto* vertex=new g2o::VertexSBAPointXYZ;
                vertex->setId(next++);vertex->setEstimate(view.points_tagworld[k]);
                vertex->setFixed(true);vertex->setMarginalized(false);optimizer.addVertex(vertex);
                point=surveyed.emplace(key,vertex).first;
            } else if((point->second->estimate().array()!=view.points_tagworld[k].array()).any())
                throw std::logic_error("A fixed surveyed corner has inconsistent coordinates");
            auto* edge=new ORB_SLAM3::EdgeSE3ProjectXYZ;
            edge->setVertex(0,point->second);edge->setVertex(1,camera->second);
            edge->setMeasurement(view.observations_px[k]);edge->setInformation(Eigen::Matrix2d::Identity());
            edge->pCamera=graph.cameras.at(view.keyframe_id).model;
            auto* robust=new g2o::RobustKernelHuber;robust->setDelta(std::sqrt(5.991));edge->setRobustKernel(robust);
            optimizer.addEdge(edge);edges.push_back(edge);++survey_edges;
        }
    }
    auto metrics = [&] {
        Metrics value; double squared = 0;
        for (auto* edge : edges) {
            edge->computeError(); squared += edge->error().squaredNorm();
            Eigen::Vector3d rho; edge->robustKernel()->robustify(edge->chi2(),rho);
            value.robust_cost += rho[0]; value.outliers += edge->chi2()>5.991;
            value.behind += !edge->isDepthPositive();
        }
        value.pixel_rmse = std::sqrt(squared/edges.size()); return value;
    };
    Solution result;
    if (!optimizer.initializeOptimization()) throw std::runtime_error("Tag visual BA initialization failed");
    result.before = metrics(); result.iterations = optimizer.optimize(10);
    if(live && !live->load(std::memory_order_acquire)) {
        result.cancelled=true;
        result.solve_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        return result;
    }
    result.after = metrics();
    std::cout<<"[TagSurveyBAResult] fixed_corners="<<surveyed.size()<<" corner_edges="<<survey_edges
             <<" natural_edges="<<graph.observations.size()<<" free_cameras="<<free<<std::endl;
    if (!std::isfinite(result.after.robust_cost) ||
        result.after.robust_cost > result.before.robust_cost + 1e-8*std::max(1.,result.before.robust_cost))
        throw std::runtime_error("Tag visual BA failed numerical nonincrease check");
    for (const auto& [id,vertex] : cameras) {
        const auto estimate = vertex->estimate();
        if (!estimate.to_homogeneous_matrix().allFinite()) throw std::runtime_error("Nonfinite tag BA camera");
        result.cameras.emplace(id,Sophus::SE3d(estimate.rotation(),estimate.translation()));
    }
    for (const auto& [id,vertex] : points) {
        if (!vertex->estimate().allFinite()) throw std::runtime_error("Nonfinite tag BA point");
        result.points.emplace(id,vertex->estimate());
    }
    result.solve_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    return result;
}

static std::unique_ptr<Input> Read(const TagSegmentTransactionPlan& plan, Map* map,
            const TagSegmentOptimizer::Result& result, const TagMapValues& access, const Work& scope, const Input* eligibility = nullptr) {
    const auto started=std::chrono::steady_clock::now();
    const auto& left=plan.first_observation_span;
    const auto& right=plan.current_observation_span;
    if (!left.IsValid() || !right.IsValid() || left.end_kf_id>=right.start_kf_id)
        throw std::runtime_error("Tag visual BA has invalid measured boundaries");
    auto input=std::make_unique<Input>();
    input->plan=plan.plan_id;input->left_begin=left.start_kf_id;input->left_end=left.end_kf_id;
    input->right_begin=right.start_kf_id;input->right_end=right.end_kf_id;
    std::map<unsigned long,KeyFrame*> frames;
    std::map<unsigned long,MapPoint*> points;
    std::map<unsigned long,std::vector<MapPoint*>> slots;
    // Only the committed BA read has an eligibility snapshot. Keep the
    // earlier CorrectLoop-style selection and publication unchanged.
    const bool omit_prefix=eligibility && plan.event_policy=="first_extended_segment";
    for(auto* frame:access.KeyFrames(map)) {
        if(!frame || access.Bad(frame) || access.Owner(frame)!=map ||
            (scope.scope_known && !scope.camera_scope.count(frame->mnId))) continue;
        // Only cameras in frames contribute feature observations below.
        if(omit_prefix && frame->mnId<left.start_kf_id) continue;
        const auto id=frame->mnId;frames.emplace(id,frame);
        InputCamera camera;
        camera.target={access.Pose(frame).cast<double>(),frame->mpCamera,
            !(id>left.end_kf_id && id<right.start_kf_id) || !result.corrected_poses.count(id)};
        camera.original=eligibility ? eligibility->cameras.at(id).original : access.SourcePose(frame).cast<double>();
        camera.frame=frame->mnFrameId;camera.time=frame->mTimeStamp;
        input->cameras.emplace(id,std::move(camera));
        input->last_keyframe=std::max(input->last_keyframe,id);
        const bool interval=id>=left.start_kf_id && id<=right.end_kf_id && result.corrected_poses.count(id);
        if(!interval) continue;
        for(auto* point:access.Slots(frame)) {
            if(!point || access.Bad(point) || access.Owner(point)!=map ||
                (scope.scope_known && !scope.point_scope.count(point->mnId))) continue;
            points.emplace(point->mnId,point);
            auto& row=input->points[point->mnId];
            row.interval_candidate|=interval;
        }
    }
    // Each native feature row is read once; all projections and graph selection
    // happen after the activity guard has been released.
    for(const auto& [id,point]:points) {
        auto& row=input->points.at(id);
        row.original=eligibility ? eligibility->points.at(id).original : access.SourcePosition(point).cast<double>();
        row.target=access.Position(point).cast<double>();
        for(const auto& [frame,indices]:access.PointObservations(point)) {
            if(!frame || !frames.count(frame->mnId) || frame->mpCamera2) continue;
            const int index=std::get<0>(indices);
            if(index<0 || size_t(index)>=frame->mvKeysUn.size() || frame->mvuRight[index]>=0) continue;
            auto native=slots.find(frame->mnId);
            if(native==slots.end()) native=slots.emplace(frame->mnId,access.SourceSlots(frame)).first;
            if(access.Slot(frame,index)!=point || native->second.at(index)!=point) {++row.replaced_slots;continue;}
            const auto& key=frame->mvKeysUn[index];
            row.observations.push_back({id,frame->mnId,Eigen::Vector2d(key.pt.x,key.pt.y),
                frame->mvInvLevelSigma2[key.octave],index});
        }
    }
    if(scope.scope_known) {input->last_keyframe=scope.original_last_keyframe;input->existing_points=scope.original_points;}
    else for(auto* point:access.Points(map))
        if(point && !access.SourceBad(point)) input->existing_points.insert(point->mnId);
    input->read_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    return input;
}

Selection Select(const Input& input, const Work& scope) {
    const auto started=std::chrono::steady_clock::now();
    auto inside=[&](unsigned long id) {return id>=input.left_begin && id<=input.right_end;};
    auto camera_allowed=[&](unsigned long id) {return input.cameras.count(id) && (!scope.scope_known || scope.camera_scope.count(id));};
    auto point_allowed=[&](unsigned long id) {return !scope.scope_known || scope.point_scope.count(id);};
    auto inlier=[&](const InputPoint& point,const Observation& o) {
        const auto& camera=input.cameras.at(o.camera);
        const Eigen::Vector3d projected=camera.original*point.original;
        return !(projected.z()<=0 || o.information*(camera.target.model->project(projected)-o.pixel).squaredNorm()>5.991);
    };
    std::map<unsigned long,std::vector<Observation>> observations;
    std::map<unsigned long,unsigned long> parent;
    auto root=[&](unsigned long id) {
        auto current=id;
        while(parent.at(current)!=current) current=parent.at(current);
        while(id!=current) {auto next=parent.at(id);parent[id]=current;id=next;}
        return current;
    };
    Selection prepared;
    for(const auto& [id,point]:input.points) {
        if(!point.interval_candidate || !point_allowed(id)) continue;
        prepared.replaced_slots+=point.replaced_slots;
        std::vector<Observation> row;size_t internal=0;
        for(const auto& o:point.observations) {
            if(!camera_allowed(o.camera)) continue;
            if(!inlier(point,o)) {++prepared.rejected_pixels;continue;}
            row.push_back(o);internal+=inside(o.camera);
        }
        if(internal<3) continue;
        // Native BA keeps the full existing observation graph, including fixed history.
        for(const auto& o:row) parent.emplace(o.camera,o.camera);
        unsigned long first=std::numeric_limits<unsigned long>::max();
        for(const auto& o:row) {
            if(first==std::numeric_limits<unsigned long>::max()) first=o.camera;
            else parent[root(o.camera)]=root(first);
        }
        observations.emplace(id,std::move(row));
    }
    std::map<unsigned long,std::pair<bool,bool>> boundaries;
    for(const auto& [id,unused]:parent) {
        auto& b=boundaries[root(id)];
        b.first|=id>=input.left_begin && id<=input.left_end;
        b.second|=id>=input.right_begin && id<=input.right_end;
    }
    for(const auto& [id,row]:observations) {
        bool connected=false;
        for(const auto& o:row) {
            const auto& b=boundaries.at(root(o.camera));connected=b.first && b.second;break;
        }
        if(!connected) continue;
        prepared.points.insert(id);
        for(const auto& o:row) {
            const auto& camera=input.cameras.at(o.camera).target;
            Selection::Camera selected{camera.model,camera.fixed,{}};
            if(camera.fixed)selected.fixed_pose=camera.pose;
            prepared.cameras.emplace(o.camera,std::move(selected));
            prepared.observations.push_back(o);
        }
    }
    for(const auto& [id,camera]:prepared.cameras) {
        const auto& row=input.cameras.at(id);prepared.camera_frames.emplace(id,std::make_pair(row.frame,row.time));
    }
    prepared.last_keyframe=input.last_keyframe;prepared.existing_points=input.existing_points;
    const double build_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    std::cout << "[TagVisualBASelection] plan=" << input.plan
              << " selection_ms=" << build_ms << " observations=" << prepared.observations.size() << std::endl;
    return prepared;
}

Prepared Build(const Input& input, const Work& scope) {
    const auto started=std::chrono::steady_clock::now();
    const auto selected=Select(input,scope);
    Prepared prepared;
    for(const auto& [id,unused]:selected.cameras)
        prepared.graph.cameras.emplace(id,input.cameras.at(id).target);
    for(auto id:selected.points)prepared.graph.points.emplace(id,input.points.at(id).target);
    prepared.graph.observations=selected.observations;
    prepared.camera_frames=selected.camera_frames;
    prepared.last_keyframe=selected.last_keyframe;
    prepared.existing_points=selected.existing_points;
    prepared.rejected_pixels=selected.rejected_pixels;
    prepared.replaced_slots=selected.replaced_slots;
    const double build_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    prepared.capture_ms=input.read_ms+build_ms;
    std::cout << "[TagVisualBAReadBuild] plan=" << input.plan << " read_ms=" << input.read_ms
              << " build_outside_writer_ms=" << build_ms << " observations=" << prepared.graph.observations.size() << std::endl;
    return prepared;
}

// Use identical measured views before CorrectLoop-style publication and
// after the live map is read again for BA. A disconnected proposal cannot
// authorize any map write. Never turn an incomplete view set into a smaller BA.
template<class VisualGraph>
static bool SurveyViews(const TagSegmentTransactionPlan& plan, const VisualGraph& graph,
                        TagLocalWindowObservationVector* views) {
    if(graph.observations.empty() || graph.points.empty())return false;
    const auto& left=plan.first_observation_span;
    const auto& right=plan.current_observation_span;
    std::set<std::pair<unsigned long,int>> seen;
    for(const auto& observation:plan.observations) {
        const auto id=observation.keyframe_id;
        const bool on_left=observation.tag_id==plan.first_tag && id>=left.start_kf_id && id<=left.end_kf_id;
        const bool on_right=observation.tag_id==plan.current_tag && id>=right.start_kf_id && id<=right.end_kf_id;
        if((!on_left&&!on_right)||!plan.worker_source_poses.count(id)||!seen.emplace(id,observation.tag_id).second)continue;
        if(!graph.cameras.count(id))return false;
        if(views)views->push_back(observation);
    }
    return !seen.empty();
}

bool PrepareCorrection(Work& work, const TagSegmentTransactionPlan* measured) {
    if(!work.input)throw std::logic_error("Missing tag correction eligibility input");
    work.selection=std::make_unique<Selection>(Select(*work.input,work));
    if(measured && !SurveyViews(*measured,*work.selection,nullptr))return false;
    if(!work.scope_known) {
        for(const auto& [id,c]:work.selection->cameras)work.camera_scope.insert(id);
        work.point_scope=work.selection->points;
        work.original_points=work.selection->existing_points;
        work.original_last_keyframe=work.selection->last_keyframe;
        work.scope_known=true;
    }
    return true;
}

void Prepare(Work& work) {
    if(!work.input) throw std::logic_error("Missing tag BA value input");
    work.pending=std::make_unique<Prepared>(Build(*work.input,work));
    if(!work.scope_known) {
        for(const auto& [id,c]:work.pending->graph.cameras) work.camera_scope.insert(id);
        for(const auto& [id,p]:work.pending->graph.points) work.point_scope.insert(id);
        work.original_points=work.pending->existing_points;
        work.original_last_keyframe=work.pending->last_keyframe;
        work.scope_known=true;
    }
}

bool AddSurveyConstraints(const TagSegmentTransactionPlan& plan, Graph& graph) {
    TagLocalWindowObservationVector views;
    if(!SurveyViews(plan,graph,&views))return false;
    graph.surveyed=std::move(views);
    const auto& right=plan.current_observation_span;
    const bool first=plan.event_policy=="first_extended_segment";
    // The fixed world corners constrain the first interval's world gauge.
    // Later intervals keep accepted left history, as native local BA does.
    for(auto& [id,camera]:graph.cameras)
        if(first || id>=right.start_kf_id)camera.fixed=false;
    std::cout<<"[TagSurveyVisualBA] plan="<<plan.plan_id<<" views="<<graph.surveyed.size()
             <<" first_world_gauge="<<first<<" fixed_world_corners=1 native_point_ids_only=1"<<std::endl;
    return true;
}

void ReadCommittedInput(const TagSegmentTransactionPlan& plan, Map* map, Work& work) {
    if(!work.selection || !work.publication || !work.input || !work.scope_known)
        throw std::logic_error("Post-correction BA requires its measured selection");
    // Reuse the SAME pre-correction pixel eligibility, while reading numerical
    // estimates and actual native observations only after the map was committed.
    // Native object locks and reset/join lifetime apply; LM need not be stopped.
    auto eligibility=std::move(work.input);
    work.input=Read(plan,map,work.publication->result,TagMapValues{},work,eligibility.get());
    Prepare(work);
    std::cout<<"[TagBACommittedRead] plan="<<plan.plan_id
             <<" cameras="<<work.pending->graph.cameras.size()
             <<" points="<<work.pending->graph.points.size()
             <<" observations="<<work.pending->graph.observations.size()
             <<" read_ms="<<work.input->read_ms
             <<" correction_already_committed=1 requests_lm_stop=0"<<std::endl;
    // The first correction has already executed its fusion. BA owns only its
    // numerical graph/solution, as in native GBA, never the old write package.
    work.input.reset();work.selection.reset();work.publication.reset();
}

void ReadCorrectionInput(const TagSegmentTransactionPlan& plan, Map* map,
            TagSegmentOptimizer::Result& result, const TagMapValues& access, Work& work) {
    work.input=Read(plan,map,result,access,work);
    work.applied=false;
    std::cout<<"[TagVisualBAInput] plan="<<plan.plan_id
             <<" action=select_correction_eligibility read_points="<<work.input->points.size()
             <<" read_ms="<<work.input->read_ms<<std::endl;
}


void RememberPublication(const TagMapWrites& writes,
                         const TagSegmentOptimizer::Result& result, Work& work) {
    if (!writes.input) throw std::logic_error("Numerical publication requires its source values");
    auto publication=std::make_unique<Publication>();
    publication->result=result;
    for(const auto& op:writes.fusion_operations)
        publication->fusion_operations.push_back({op.source,op.target,op.frame,op.index,
                                                  op.connection_pass,op.connection_order,op.refresh_normal});
    for (const auto& [point,row]:writes.points) {
        if(row.owner) publication->owners.emplace(point->mnId,*row.owner);
        if(row.reference)publication->references.emplace(point->mnId,
            std::make_pair(writes.input->point_rows.at(point).reference,*row.reference));
    }
    for (const auto& [frame,row]:writes.slots)
        for(const auto& [index,after]:row.after)
            publication->slots.push_back({frame,index,writes.input->frame_rows.at(frame).slots.at(index),after});
    work.publication=std::move(publication);
}

bool WriteCorrection(const TagSegmentTransactionPlan& plan, Map* map,
               TagSegmentOptimizer::Result& result, const TagMapValues& access, Work& work) {
    if(!work.selection || work.pending || work.solved || !work.publication || !access.Pending() || access.HasReadInput())
        throw std::logic_error("First correction requires its existing numerical result and native writer ownership");
    const auto start=std::chrono::steady_clock::now();
    auto elapsed=[&] {return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();};
    const auto& prepared=*work.selection;
    const auto& known=work.publication->result;
    work.recapture_reason.clear();work.applied=false;
    std::map<unsigned long,KeyFrame*> frames;
    std::map<unsigned long,MapPoint*> points;
    for(auto* k:access.KeyFrames(map))
        if(k && !access.Bad(k) && access.Owner(k)==map)frames.emplace(k->mnId,k);
    for(auto* p:access.Points(map))
        if(p && !access.Bad(p) && access.Owner(p)==map)points.emplace(p->mnId,p);
    // Native GBA overwrites free estimates. Real fixed inputs remain constraints;
    // an outside fixed camera that changed requires a new original numerical job.
    for(const auto& [id,c]:prepared.cameras) {
        const auto k=frames.find(id);
        if(k==frames.end() || k->second->mpCamera!=c.model) {
            work.recapture_reason="camera_identity:"+std::to_string(id);return false;
        }
        if(c.fixed) {
            const auto target=known.corrected_poses.find(id);
            const auto pose=(target==known.corrected_poses.end()?access.Pose(k->second):target->second).cast<double>();
            if(!c.fixed_pose || !(pose.params().array()==c.fixed_pose->params().array()).all()) {
                work.recapture_reason="fixed_input:"+std::to_string(id);return false;
            }
        }
    }
    // Validate additions BEFORE staging any fusion. Never overwrite a newly
    // occupied unrelated feature with a stale empty-slot operation.
    for(const auto& slot:work.publication->slots) {
        if(!frames.count(slot.frame->mnId) || !slot.after || !points.count(slot.after->mnId))continue;
        auto* current=access.Slot(slot.frame,slot.index);
        if(current && current!=slot.expected && current!=slot.after && !access.Bad(current)) {
            work.recapture_reason="fusion_slot_occupied:"+std::to_string(slot.frame->mnId);return false;
        }
    }
    const double identity_ms=elapsed();
    result=known;
    result.optimization=plan.optimization;
    result.optimized_scene_scales=plan.optimized_scene_scales;
    result.corrected_poses.clear();result.non_corrected_poses.clear();result.corrected_mp_ids.clear();
    result.visual_ba_adjustable_kfs.clear();
    result.fused_replacement_pairs_pass1.clear();result.fused_replacement_pairs_pass2.clear();
    result.fused_replacements_pass1=0;result.fused_replacements_pass2=0;result.updated_connections=0;
    // A propagated preview is not a solved pose. Use the latest relative
    // motion for every arrival, including those present in both reads.
    if(plan.worker_source_poses.empty())
        throw std::logic_error("First correction has no selected publication reference");
    const auto last=plan.worker_source_poses.rbegin()->first;
    std::vector<KeyFrame*> arrivals;
    for(const auto& [id,pose]:plan.optimization.optimized_keyframe_poses)
        if((id>last || !known.corrected_poses.count(id)) && frames.count(id))
            arrivals.push_back(frames.at(id));
    Optimizer::ApplyTagLocalPoseWindowResult(arrivals,plan.optimization,
        plan.R_tagworld_from_s,plan.t_tagworld_from_s,plan.scale_tagworld_from_s,access);
    for(const auto& [id,pose]:known.corrected_poses)
        if(id<=last && frames.count(id)) {
            access.SetPose(frames.at(id),pose);
            result.corrected_poses.emplace(id,pose);
        }
    for(auto* k:arrivals)result.corrected_poses.emplace(k->mnId,access.Pose(k));
    for(const auto& [id,c]:prepared.cameras)
        if(!c.fixed && frames.count(id))result.visual_ba_adjustable_kfs.insert(id);
    for(const auto& [id,after]:result.corrected_poses) {
        auto* k=frames.at(id);
        const auto before=access.SourcePose(k);
        access.SetPreviousPose(k,before);result.non_corrected_poses.emplace(id,before);
    }
    result.corrected_kfs=int(result.corrected_poses.size());
    result.publication_reference_kf=last;
    if(!result.corrected_poses.count(result.publication_reference_kf))
        throw std::logic_error("First correction omitted its selected publication reference");
    const double cameras_ms=elapsed()-identity_ms;
    // CorrectLoop first applies the accepted tag targets. Numerical BA has
    // not run yet. All current points use their current native reference and
    // the already solved tag correction, including objects added meanwhile.
    size_t propagated=0,new_points=0;
    std::set<MapPoint*> refresh;
    for(const auto& [id,change]:work.publication->references) {
        const auto p=points.find(id);
        if(p==points.end())continue;
        if(access.Reference(p->second)!=change.first && access.Reference(p->second)!=change.second) {
            work.recapture_reason="reference_changed:"+std::to_string(id);return false;
        }
        if(change.second && frames.count(change.second->mnId))access.SetReference(p->second,change.second);
    }
    // Select the same observing-KF fallback order as the existing tag Sim3
    // transfer. A valid corrected reference KF always takes precedence.
    std::map<unsigned long,KeyFrame*> observing_owner;
    for(auto k=result.corrected_poses.rbegin();k!=result.corrected_poses.rend();++k)
        for(auto* p:access.Slots(frames.at(k->first)))
            if(p && !access.Bad(p))observing_owner.emplace(p->mnId,frames.at(k->first));
    for(const auto& [id,p]:points) {
        const bool new_point=!prepared.existing_points.count(id);
        const auto accepted_owner=work.publication->owners.find(id);
        // OptimizeEssentialGraph uses mnCorrectedReference for points already
        // assigned to this correction; their native reference can be different.
        if(!new_point && accepted_owner==work.publication->owners.end())continue;
        new_points+=new_point;
        auto* reference=access.Reference(p);
        if(accepted_owner!=work.publication->owners.end()) {
            const auto owner=frames.find(accepted_owner->second.second);
            if(owner==frames.end() || !result.corrected_poses.count(owner->first)) {
                work.recapture_reason="correction_owner_retired:"+std::to_string(id);return false;
            }
            reference=owner->second;
        }
        if(!reference || !frames.count(reference->mnId) ||
           !result.corrected_poses.count(reference->mnId)) {
            const auto found=observing_owner.find(id);
            reference=found==observing_owner.end()?nullptr:found->second;
        }
        if(!reference)continue;
        const auto before=result.non_corrected_poses.at(reference->mnId);
        const auto after=result.corrected_poses.at(reference->mnId);
        const auto scale=plan.optimized_scene_scales.find(reference->mnId);
        // CorrectLoop's corrected_Swi.map(old_Siw.map(X)). The inverse
        // Sim3 scale is the scene multiplier stored with the corrected pose.
        if(reference->mnId>last && scale==plan.optimized_scene_scales.end())
            throw std::logic_error("Missing propagated keyframe scale");
        const double scene_scale=scale==plan.optimized_scene_scales.end()?1.:scale->second;
        if(!std::isfinite(scene_scale) || scene_scale<=1e-6)
            throw std::runtime_error("Invalid solved tag scene scale");
        const Eigen::Vector3f camera_point=before*access.SourcePosition(p);
        access.SetPosition(p,after.inverse()*(float(scene_scale)*camera_point));
        access.SetOwner(p,plan.main_kf,reference->mnId);
        result.corrected_mp_ids.push_back(id);refresh.insert(p);++propagated;
    }
    // Native first correction refreshes moved geometry BEFORE fusion.
    for(auto* p:refresh)if(!access.Bad(p)) {
        auto* reference=access.Reference(p);
        if(!reference || access.Bad(reference) || access.Owner(reference)!=map || !access.HasObservation(p,reference)) {
            for(const auto& [k,indices]:access.PointObservations(p))
                if(k && !access.Bad(k) && access.Owner(k)==map) {access.SetReference(p,k);break;}
        }
        p->UpdateNormalAndDepth(access);
    }
    const double geometry_ms=elapsed()-identity_ms-cameras_ms;
    // CorrectLoop already selected these fusion decisions before the numerical
    // BA. GBA does not repeat its all-pairs SearchAndFuse on return. Execute native
    // Replace against CURRENT observations, retaining additions made during BA.
    size_t retired=0,added=0,replaced=0,connection_passes=0;
    std::unique_ptr<TagConnectionUpdate> connection_update;
    if(plan.prepared_map)connection_update=std::make_unique<TagConnectionUpdate>(*plan.prepared_map,map,access);
    for(const auto& op:work.publication->fusion_operations) {
        if(op.refresh_normal) {
            if(!access.Bad(op.refresh_normal) && access.Owner(op.refresh_normal)==map)
                op.refresh_normal->UpdateNormalAndDepth(access);
            continue;
        }
        if(op.connection_pass) {
            if(!connection_update)throw std::logic_error("Missing original tag connection input");
            connection_update->BeginPass();
            TagConnectionBatch batch(access);
            for(auto* frame:op.connection_order)
                if(frame && frames.count(frame->mnId)) {
                    connection_update->Update(frame,&batch);++result.updated_connections;
                }
            batch.Publish();++connection_passes;
            continue;
        }
        if(op.source) {
            if(access.Bad(op.source) || !op.target || access.Bad(op.target) ||
               access.Owner(op.source)!=map || access.Owner(op.target)!=map) {++retired;continue;}
            op.source->Replace(op.target,access);++replaced;
            const auto ids=std::make_pair(op.source->mnId,op.target->mnId);
            const auto& pass1=known.fused_replacement_pairs_pass1;
            if(std::find(pass1.begin(),pass1.end(),ids)!=pass1.end())result.fused_replacement_pairs_pass1.push_back(ids);
            else result.fused_replacement_pairs_pass2.push_back(ids);
        } else {
            if(!op.frame || !frames.count(op.frame->mnId) || !op.target ||
               access.Bad(op.target) || access.Owner(op.target)!=map) {++retired;continue;}
            auto* current=access.Slot(op.frame,op.index);
            if(current==op.target)continue;
            if(!current && !access.HasObservation(op.target,op.frame)) {
                op.target->AddObservation(op.frame,op.index,access);
                access.PutSlot(op.frame,op.index,op.target);
                ++added;
            }
        }
    }
    result.fused_replacements_pass1=int(result.fused_replacement_pairs_pass1.size());
    result.fused_replacements_pass2=int(result.fused_replacement_pairs_pass2.size());
    const double fusion_ms=elapsed()-identity_ms-cameras_ms-geometry_ms;
    const double connections_ms=0.; // Replayed in their original fusion order above.
    std::sort(result.corrected_mp_ids.begin(),result.corrected_mp_ids.end());
    result.corrected_mp_ids.erase(std::unique(result.corrected_mp_ids.begin(),result.corrected_mp_ids.end()),result.corrected_mp_ids.end());
    result.corrected_mps=int(result.corrected_mp_ids.size());
    result.applied=true;work.applied=true;
    const double total=elapsed();
    std::cout << "[TagCorrectionWriteBack] plan=" << plan.plan_id << " reference_points=" << propagated << " new_points=" << new_points
              << " unprepared_cameras=" << arrivals.size() << " known_replacements=" << replaced
              << " retired_fusion_objects=" << retired << " added_observations=" << added
              << " connection_passes=" << connection_passes
              << " changed_connection_rows=" << access.Pending()->connections.size()
              << " identity_ms=" << identity_ms << " cameras_ms=" << cameras_ms
              << " geometry_ms=" << geometry_ms << " ordered_fusion_connections_ms=" << fusion_ms
              << " connections_ms=" << connections_ms
              << " final_bookkeeping_ms=" << total-identity_ms-cameras_ms-geometry_ms-fusion_ms-connections_ms
              << " total_ms=" << total << std::endl;
    return true;
}

bool WriteBack(const TagSegmentTransactionPlan& plan, Map* map,
               TagSegmentOptimizer::Result& result, const TagMapValues& access, Work& work) {
    if(!work.solved || !access.Pending() || access.HasReadInput())
        throw std::logic_error("GBA writeback requires an existing solution and current native map");
    const auto started=std::chrono::steady_clock::now();
    const auto& prepared=*work.solved;
    const auto& solved=prepared.solution;
    if(solved.cancelled)throw std::logic_error("Cancelled BA cannot write a map");
    std::map<unsigned long,KeyFrame*> frames;
    std::unordered_set<KeyFrame*> members;
    for(auto* k:access.KeyFrames(map))
        if(k && !access.Bad(k) && access.Owner(k)==map) {frames.emplace(k->mnId,k);members.insert(k);}
    result=TagSegmentOptimizer::Result{};
    result.ok=true;result.optimization=plan.optimization;
    result.required_inliers=plan.required_inliers;
    std::vector<KeyFrame*> queue;
    for(const auto& [id,k]:frames) {
        auto* parent=k->GetParent();
        if(!parent || !members.count(parent))queue.push_back(k);
    }
    std::unordered_set<KeyFrame*> visited;
    // Use the live pre-write transform for the same left boundary as
    // JointTagWindow::Publication. The BA update is rigid (no new scale).
    const bool first=plan.event_policy=="first_extended_segment";
    const auto head=plan.first_observation_span.start_kf_id;
    Sophus::SE3f head_before_inverse,head_after;
    if(first) {
        head_before_inverse=access.SourcePose(frames.at(head)).inverse();
        head_after=solved.cameras.at(head).cast<float>();
    }
    size_t propagated_cameras=0;
    for(size_t index=0;index<queue.size();++index) {
        auto* k=queue[index];
        if(!visited.insert(k).second)continue;
        const auto before=access.SourcePose(k);
        auto after=before;
        const auto camera=prepared.graph.cameras.find(k->mnId);
        if(first && k->mnId<head) {
            // The prefix includes the root, which has no parent to follow.
            after=before*head_before_inverse*head_after;
            ++propagated_cameras;
        } else if(camera!=prepared.graph.cameras.end()) {
            // Native GBA publishes its captured fixed estimates as well.
            // "Fixed" constrains optimization; it does not select a newer,
            // incompatible live estimate as the result of this numerical task.
            after=camera->second.fixed?camera->second.pose.cast<float>():
                                       solved.cameras.at(k->mnId).cast<float>();
            if(!camera->second.fixed)result.visual_ba_adjustable_kfs.insert(k->mnId);
        } else {
            auto* parent=k->GetParent();
            if(parent && visited.count(parent)) {
                const auto relative=before*result.non_corrected_poses.at(parent->mnId).inverse();
                after=relative*result.corrected_poses.at(parent->mnId);
                ++propagated_cameras;
            }
        }
        access.SetPreviousPose(k,before);access.SetPose(k,after);
        result.non_corrected_poses.emplace(k->mnId,before);
        result.corrected_poses.emplace(k->mnId,after);
        result.optimized_scene_scales.emplace(k->mnId,1.);
        for(auto* child:k->GetChilds())
            if(child && members.count(child) && !visited.count(child))queue.push_back(child);
    }
    if(visited.size()!=frames.size())
        throw std::logic_error("Native tag GBA found an unreachable keyframe tree");
    size_t direct=0,reference=0,new_points=0,retired=0,unchanged=0;
    for(auto* p:access.Points(map)) {
        if(!p || access.Bad(p) || access.Owner(p)!=map) {++retired;continue;}
        const auto value=solved.points.find(p->mnId);
        if(value!=solved.points.end()) {
            access.SetPosition(p,value->second.cast<float>());++direct;
        } else {
            auto* ref=access.Reference(p);
            if(!ref || !members.count(ref) || !visited.count(ref))continue;
            const auto& before=result.non_corrected_poses.at(ref->mnId);
            const auto& after=result.corrected_poses.at(ref->mnId);
            // An identity reference change does not move this point. Do not
            // turn every historical point into a frontend correction seed.
            if((before.params().array()==after.params().array()).all()) {++unchanged;continue;}
            const auto camera_point=before*access.SourcePosition(p);
            access.SetPosition(p,result.corrected_poses.at(ref->mnId).inverse()*camera_point);
            ++reference;
        }
        new_points+=!prepared.existing_points.count(p->mnId);
        result.corrected_mp_ids.push_back(p->mnId);
    }
    result.corrected_kfs=int(result.corrected_poses.size());
    result.corrected_mps=int(result.corrected_mp_ids.size());
    result.publication_reference_kf=prepared.last_keyframe;
    result.applied=true;work.applied=true;
    std::cout<<"[TagVisualBA] plan="<<plan.plan_id
             <<" variable_cameras="<<result.visual_ba_adjustable_kfs.size()
             <<" points="<<solved.points.size()<<" observations="<<prepared.graph.observations.size()
             <<" before_rmse_px="<<solved.before.pixel_rmse<<" after_rmse_px="<<solved.after.pixel_rmse
             <<" before_cost="<<solved.before.robust_cost<<" after_cost="<<solved.after.robust_cost
             <<" iterations="<<solved.iterations<<" solve_ms="<<solved.solve_ms<<std::endl;
    std::cout<<"[TagGBAWriteBack] plan="<<plan.plan_id<<" direct_points="<<direct
             <<" reference_points="<<reference<<" new_points="<<new_points
             <<" propagated_cameras="<<propagated_cameras<<" retired_points="<<retired<<" identity_reference_points="<<unchanged
             <<" known_replacements=0 added_observations=0 changed_connection_rows=0"
             <<" history_scale=1 total_ms="
             <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()<<std::endl;
    return true;
}
}
