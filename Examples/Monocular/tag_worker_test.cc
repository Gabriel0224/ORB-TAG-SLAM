#include "TagCorrectionWorker.h"
#include "JointTagWindow.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace ORB_SLAM3;
using namespace ORB_SLAM3::WindowSim3Trial;
static void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }

int main(int argc,char** argv) {
    check(argc==3,"expected frozen graph and private audit directory");
    Problem graph;
    check(Load(argv[1],graph) && !graph.survey.empty(),"invalid frozen graph");
    auto expected=Joint::Optimize(Joint::Interval(graph),true,5,.7,nullptr);
    TagCorrectionWorker worker;
    auto job=[&](uint64_t generation) {
        auto value=std::make_unique<JointCornerJob>();
        value->plan.plan_id=1;
        value->plan.trial_audit_directory=argv[2];
        value->plan.sim3_variant=1;
        value->seed="multiview";
        value->max_error_px=5;
        value->min_inlier_ratio=.7;
        value->generation=generation;
        value->graph=graph;
        for(const auto& n:graph.nodes) value->frame_ids[n.id]=n.id;
        return value;
    };
    const auto old=worker.Generation();
    worker.Reset();
    check(!worker.Submit(job(worker.Generation())),"submission during reset");
    worker.ResumeAfterReset();
    check(!worker.Submit(job(old)),"reset admitted obsolete snapshot");
    check(worker.Submit(job(worker.Generation())),"submission failed");
    check(!worker.Submit(job(worker.Generation())),"overwrote occupied worker");
    std::unique_ptr<JointCornerJob> result;
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::minutes(2);
    while(!(result=worker.Take()) && std::chrono::steady_clock::now()<deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    check(bool(result),"worker did not return");
    if(result->error) std::rethrow_exception(result->error);
    check(result->accepted==expected.accepted,"acceptance changed");
    if(expected.accepted) {
        auto poses=Joint::Publication(graph,expected.selected);
        check(poses.size()==result->plan.optimization.optimized_keyframe_poses.size(),"lost pose");
        for(const auto& row:poses) {
            const auto& actual=result->plan.optimization.optimized_keyframe_poses.at(row.first);
            check((actual.toVector()-Rigid(row.second).toVector()).cwiseAbs().maxCoeff()<1e-11,"pose differs");
            check(std::abs(result->plan.optimized_scene_scales.at(row.first)-1/row.second.scale())<1e-11,"scale differs");
        }
    }
    check(worker.Submit(job(worker.Generation())),"could not reuse worker");
    worker.Stop();
    check(!worker.Take() && !worker.Submit(job(worker.Generation())),"post-shutdown result");
    std::cout<<"frozen_accept="<<expected.accepted<<" reason="<<expected.reason
             <<" nodes="<<graph.nodes.size()<<" compared_poses="<<(expected.accepted ? graph.nodes.size() : 0)<<" lifecycle_pass=1\n";
}
