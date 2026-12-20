#include "WindowSim3Trial.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace ORB_SLAM3::WindowSim3Trial;
int main(int argc,char** argv) {
    Problem p;
    if(argc==2) {
        if(!Load(argv[1],p)) throw std::runtime_error("Cannot read frozen window");
    } else {
        for(int k=0;k<8;++k) {
            Node n; n.id=k;
            const Eigen::Vector3d c(2*k,std::sin(k*0.5),1.7);
            n.before=Pose(g2o::SE3Quat(Eigen::Quaterniond::Identity(),-c));
            n.geometric=Pose(g2o::SE3Quat(Eigen::Quaterniond::Identity(),-1.1*c));
            n.target=k==0 ? n.before:n.geometric; n.fixed=k==0 || k==7;
            n.middle=k>0 && k<7;
            p.nodes.push_back(n);
            if(k) { Link e; e.i=k-1;e.j=k;e.kind="temporal";
                e.measurement=p.nodes[k-1].before*n.before.inverse();p.links.push_back(e); }
        }
    }
    // Verify the actual g2o endpoint convention against the stipulated Z_ij.
    double raw_error=0;
    for(const auto& e:p.links) {
        const Node *a=nullptr,*b=nullptr;
        for(const auto& n:p.nodes) {if(n.id==e.i)a=&n;if(n.id==e.j)b=&n;}
        if(!a || !b) throw std::runtime_error("Missing test endpoint");
        g2o::VertexSim3Expmap va,vb; va.setEstimate(a->before);vb.setEstimate(b->before);
        g2o::EdgeSim3 edge;edge.setVertex(0,&vb);edge.setVertex(1,&va);
        edge.setMeasurement(e.measurement);edge.computeError();raw_error=std::max(raw_error,edge.error().norm());
    }
    if(raw_error>1e-9) throw std::runtime_error("Relative edge direction is incorrect");
    const auto raw=Solve(p,false,nullptr,SolverMode::StrictV1);const auto seeded=Solve(p,true,nullptr,SolverMode::StrictV1);
    if(!raw.finite || !seeded.finite || raw.final_cost>raw.initial_cost+1e-9)
        throw std::runtime_error("Objective/finite test failed");
    double propagation_error=0,seed_error=0;
    for(const auto& n:p.nodes) {
        const auto s=raw.poses.at(n.id);const auto rigid=Rigid(s);
        const Eigen::Vector3d x(1,2,7);
        const auto mapped=s.inverse().map(n.before.map(x));
        const Eigen::Vector3d expected=Center(s)+(1/s.scale())*(s.rotation().inverse()*
                            (n.before.rotation()*(x-Center(n.before))));
        propagation_error=std::max(propagation_error,(mapped-expected).norm());
        if((Center(s)-rigid.inverse().translation()).norm()>1e-9)
            throw std::runtime_error("Sim3 to SE3 center mismatch");
        seed_error=std::max(seed_error,(Center(s)-Center(seeded.poses.at(n.id))).norm());
    }
    if(propagation_error>1e-8) throw std::runtime_error("Inverse-scale propagation test failed");
    std::cout.precision(17);
    std::cout << "edge_direction_error=" << raw_error << " propagation_error=" << propagation_error
              << " initial_cost=" << raw.initial_cost << " final_cost=" << raw.final_cost
              << " iterations=" << raw.iterations << " seed_difference_m=" << seed_error
              << " similarity_max_m=" << raw.similarity_max_m << std::endl;
}
