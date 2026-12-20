#include "JointTagWindow.h"
#include "WindowSim3StableMath.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace ORB_SLAM3::WindowSim3Trial;
using Eigen::Vector3d;
static void require(bool value,const char* message) {if(!value) throw std::runtime_error(message);}

// An outside keyframe is either fixed history or a rigid continuation of a boundary.
static void verifyCrossWindowEdges(Problem native) {
    native.span={2,4,7,9,true};
    for(auto& e:native.links) e.kind="temporal_"+std::to_string(e.i);
    for(auto pair:{std::pair<int,int>{0,6},{2,11},{5,11},{0,11},{1,3},{3,8}}) {
        Link e; e.i=pair.first; e.j=pair.second;
        e.kind="cross_"+std::to_string(e.i)+"_"+std::to_string(e.j);
        e.measurement=native.nodes[e.i].before*native.nodes[e.j].before.inverse();
        native.links.push_back(e);
    }
    for(bool first:{true,false}) {
        native.span.first=first;
        const auto p=Joint::Interval(native);
        std::map<std::string,Link> reduced;
        for(const auto& e:p.links) reduced.emplace(e.kind,e);
        std::map<unsigned long,g2o::Sim3> poses;
        for(const auto& n:p.nodes) {
            const double t=.04*(n.id+1);
            const g2o::Sim3 perturb(Eigen::Quaterniond(Eigen::AngleAxisd(t,Vector3d(1,2,3).normalized())),
                                     Vector3d(t,-.5*t,.2*t),std::exp(t/3));
            poses[n.id]=n.fixed ? n.target : perturb*n.before;
        }
        auto local=[&](unsigned long k) -> unsigned long {
            if(first && k<2) return 2;
            return std::min(k,9UL);
        };
        auto original=[&](unsigned long k) {
            const auto i=local(k);
            return native.nodes[k].before*native.nodes[i].before.inverse()*poses.at(i);
        };
        size_t informative=0,attached=0;
        for(const auto& orig:native.links) {
            const auto i=local(orig.i),j=local(orig.j);
            if(i==j || (!first && i<=4 && j<=4)) continue;
            ++informative;
            require(reduced.count(orig.kind),"informative ORB edge lost at interval boundary");
            const auto& e=reduced.at(orig.kind);
            auto si=poses.at(e.i),sj=poses.at(e.j);
            if(e.attached) {si=e.attached->at_i*si; sj=e.attached->at_j*sj; ++attached;}
            const auto raw=V1Math::Log(V1Math::Pose<double>::From(orig.measurement*original(orig.j)*original(orig.i).inverse()));
            const auto kept=V1Math::Log(V1Math::Pose<double>::From(e.measurement*sj*si.inverse()));
            require((raw-kept).norm()<1e-10,"cross-window residual changed under condensation");
        }
        require(informative==p.links.size() && attached>=2,"missing external motion constraints");
        std::cout<<"external ORB residuals preserved first="<<first<<" active="<<informative<<" attached="<<attached<<'\n';
    }
}

int main(int argc,char** argv) {
    if(argc==2) {
        Problem p;
        require(Load(argv[1],p) && !p.survey.empty(),"cannot load frozen joint graph");
        for(bool triangulate:{false,true}) {
            auto a=Joint::Optimize(Joint::Interval(p),triangulate,5,.7,nullptr);
            std::cout<<std::setprecision(17)<<"fit "<<triangulate<<' '<<a.accepted<<' '<<a.reason
                     <<' '<<a.initial[0].rmse<<' '<<a.initial[1].rmse<<' '<<a.final[0].rmse<<' '<<a.final[1].rmse
                     <<' '<<a.selected.final_cost<<' '<<a.seed_difference_m<<' '<<a.selected.iterations
                     <<' '<<a.selected.audit.normalized_gradient<<' '<<a.audit_start.audit.normalized_gradient
                     <<' '<<a.triangulation[1].min_ray_angle_deg<<' '<<a.triangulation[1].fit_m<<'\n';
            if(!a.selected.poses.empty()) for(const auto& [id,pose]:a.selected.poses) {
                std::cout<<"pose "<<triangulate<<' '<<id<<' '<<Center(pose).transpose()<<' '
                         <<pose.rotation().coeffs().transpose()<<' '<<pose.scale()<<'\n';
            }
        }
        return 0;
    }
    Problem native;
    native.span={0,3,7,10,true};
    Eigen::Quaterniond drift(Eigen::AngleAxisd(.06,Vector3d::UnitY()));
    g2o::Sim3 world_from_visual(drift,Vector3d(1.3,-.44,.31),1.08);
    std::map<unsigned long,g2o::Sim3> truth;
    for(int k=0;k<12;++k) {
        Node n; n.id=k; n.timestamp=.12*k; n.middle=k>3 && k<7; n.right=k>=7 && k<=10;
        const Vector3d c(.15*k,.08*std::sin(.4*k),.04*k);
        const Eigen::Quaterniond q(Eigen::AngleAxisd(.012*k,Vector3d::UnitY()));
        truth[k]=g2o::Sim3(q,-(q*c),1);
        n.before=Pose(Rigid(truth[k]*world_from_visual));
        n.geometric=Pose(g2o::SE3Quat(q,-(q*(c+Vector3d(.08,.02,.01)))));
        n.target=n.geometric;
        native.nodes.push_back(n);
        if(k) {Link e; e.i=k-1;e.j=k;e.measurement=native.nodes[k-1].before*n.before.inverse();e.kind="temporal";native.links.push_back(e);}
        if(k==1 || !(k<=3 || (k>=7 && k<=10))) continue;
        SurveyView v; v.id=k; v.left=k<=3; v.tag=v.left?7:9; v.intrinsic<<600,605,320,240;
        const Vector3d tag(v.left?-.4:1.8,.24,v.left?3.2:4.0);
        for(int j=0;j<4;++j) {
            v.world[j]=tag+Vector3d((j==0||j==3)?-.2:.2,j<2?-.2:.2,0);
            const auto p=truth[k].map(v.world[j]);
            v.image[j]=v.intrinsic.head<2>().cwiseProduct(p.head<2>()/p.z())+v.intrinsic.tail<2>();
        }
        native.survey.push_back(v);
    }
    verifyCrossWindowEdges(native);
    auto p=Joint::Interval(native); auto tri=p; std::array<Joint::SeedQuality,2> quality; std::string reason;
    require(Joint::TriangulatedSeed(tri,quality,reason),"multiview reconstruction");
    for(const auto& n:tri.nodes) if(!n.middle)
        require((Center(n.geometric)-Center(truth.at(n.id))).norm()<1e-7 &&
                n.geometric.rotation().angularDistance(truth.at(n.id).rotation())<1e-7,"board alignment direction");
    require(quality[0].fit_m<1e-8 && quality[1].image_rmse<1e-8,"individual rays / rigid square");
    auto collapsed=p;
    for(auto& n:collapsed.nodes) n.before=p.nodes.front().before;
    for(auto& v:collapsed.survey) if(!v.left) v.image=collapsed.survey.back().image;
    require(!Joint::TriangulatedSeed(collapsed,quality,reason),"unobservable depth must reject");
    for(bool triangulate:{false,true}) {
        const auto fitted=Joint::Optimize(p,triangulate,5,.7,nullptr);
        std::cout<<"synthetic seed="<<triangulate<<" reason="<<fitted.reason<<" gradient="<<fitted.selected.audit.normalized_gradient
                 <<" pixels="<<fitted.final[0].rmse<<","<<fitted.final[1].rmse<<" delta="<<fitted.seed_difference_m<<'\n';
        require(fitted.accepted,"joint noiseless solution must converge");
        require(fitted.final[0].rmse<1e-4 && fitted.final[1].rmse<1e-4,"reprojection to survey");
        const auto out=Joint::Publication(native,fitted.selected);
        require(out.size()==native.nodes.size(),"gap and tail coverage");
        for(const auto& [id,pose]:out)
            require((Center(pose)-Center(truth.at(id))).norm()<1e-3,"true trajectory including tail");
    }
}
