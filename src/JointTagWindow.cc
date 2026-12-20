#include "JointTagWindow.h"
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace ORB_SLAM3::WindowSim3Trial::Joint {
namespace {
using Poses=std::map<unsigned long,g2o::Sim3>;
using Vec=Eigen::Vector3d;

Eigen::Vector2d project(const SurveyView& v,const Vec& p) {
    return v.intrinsic.head<2>().cwiseProduct(p.head<2>()/p.z())+v.intrinsic.tail<2>();
}

double rightPredictionDistance(const Problem& problem, const Poses& held, const Poses& free) {
    double squared = 0;
    size_t count = 0;
    for(const auto& view : problem.survey) {
        if(view.left) continue;
        const auto a = Rigid(held.at(view.id));
        const auto b = Rigid(free.at(view.id));
        for(const auto& corner : view.world) {
            squared += (project(view, a.map(corner)) - project(view, b.map(corner))).squaredNorm();
            ++count;
        }
    }
    return std::sqrt(squared / count);
}

g2o::Sim3 blend(const g2o::Sim3& a,const g2o::Sim3& b,double w) {
    const Eigen::Quaterniond r=a.rotation().slerp(w,b.rotation()).normalized();
    const Vec c=(1-w)*Center(a)+w*Center(b);
    const double s=std::exp((1-w)*std::log(a.scale())+w*std::log(b.scale()));
    return g2o::Sim3(r,-s*(r*c),s);
}

bool estimateBoard(const std::vector<const SurveyView*>& visit,const Poses& visual,
                   g2o::Sim3& survey_from_visual,SeedQuality& quality) {
    if(visit.size()<2) return false;
    Eigen::Matrix<double,3,4> reconstructed, surveyed;
    const Vec origin=Center(visual.at(visit.front()->id));
    quality.min_ray_angle_deg=180;
    double pixel_sq=0;
    for(int j=0;j<4;++j) {
        Eigen::Matrix3d normal=Eigen::Matrix3d::Zero();
        Vec rhs=Vec::Zero();
        std::vector<Vec,Eigen::aligned_allocator<Vec>> rays;
        double max_angle=0;
        for(const SurveyView* v:visit) {
            const auto& pose=visual.at(v->id);
            const Eigen::Vector2d uv=(v->image[j]-v->intrinsic.tail<2>()).cwiseQuotient(v->intrinsic.head<2>());
            const Vec ray=pose.rotation().conjugate()*Vec(uv.x(),uv.y(),1).normalized();
            const Eigen::Matrix3d perp=Eigen::Matrix3d::Identity()-ray*ray.transpose();
            normal+=perp;
            rhs+=perp*(Center(pose)-origin);
            for(const Vec& other:rays) max_angle=std::max(max_angle,std::atan2(ray.cross(other).norm(),ray.dot(other)));
            rays.push_back(ray);
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(normal);
        if(eigen.info()!=Eigen::Success || eigen.eigenvalues()[0]<=
            64*std::numeric_limits<double>::epsilon()*eigen.eigenvalues()[2]) return false;
        const Vec point=origin+normal.ldlt().solve(rhs);
        if(!point.allFinite()) return false;
        reconstructed.col(j)=point;
        surveyed.col(j)=visit.front()->world[j];
        quality.min_ray_angle_deg=std::min(quality.min_ray_angle_deg,max_angle*180/std::acos(-1.0));
        for(const SurveyView* v:visit) {
            const Vec p=visual.at(v->id).map(point);
            if(p.z()<=0) return false;
            pixel_sq+=(project(*v,p)-v->image[j]).squaredNorm();
        }
    }
    // Fit one rigid surveyed template with one visual scale to all four ray intersections.
    // Survey coordinates and their actual measured shape are immutable.
    const Eigen::Matrix4d t=Eigen::umeyama(surveyed,reconstructed,true);
    const Eigen::Matrix3d scaled=t.topLeftCorner<3,3>();
    const double scale=std::cbrt(scaled.determinant());
    if(!t.allFinite() || !(scale>0)) return false;
    Eigen::Quaterniond rotation(scaled/scale);
    const g2o::Sim3 visual_from_survey(rotation.normalized(),t.topRightCorner<3,1>(),scale);
    survey_from_visual=visual_from_survey.inverse();
    double sq=0;
    for(int j=0;j<4;++j) sq+=(survey_from_visual.map(reconstructed.col(j))-surveyed.col(j)).squaredNorm();
    quality.fit_m=std::sqrt(sq/4);
    quality.image_rmse=std::sqrt(pixel_sq/(4*visit.size()));
    quality.visual_to_survey_scale=1/scale;
    return true;
}
}

Problem Interval(const Problem& native) {
    Problem p=native;
    p.nodes.clear(); p.links.clear(); p.twist_gauge=false;
    const auto& span=p.span;
    std::map<unsigned long,const Node*> nodes;
    for(const auto& n:native.nodes) nodes.emplace(n.id,&n);
    const auto head=nodes.lower_bound(span.left_begin)->first;
    auto attachment=[&](unsigned long id) {
        if(span.first && id<head) return head;
        if(id>span.right_end) return span.right_end;
        return id;
    };
    for(auto n:native.nodes) {
        if(attachment(n.id)!=n.id) continue;
        n.fixed=!span.first && n.id<=span.left_end;
        n.fixed_scale=false; n.position_prior=false;
        if(n.fixed) n.geometric=n.target;
        else n.target=n.geometric;
        p.nodes.push_back(n);
    }
    for(const auto& original:native.links) {
        const auto i=attachment(original.i), j=attachment(original.j);
        // Replacing identical endpoints, or two accepted fixed poses, leaves a constant cost.
        if(i==j || (!span.first && i<=span.left_end && j<=span.left_end)) continue;
        Link edge=original;
        edge.i=i; edge.j=j;
        if(i!=original.i || j!=original.j) {
            auto offsets=std::make_shared<EndpointOffsets>();
            offsets->at_i=nodes.at(original.i)->before*nodes.at(i)->before.inverse();
            offsets->at_j=nodes.at(original.j)->before*nodes.at(j)->before.inverse();
            if(original.attached) {
                offsets->at_i=original.attached->at_i*offsets->at_i;
                offsets->at_j=original.attached->at_j*offsets->at_j;
            }
            edge.attached=offsets;
        }
        p.links.push_back(edge);
    }
    return p;
}

bool TriangulatedSeed(Problem& p,std::array<SeedQuality,2>& quality,std::string& reason) {
    Poses visual,center,new_boundary;
    for(const auto& n:p.nodes) {visual.emplace(n.id,n.before); center.emplace(n.id,n.geometric);}
    for(int side=0;side<2;++side) {
        const bool left=side==0;
        if(left && !p.span.first) continue;
        std::vector<const SurveyView*> visit;
        for(const auto& v:p.survey) if(v.left==left) visit.push_back(&v);
        g2o::Sim3 board;
        if(!estimateBoard(visit,visual,board,quality[side])) {
            reason=left ? "left_multiview_geometry" : "right_multiview_geometry";
            return false;
        }
        for(const auto& n:p.nodes) if(left ? n.id<=p.span.left_end : n.id>=p.span.right_begin)
            new_boundary[n.id]=Pose(Rigid(n.before*board.inverse()),n.geometric.scale());
    }
    const auto a=center.find(p.span.left_end), b=center.lower_bound(p.span.right_begin);
    if(a==center.end() || b==center.end()) {reason="missing_seed_boundary"; return false;}
    const auto left_pose=new_boundary.count(a->first) ? new_boundary.at(a->first):a->second;
    const auto right_pose=new_boundary.at(b->first);
    double lt=0,rt=0;
    for(const auto& n:p.nodes) {if(n.id==a->first) lt=n.timestamp; if(n.id==b->first) rt=n.timestamp;}
    if(!(rt>lt)) {reason="invalid_seed_timestamps"; return false;}
    for(auto& n:p.nodes) {
        if(new_boundary.count(n.id)) n.geometric=new_boundary.at(n.id);
        else if(n.middle) {
            const g2o::Sim3 from_left=n.geometric*a->second.inverse()*left_pose;
            const g2o::Sim3 from_right=n.geometric*b->second.inverse()*right_pose;
            n.geometric=blend(from_left,from_right,(n.timestamp-lt)/(rt-lt));
        }
    }
    return true;
}

std::array<VisitFit,2> PixelFit(const Problem& p,const Poses& poses) {
    std::array<VisitFit,2> out{};
    for(auto& a:out) a.min_depth=std::numeric_limits<double>::infinity();
    for(const auto& v:p.survey) {
        auto& a=out[v.left ? 0:1];
        std::array<Eigen::Vector2d,4> projected;
        const auto& pose=poses.at(v.id);
        ++a.views;
        for(int j=0;j<4;++j) {
            const Vec camera=Rigid(pose).map(v.world[j]);
            a.min_depth=std::min(a.min_depth,camera.z());
            projected[j]=project(v,camera);
            const double px_sq=(projected[j]-v.image[j]).squaredNorm();
            a.rmse+=px_sq;
            if(camera.z()>0 && px_sq<=5.991) ++a.inliers;
        }
        double measured=0,predicted=0;
        for(int j=0;j<4;++j) {
            measured+=(v.image[j]-v.image[(j+1)%4]).norm();
            predicted+=(projected[j]-projected[(j+1)%4]).norm();
        }
        a.edge_ratio+=predicted/measured;
    }
    for(auto& a:out) if(a.views) {a.rmse=std::sqrt(a.rmse/(4*a.views)); a.edge_ratio/=a.views;}
    return out;
}

Outcome Optimize(Problem p,bool triangulate,double max_rmse,double min_inliers,bool* stop,
                 double pitch_radius_px,const Vec& up) {
    Outcome out;
    if(triangulate && !TriangulatedSeed(p,out.triangulation,out.reason)) return out;
    Poses initial;
    for(const auto& n:p.nodes) initial.emplace(n.id,n.geometric);
    out.initial=PixelFit(p,initial);
    for(const auto& a:out.initial) if(a.views<2 || !(a.min_depth>0) || !std::isfinite(a.rmse)) {
        out.reason="insufficient_or_invisible_initial_observations"; return out;
    }
    if(stop && *stop) {out.reason="external_stop"; return out;}
    if(!std::isfinite(pitch_radius_px) || pitch_radius_px<0) {out.reason="invalid_pitch_radius"; return out;}
    const Vec unit_up = up.normalized();
    bool hold_pitch = pitch_radius_px > 0;
    if(hold_pitch) {
        out.pitch_decision="testing_orb_pitch";
        const auto exit = std::find_if(p.nodes.begin(), p.nodes.end(),
            [&](const Node& n){ return n.id == p.span.right_end; });
        if(exit==p.nodes.end() || exit->fixed || !unit_up.allFinite() || !(up.norm()>0)) {
            out.reason="invalid_pitch_reference"; return out;
        }
        for(const auto* pose : {&exit->before, &exit->geometric}) {
            const Vec forward = pose->rotation().conjugate() * Vec::UnitZ();
            if(forward.cross(unit_up).norm()<1e-8) {out.reason="undefined_pitch_heading"; return out;}
        }
    }
    out.selected=Solve(p,true,stop,SolverMode::StrictV1,hold_pitch ? &unit_up : nullptr);
    if(CanApplyV1(out.selected) && hold_pitch) {
        out.held_px=PixelFit(p,out.selected.poses)[1].rmse;
        if(!std::isfinite(out.held_px)) {out.reason="invalid_held_pixels"; return out;}
        out.pitch_decision="orb_within_noise";
        if(out.held_px>pitch_radius_px) {
            if(stop && *stop) {out.reason="external_stop"; return out;}
            auto free=Solve(p,true,stop,SolverMode::StrictV1);
            if(!CanApplyV1(free)) {
                out.other_solve_s=free.elapsed_s;
                out.reason=std::string("free_")+StopReasonName(free.audit.reason); return out;
            }
            out.free_px=PixelFit(p,free.poses)[1].rmse;
            out.separation_px=rightPredictionDistance(p,out.selected.poses,free.poses);
            if(!std::isfinite(out.free_px) || !std::isfinite(out.separation_px)) {
                out.reason="invalid_competing_pixels"; return out;
            }
            if(out.free_px<=pitch_radius_px && out.separation_px>2*pitch_radius_px) {
                out.pitch_decision="separated";
                out.other_solve_s=out.selected.elapsed_s;
                out.selected=std::move(free);
                hold_pitch=false;
            } else {
                out.pitch_decision=out.free_px>pitch_radius_px ? "free_outside_noise" : "overlap";
                out.other_solve_s=free.elapsed_s;
            }
        }
    }
    if(!out.selected.poses.empty()) out.final=PixelFit(p,out.selected.poses);
    if(!CanApplyV1(out.selected)) {
        if(hold_pitch) out.pitch_decision="held_not_converged";
        out.reason=std::string(hold_pitch ? "held_" : "selected_")+StopReasonName(out.selected.audit.reason);
        return out;
    }
    if(stop && *stop) {out.reason="external_stop"; return out;}
    out.audit_start=Solve(p,false,stop,SolverMode::StrictV1,hold_pitch ? &unit_up : nullptr);
    if(!CanApplyV1(out.audit_start)) {out.reason=std::string("audit_")+StopReasonName(out.audit_start.audit.reason); return out;}
    for(const auto& n:p.nodes) out.seed_difference_m=std::max(out.seed_difference_m,
        (Center(out.selected.poses.at(n.id))-Center(out.audit_start.poses.at(n.id))).norm());
    if(!(out.seed_difference_m<0.1)) {out.reason="inconsistent_solutions"; return out;}
    for(const auto& a:out.final) if(!(a.min_depth>0 && a.rmse<=max_rmse &&
            a.inliers>=min_inliers*(4*a.views) && a.edge_ratio>=0.75 && a.edge_ratio<=1.35)) {
        out.reason="corner_acceptance"; return out;
    }
    out.accepted=true; out.reason="accepted";
    return out;
}

Poses Publication(const Problem& native,const Solution& fitted) {
    Poses out=fitted.poses, before;
    for(const auto& n:native.nodes) before.emplace(n.id,n.before);
    const auto head=fitted.poses.begin()->first;
    const auto tail=native.span.right_end;
    for(const auto& n:native.nodes) {
        if(n.id<head) out[n.id]=native.span.first ?
            n.before*before.at(head).inverse()*out.at(head):n.target;
        else if(n.id>tail) out[n.id]=n.before*before.at(tail).inverse()*out.at(tail);
    }
    // Keep the two-sided visual transfer for unobserved keyframes on a tag visit.
    // Each side supplies its solved rotation and scene scale, without inventing a pixel observation.
    for(const bool left:{true,false}) {
        if(left && !native.span.first) continue;
        std::set<unsigned long> anchors;
        std::map<unsigned long,double> times;
        for(const auto& v:native.survey) if(v.left==left) anchors.insert(v.id);
        for(const auto& n:native.nodes) times[n.id]=n.timestamp;
        for(const auto& n:native.nodes) {
            if(anchors.count(n.id)) continue;
            const auto hi=anchors.upper_bound(n.id);
            if(hi==anchors.end() || hi==anchors.begin()) continue;
            const auto a=*std::prev(hi), b=*hi;
            const double w=(n.timestamp-times.at(a))/(times.at(b)-times.at(a));
            out[n.id]=blend(n.before*before.at(a).inverse()*out.at(a),
                            n.before*before.at(b).inverse()*out.at(b),w);
        }
    }
    return out;
}
}
