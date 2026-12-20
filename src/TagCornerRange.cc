#include "TagCornerRange.h"
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ORB_SLAM3::TagCornerRange {
namespace {
using Residual=Eigen::Matrix<double,8,1>;
class PositionCost final {
public:
    const WindowSim3Trial::SurveyView view;
    const Eigen::Matrix3d rotation;
    const Eigen::Vector3d center;
    PositionCost(const WindowSim3Trial::SurveyView& v,const g2o::Sim3& p):
        view(v),rotation(p.rotation().toRotationMatrix()),center(WindowSim3Trial::Center(p)) {}
    Residual residual(const Eigen::Vector3d& offset) const {
        Residual result;
        for(int j=0;j<4;++j) {
            const Eigen::Vector3d p=rotation*(view.world[j]-center)+offset;
            if(p.z()<=1e-9) {
                result.segment<2>(j*2).setConstant(1e6+std::abs(p.z()));
                continue;
            }
            Eigen::Vector2d e=view.intrinsic.head<2>().cwiseProduct(p.head<2>()/p.z())+
                              view.intrinsic.tail<2>()-view.image[j];
            const double norm=e.norm(),delta=std::sqrt(5.991);
            if(norm>delta)e*=std::sqrt(delta*(2*norm-delta))/norm;
            result.segment<2>(j*2)=e;
        }
        return result;
    }
    // Exact Jacobian of the same sqrt(Huber) residual used by the existing
    // normalized-gradient gate. Finite differences can straddle the Huber
    // boundary and falsely reject a converged Newton solution.
    Eigen::Matrix<double,8,3> jacobian(const Eigen::Vector3d& x) const {
        Eigen::Matrix<double,8,3> result;
        for(int k=0;k<4;++k) {
            const Eigen::Vector3d p=rotation*(view.world[k]-center)+x;
            if(p.z()<=1e-9) {
                result.row(2*k)<<0,0,p.z()<0 ? -1:1;
                result.row(2*k+1)=result.row(2*k);
                continue;
            }
            const Eigen::Vector2d e=view.intrinsic.head<2>().cwiseProduct(p.head<2>()/p.z())+
                view.intrinsic.tail<2>()-view.image[k];
            Eigen::Matrix<double,2,3> j;
            j<<view.intrinsic[0]/p.z(),0,-view.intrinsic[0]*p.x()/(p.z()*p.z()),
               0,view.intrinsic[1]/p.z(),-view.intrinsic[1]*p.y()/(p.z()*p.z());
            const double norm=e.norm(),delta=std::sqrt(5.991);
            if(norm>delta) {
                const double root=std::sqrt(delta*(2*norm-delta));
                const double d=delta/(root*norm*norm)-root/(norm*norm*norm);
                j=((root/norm)*Eigen::Matrix2d::Identity()+d*e*e.transpose())*j;
            }
            result.block<2,3>(2*k,0)=j;
        }
        return result;
    }
    // Exact gradient and Hessian of one half of the SAME paired-Huber
    // reprojection cost. Differentiating sqrt(rho)*e/|e| and using only J'J
    // discards curvature that matters when several corners are Huber outliers.
    bool differentials(const Eigen::Vector3d& offset,Eigen::Vector3d& gradient,
                       Eigen::Matrix3d& hessian) const {
        gradient.setZero();hessian.setZero();
        for(int k=0;k<4;++k) {
            const Eigen::Vector3d p=rotation*(view.world[k]-center)+offset;
            if(!p.allFinite() || p.z()<=1e-9)return false;
            const double iz=1/p.z(),iz2=iz*iz,iz3=iz2*iz;
            const double fx=view.intrinsic[0],fy=view.intrinsic[1];
            const Eigen::Vector2d e=view.intrinsic.head<2>().cwiseProduct(p.head<2>()*iz)+
                view.intrinsic.tail<2>()-view.image[k];
            Eigen::Matrix<double,2,3> j;
            j<<fx*iz,0,-fx*p.x()*iz2,0,fy*iz,-fy*p.y()*iz2;
            const double norm=e.norm(),delta=std::sqrt(5.991);
            const double first=norm>delta ? delta/norm:1;
            const double second=norm>delta ? -delta/(2*norm*norm*norm):0;
            const Eigen::Vector3d direction=j.transpose()*e;
            gradient.noalias()+=first*direction;
            hessian.noalias()+=first*j.transpose()*j+2*second*direction*direction.transpose();
            Eigen::Matrix3d projection=Eigen::Matrix3d::Zero();
            projection(0,2)=projection(2,0)=-first*e.x()*fx*iz2;
            projection(1,2)=projection(2,1)=-first*e.y()*fy*iz2;
            projection(2,2)=2*first*(e.x()*fx*p.x()+e.y()*fy*p.y())*iz3;
            hessian+=projection;
        }
        return gradient.allFinite() && hessian.allFinite();
    }
    bool positiveDepth(const Eigen::Vector3d& offset) const {
        for(const auto& point:view.world) {
            const Eigen::Vector3d p=rotation*(point-center)+offset;
            if(!p.allFinite() || p.z()<=1e-9)return false;
        }
        return true;
    }

};
}

Result Fit(const WindowSim3Trial::SurveyView& v,const g2o::Sim3& p) {
    Result out;out.pose=p;
    const PositionCost cost(v,p);
    out.before_cost=cost.residual(Eigen::Vector3d::Zero()).squaredNorm();
    // At a fixed camera rotation, each measured bearing gives two linear
    // equations for camera-space translation. Use their least-squares solution
    // as the starting point of the SAME robust reprojection objective below.
    // A drifted map position is not a reliable numerical starting point.
    Eigen::Matrix<double,8,3> design;
    Residual target;
    for(int k=0;k<4;++k) {
        const Eigen::Vector3d point=cost.rotation*(v.world[k]-cost.center);
        const double u=v.image[k].x()-v.intrinsic[2];
        const double w=v.image[k].y()-v.intrinsic[3];
        design.row(2*k)<<v.intrinsic[0],0,-u;
        design.row(2*k+1)<<0,v.intrinsic[1],-w;
        target[2*k]=u*point.z()-v.intrinsic[0]*point.x();
        target[2*k+1]=w*point.z()-v.intrinsic[1]*point.y();
    }
    if(!design.allFinite() || !target.allFinite()) return out;
    const auto qr=design.colPivHouseholderQr();
    if(qr.rank()!=3) return out;
    const Eigen::Vector3d initial=qr.solve(target);
    if(!initial.allFinite()) return out;
    Eigen::Vector3d offset=initial;
    // Damped Newton with Armijo backtracking (c1=1e-4, beta=1/2).
    // The trial budget includes every rejected step of the line search.
    constexpr int max_trials=80;
    constexpr double step_tolerance=1e-10;
    int trials=0;
    while(trials<max_trials) {
        Eigen::Vector3d gradient;
        Eigen::Matrix3d hessian;
        if(!cost.differentials(offset,gradient,hessian))break;
        hessian=(0.5*(hessian+hessian.transpose())).eval();
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(hessian);
        if(spectrum.info()!=Eigen::Success)break;
        // A spectral shift makes an indefinite Newton model positive definite.
        // The floor depends only on floating-point resolution and curvature,
        // never on a sequence, tag, residual acceptance gate, or GT.
        const double floor=std::sqrt(std::numeric_limits<double>::epsilon())*
            std::max(1.0,spectrum.eigenvalues().cwiseAbs().maxCoeff());
        const double damping=std::max(0.0,floor-spectrum.eigenvalues().minCoeff());
        const Eigen::Vector3d direction=-spectrum.eigenvectors()*
            (spectrum.eigenvalues().array()+damping).inverse().matrix().asDiagonal()*
            spectrum.eigenvectors().transpose()*gradient;
        if(!direction.allFinite() || direction.lpNorm<Eigen::Infinity>()<step_tolerance)break;
        const double slope=gradient.dot(direction);
        if(!(slope<0) || !std::isfinite(slope))break;
        const double before=cost.residual(offset).squaredNorm();
        double fraction=1;
        bool accepted=false;
        while(trials<max_trials) {
            ++trials;
            const Eigen::Vector3d candidate=offset+fraction*direction;
            const double after=cost.residual(candidate).squaredNorm();
            if(cost.positiveDepth(candidate) && std::isfinite(after) && after<before &&
               after<=before+2e-4*fraction*slope) {
                offset=candidate;accepted=true;break;
            }
            fraction*=0.5;
            if(fraction*direction.lpNorm<Eigen::Infinity>()<step_tolerance)break;
        }
        if(!accepted)break;
    }
    out.iterations=trials==max_trials ? -trials:trials;
    const Residual residual=cost.residual(offset);
    const auto j=cost.jacobian(offset);
    const Eigen::Vector3d gradient=j.transpose()*residual;
    out.after_cost=residual.squaredNorm();out.gradient=0;
    for(int k=0;k<3;++k)
        out.gradient=std::max(out.gradient,std::abs(gradient[k])/std::max(1e-30,j.col(k).norm()));
    out.gradient/=std::max(1.0,residual.norm());
    // Copy the original quaternion, rather than solving or rebuilding a rotation.
    const Eigen::Vector3d center=cost.center-cost.rotation.transpose()*offset;
    out.pose=g2o::Sim3(p.rotation(),-p.scale()*cost.rotation*center,p.scale());
    out.min_depth=std::numeric_limits<double>::infinity();
    for(const auto& point:v.world)out.min_depth=std::min(out.min_depth,(cost.rotation*(point-center)).z());
    out.converged=offset.allFinite() && residual.allFinite() && out.min_depth>0 &&
        out.after_cost<=out.before_cost+1e-10 && out.gradient<=1e-6;
    return out;
}
FixedWindow SolveFixedWindow(const WindowSim3Trial::Problem& input,bool* stop) {
    using namespace WindowSim3Trial;
    FixedWindow out;auto problem=input;problem.survey.clear();
    if(stop&&*stop)return out;
    out.raw=Solve(problem,false,stop,SolverMode::StrictV1);
    if((stop&&*stop)||out.raw.audit.reason==StopReason::ExternalStop)return out;
    out.selected=Solve(problem,true,stop,SolverMode::StrictV1);
    if((stop&&*stop)||out.selected.audit.reason==StopReason::ExternalStop)return out;
    if(!CanApplyV1(out.raw)||!CanApplyV1(out.selected))
        throw std::runtime_error("Fixed-boundary window did not converge for both seeds");
    for(const auto& n:problem.nodes)
        out.seed_difference_m=std::max(out.seed_difference_m,
            (Center(out.raw.poses.at(n.id))-Center(out.selected.poses.at(n.id))).norm());
    if(!std::isfinite(out.seed_difference_m)||out.seed_difference_m>=.1)
        throw std::runtime_error("Fixed-boundary seed centers differ by at least 0.1 m");
    for(const auto& n:problem.nodes)if(!n.middle)
        out.selected.poses[n.id]=Pose(Rigid(n.geometric),out.selected.poses.at(n.id).scale());
    out.accepted=true;
    return out;
}
}
