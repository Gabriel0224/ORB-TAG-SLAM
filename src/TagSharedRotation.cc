#include "TagSharedRotation.h"
#include "JointTagWindow.h"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include "OptimizableTypes.h"
#include "Thirdparty/g2o/g2o/core/base_unary_edge.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_dense.h"

namespace ORB_SLAM3::TagSharedRotation {
using namespace WindowSim3Trial;
Rotation Fit(const std::vector<SurveyView>& views,const Poses& poses) {
    Rotation out;
    Eigen::Matrix3d h=Eigen::Matrix3d::Zero();
    std::vector<std::pair<Eigen::Vector3d,Eigen::Vector3d>> pairs;
    for(const auto& v:views) {
        const auto& p=poses.at(v.id);
        for(int k=0;k<4;++k) {
            Eigen::Vector3d ray((v.image[k].x()-v.intrinsic[2])/v.intrinsic[0],
                               (v.image[k].y()-v.intrinsic[3])/v.intrinsic[1],1);
            const Eigen::Vector3d a=(v.world[k]-Center(p)).normalized();
            const Eigen::Vector3d b=p.rotation().conjugate()*ray.normalized();
            if(!a.allFinite()||!b.allFinite())throw std::runtime_error("Invalid shared-rotation bearing");
            h+=a*b.transpose();pairs.emplace_back(a,b);out.before_cost+=(a-b).squaredNorm();
        }
    }
    if(pairs.empty())throw std::runtime_error("Shared rotation has no tag observations");
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(h,Eigen::ComputeFullU|Eigen::ComputeFullV);
    Eigen::Matrix3d det=Eigen::Matrix3d::Identity();
    det(2,2)=(svd.matrixU()*svd.matrixV().transpose()).determinant()<0 ? -1:1;
    out.world_change=svd.matrixU()*det*svd.matrixV().transpose();
    out.singular_values=svd.singularValues();out.bearings=pairs.size();
    for(const auto& [a,b]:pairs)out.after_cost+=(a-out.world_change*b).squaredNorm();
    if(!out.world_change.allFinite()||out.after_cost>out.before_cost+1e-12)
        throw std::runtime_error("Shared rotation failed finite/nonincrease check");
    return out;
}
g2o::Sim3 Apply(const g2o::Sim3& pose,const Rotation& rotation) {
    const Eigen::Matrix3d r=pose.rotation().toRotationMatrix()*rotation.world_change.transpose();
    return g2o::Sim3(Eigen::Quaterniond(r),-pose.scale()*r*Center(pose),pose.scale());
}
// Native OptimizeSim3's Sim3 vertex, LM and Huber objective. The only new
// factor adapts its projection to an already known monocular observation pose
// and an immutable surveyed corner. No independent camera/map is optimized.
namespace {
class InitializationCorner final : public g2o::BaseUnaryEdge<2,Eigen::Vector2d,ORB_SLAM3::VertexSim3Expmap> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d world,center;
    Eigen::Matrix3d camera_rotation;
    Eigen::Vector4d intrinsic;
    Eigen::Vector3d cameraPoint() const {
        const auto* vertex=static_cast<const ORB_SLAM3::VertexSim3Expmap*>(_vertices[0]);
        return camera_rotation*(vertex->estimate().map(world)-center);
    }
    void computeError() override {
        const auto p=cameraPoint();
        _error=intrinsic.head<2>().cwiseProduct(p.head<2>()/p.z())+intrinsic.tail<2>()-_measurement;
    }
    Eigen::Matrix<double,2,7> Jacobian() const {
        const auto* vertex=static_cast<const ORB_SLAM3::VertexSim3Expmap*>(_vertices[0]);
        const Eigen::Vector3d p=vertex->estimate().map(world),q=cameraPoint();
        Eigen::Matrix3d hat;hat<<0,-p.z(),p.y(),p.z(),0,-p.x(),-p.y(),p.x(),0;
        Eigen::Matrix<double,3,7> tangent;
        tangent.leftCols<3>()=-hat;tangent.middleCols<3>(3)=Eigen::Matrix3d::Identity();tangent.col(6)=p;
        Eigen::Matrix<double,2,3> projection;
        projection<<intrinsic[0]/q.z(),0,-intrinsic[0]*q.x()/(q.z()*q.z()),
                    0,intrinsic[1]/q.z(),-intrinsic[1]*q.y()/(q.z()*q.z());
        return projection*camera_rotation*tangent;
    }
    void linearizeOplus() override {_jacobianOplusXi=Jacobian();}
    bool read(std::istream&) override {return false;}
    bool write(std::ostream&) const override {return false;}
};
}
MetricAlignment RefineAlignment(const std::vector<SurveyView>& views,const Poses& source,std::ostream& audit) {
    if(views.empty())throw std::runtime_error("Tag initialization has no measured views");
    // Parameter centering changes coordinates only, not observations or priors.
    Eigen::Vector3d origin=Eigen::Vector3d::Zero();
    for(const auto& corner:views.front().world)origin+=corner/4.;
    g2o::SparseOptimizer optimizer;
    auto* linear=new g2o::LinearSolverDense<g2o::BlockSolverX::PoseMatrixType>;
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(new g2o::BlockSolverX(linear)));
    auto* vertex=new ORB_SLAM3::VertexSim3Expmap;
    vertex->setId(0);vertex->_fix_scale=false;vertex->setFixed(false);vertex->setEstimate(g2o::Sim3());
    optimizer.addVertex(vertex);
    std::vector<InitializationCorner*> edges;
    for(const auto& view:views)for(int k=0;k<4;++k) {
        const auto& pose=source.at(view.id);
        auto* edge=new InitializationCorner;
        edge->setVertex(0,vertex);edge->setMeasurement(view.image[k]);
        edge->setInformation(Eigen::Matrix2d::Identity());
        edge->world=view.world[k]-origin;edge->center=Center(pose)-origin;
        edge->camera_rotation=pose.rotation().toRotationMatrix();edge->intrinsic=view.intrinsic;
        auto* kernel=new g2o::RobustKernelHuber;kernel->setDelta(std::sqrt(5.991));edge->setRobustKernel(kernel);
        optimizer.addEdge(edge);edges.push_back(edge);
    }
    auto metrics=[&](double* gradient) {
        double cost=0;Eigen::Matrix<double,7,1> g=Eigen::Matrix<double,7,1>::Zero(),norm=g;
        for(auto* edge:edges) {
            edge->computeError();const auto point=edge->cameraPoint();
            if(!point.allFinite()||point.z()<=1e-9)throw std::runtime_error("Invalid initialization corner depth");
            Eigen::Vector3d rho;edge->robustKernel()->robustify(edge->chi2(),rho);cost+=rho[0];
            if(gradient) {const auto j=edge->Jacobian();g+=rho[1]*j.transpose()*edge->error();
                norm+=rho[1]*j.array().square().colwise().sum().transpose().matrix();}
        }
        if(gradient) {*gradient=0;for(int k=0;k<7;++k)*gradient=std::max(*gradient,
            std::abs(g[k])/std::max(1e-30,std::sqrt(norm[k]))/std::max(1.,std::sqrt(cost)));}
        return cost;
    };
    const double before=metrics(nullptr);
    if(!optimizer.initializeOptimization())throw std::runtime_error("Tag initialization optimizer failed to initialize");
    // Native Sim3 refinement / BA use ten iterations with native LM stopping.
    const int iterations=optimizer.optimize(10);
    double gradient=0;const double after=metrics(&gradient);
    const auto centered=vertex->estimate();
    const g2o::Sim3 inverse(centered.rotation(),
        origin+centered.translation()-centered.scale()*(centered.rotation()*origin),centered.scale());
    const auto change=inverse.inverse();
    audit<<std::setprecision(17)<<"[TagInitializationJoint] method=native_sim3_reprojection views="<<views.size()
         <<" before="<<before<<" after="<<after<<" iterations="<<iterations<<" gradient="<<gradient
         <<" scale="<<change.scale()<<" rotation_deg="<<Eigen::AngleAxisd(change.rotation().toRotationMatrix()).angle()*180/std::acos(-1.)<<'\n';
    if(!change.rotation().coeffs().allFinite()||!change.translation().allFinite()||!(change.scale()>0)||
       !std::isfinite(gradient)||!std::isfinite(after)||after>before+1e-10)
        throw std::runtime_error("Tag initialization failed finite or nonincrease checks");
    return {change.rotation().toRotationMatrix(),change.translation(),change.scale()};
}

// Transport the two measured scene scales over the existing visual path.
// No point/map accesses: this only changes relative measurements in the job.
void TransportAnchorScale(Problem& graph) {
    const auto& nodes=graph.nodes;
    const size_t count=nodes.size();
    size_t left=0, right=count;
    for(size_t i=0;i<count;++i) {
        if(nodes[i].id==graph.span.left_end)left=i;
        if(nodes[i].id==graph.span.right_begin)right=i;
    }
    if(right>=count || left>=right || nodes[left].id!=graph.span.left_end)
        throw std::logic_error("Invalid measured interval for scale transport");

    const double duration=nodes[right].timestamp-nodes[left].timestamp;
    const auto from_left=nodes[left].target.inverse()*nodes[left].before;
    const auto from_right=nodes[right].target.inverse()*nodes[right].before;
    const auto gap=[&](size_t i)->Eigen::Vector3d {
        const Eigen::Vector3d c=Center(nodes[i].before);
        return from_left.map(c)-from_right.map(c);
    };
    // Integrated squared disagreement of the two endpoint transforms on
    // each linear step. Minimize the cost of changing the blend coordinate.
    std::vector<double> motion(count), disagreement(count), scale(count);
    auto prev=gap(left);
    bool has_zero=false;
    for(size_t i=left+1;i<=right;++i) {
        const auto& a=nodes[i-1];const auto& b=nodes[i];
        const double h=(b.timestamp-a.timestamp)/duration;
        if(!(h>0.) || !std::isfinite(h))throw std::logic_error("Invalid observation times");
        const double angle=a.before.rotation().angularDistance(b.before.rotation());
        motion[i]=h+angle*angle/h;
        const Eigen::Vector3d next=gap(i);
        disagreement[i]=(prev.squaredNorm()+prev.dot(next)+next.squaredNorm())/3.;
        has_zero|=(disagreement[i]==0.);
        prev=next;
    }
    double total=0.;
    for(size_t i=left+1;i<=right;++i) {
        // A zero-cost span carries the change exactly in the degenerate case.
        total+=has_zero ? (disagreement[i]==0. ? motion[i] : 0.) : motion[i]/disagreement[i];
        motion[i]=total;
    }
    if(!(total>0.) || !std::isfinite(total))throw std::runtime_error("Invalid transport integral");

    // Preserve old rotations. Integrate scaled displacements before taking
    // relative Sim3s, so a long link includes all intervening scale changes.
    std::map<unsigned long,g2o::Sim3> path;
    Eigen::Vector3d center=Center(nodes.front().before);
    for(size_t i=0;i<count;++i) {
        const auto& n=nodes[i];
        if(i>left && i<right) {
            const double t=motion[i]/total;
            scale[i]=(1.-t)*from_left.scale()+t*from_right.scale();
        } else scale[i]=n.before.scale()/n.target.scale();
        if(i)center+=0.5*(scale[i-1]+scale[i])*(Center(n.before)-Center(nodes[i-1].before));
        const auto q=n.before.rotation();
        path.emplace(n.id,g2o::Sim3(q,-(q*center)/scale[i],1./scale[i]));
    }
    for(auto& e:graph.links) {
        if((e.i>graph.span.left_end && e.i<graph.span.right_begin) ||
           (e.j>graph.span.left_end && e.j<graph.span.right_begin))
            e.measurement=path.at(e.i)*path.at(e.j).inverse();
    }
}

Window SolveWindow(const Problem& native,bool* stop,std::ostream& audit) {
    Window out;out.prepared=native;Poses observed;
    for(const auto& n:native.nodes) {
        observed[n.id]=n.geometric;
        const bool measured=std::any_of(native.survey.begin(),native.survey.end(),
            [&](const SurveyView& v) {return v.id==n.id && (!v.left||native.span.first);});
        if(measured) {
            const auto rotation=n.before.rotation();
            observed[n.id]=g2o::Sim3(rotation,
                -n.geometric.scale()*(rotation*Center(n.geometric)),n.geometric.scale());
        }
    }
    for(const auto& v:native.survey)if(!v.left||native.span.first) {
        if(stop&&*stop)return out;
        const auto fit=TagCornerRange::Fit(v,observed.at(v.id));
        if(!fit.converged)throw std::runtime_error("Shared window four-corner position failed");
        observed[v.id]=fit.pose;
        audit<<std::setprecision(17)<<"[SharedWindowPosition] kf="<<v.id<<" gradient="<<fit.gradient
             <<" before_cost="<<fit.before_cost<<" after_cost="<<fit.after_cost<<'\n';
    }
    for(bool left:{true,false}) {
        if(left&&!native.span.first)continue;
        std::vector<SurveyView> visit;
        for(const auto& v:native.survey)if(v.left==left)visit.push_back(v);
        const auto fit=Fit(visit,observed);
        for(const auto& v:visit)observed[v.id]=Apply(observed.at(v.id),fit);
        const Eigen::AngleAxisd aa(fit.world_change);
        audit<<std::setprecision(17)<<"[SharedWindowRotation] left="<<left<<" bearings="<<fit.bearings
             <<" before_cost="<<fit.before_cost<<" after_cost="<<fit.after_cost
             <<" rotation_deg="<<aa.angle()*180/std::acos(-1.0)<<'\n';
    }
    // Estimate the outgoing map scale from camera motion across all right-tag
    // views with equal weight. Update only the Sim3 scale so the fitted camera
    // centers and rotations stay fixed.
    Poses visual;
    for(const auto& n:native.nodes)visual.emplace(n.id,n.before);
    const auto right=native.span.right_end;
    const Eigen::Matrix3d world_change=
        observed.at(right).rotation().toRotationMatrix().transpose()*
        visual.at(right).rotation().toRotationMatrix();
    Eigen::Vector3d visual_mean=Eigen::Vector3d::Zero(), measured_mean=Eigen::Vector3d::Zero();
    size_t count=0;
    for(const auto& view:native.survey)if(!view.left) {
        visual_mean+=world_change*Center(visual.at(view.id));
        measured_mean+=Center(observed.at(view.id));++count;
    }
    if(count<2)throw std::runtime_error("Exit scale requires multiple measured camera positions");
    visual_mean/=count;measured_mean/=count;
    double numerator=0,denominator=0;
    for(const auto& view:native.survey)if(!view.left) {
        const Eigen::Vector3d a=world_change*Center(visual.at(view.id))-visual_mean;
        const Eigen::Vector3d b=Center(observed.at(view.id))-measured_mean;
        numerator+=a.dot(b);denominator+=a.squaredNorm();
    }
    const double exit_scale=numerator/denominator;
    if(!(denominator>0) || !(exit_scale>0) || !std::isfinite(exit_scale))
        throw std::runtime_error("Exit scale has no finite positive geometric solution");
    audit<<std::setprecision(17)<<"[TagExitScaleExperiment] views="<<count
         <<" inherited_scale="<<1/observed.at(right).scale()
         <<" measured_motion_scale="<<exit_scale<<" visual_spread="<<denominator
         <<" source=right_tag_camera_motion gt_used=0\n";
    for(const auto& view:native.survey)if(!view.left)
        observed.at(view.id)=Pose(Rigid(observed.at(view.id)),1/exit_scale);
    // Publish measured boundary poses from the original visual relations.
    // Frames already in the snapshot and frames arriving during the solve must
    // use the same pre-correction reference, not the geometric seed.
    Solution fitted;
    for(const auto& n:native.nodes)
        if(n.id>=native.span.left_begin&&n.id<=native.span.right_end)
            fitted.poses[n.id]=observed.at(n.id);
    const auto boundary=Joint::Publication(native,fitted);
    for(auto& n:out.prepared.nodes) {
        n.geometric=boundary.at(n.id);
        if(n.fixed)n.target=n.geometric;
    }
    TransportAnchorScale(out.prepared);
    out.fitted=TagCornerRange::SolveFixedWindow(out.prepared,stop);
    return out;
}
}
