#include "WindowSim3Trial.h"
#include "WindowSim3V1Solver.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/core/sparse_optimizer.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace ORB_SLAM3 { namespace WindowSim3Trial {
const char* StopReasonName(StopReason reason) {
    switch(reason) {
    case StopReason::NotRun:return "not_run";
    case StopReason::GradientConverged:return "gradient_converged";
    case StopReason::IterationLimit:return "iteration_limit";
    case StopReason::StalledNonconverged:return "stalled_nonconverged";
    case StopReason::StructureFailure:return "structure_failure";
    case StopReason::LinearFailure:return "linear_failure";
    case StopReason::Nonfinite:return "nonfinite";
    case StopReason::ExternalStop:return "external_stop";
    }
    return "unknown";
}
Eigen::Vector3d Center(const g2o::Sim3& p) { return p.inverse().map(Eigen::Vector3d::Zero()); }
g2o::Sim3 Pose(const g2o::SE3Quat& p, double s) {
    return g2o::Sim3(p.rotation(), s*p.translation(), s);
}
g2o::SE3Quat Rigid(const g2o::Sim3& p) {
    return g2o::SE3Quat(p.rotation(), p.translation()/p.scale());
}
double OpticalElevation(const g2o::Sim3& pose, const Eigen::Vector3d& up) {
    const Eigen::Vector3d forward = pose.rotation().conjugate() * Eigen::Vector3d::UnitZ();
    return std::atan2(forward.dot(up), forward.cross(up).norm());
}
namespace {
g2o::Sim3 FromCamera(const Eigen::Quaterniond& world_from_camera,
                     const Eigen::Vector3d& center, double scale) {
    const Eigen::Quaterniond cw = world_from_camera.normalized().conjugate();
    return g2o::Sim3(cw, -scale * (cw * center), scale);
}

g2o::Sim3 SetElevation(const g2o::Sim3& pose, double elevation, const Eigen::Vector3d& up,
                       const Eigen::Vector3d& board_center) {
    const Eigen::Quaterniond wc = pose.rotation().conjugate();
    const Eigen::Vector3d right = (wc * Eigen::Vector3d::UnitZ()).cross(up).normalized();
    const Eigen::Quaterniond tilt(Eigen::AngleAxisd(elevation - OpticalElevation(pose, up), right));
    // Rotate the starting camera about the surveyed board center. Its camera-frame
    // coordinates and depth then stay exactly the same as in the multiview seed.
    // The center remains free throughout the subsequent constrained solve.
    const Eigen::Vector3d center = board_center + tilt * (Center(pose) - board_center);
    return FromCamera(tilt * wc, center, pose.scale());
}

// Heading about world up and bank about the optical axis preserve optical elevation.
// Translation and scale are free. Column 2 of this fixed-size g2o block stays zero.
class FixedExitPitchVertex final : public V1::Vertex {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    explicit FixedExitPitchVertex(const Eigen::Vector3d& up) : up_(up) {}
    void oplusImpl(const double* data) override {
        const Eigen::Map<const g2o::Vector7d> step(data);
        if(step[0]==0 && step[1]==0 && step.tail<4>().isZero(0)) return;
        const auto& old = estimate();
        const Eigen::Quaterniond wc = old.rotation().conjugate();
        const Eigen::Quaterniond heading(Eigen::AngleAxisd(step[0], up_));
        const Eigen::Quaterniond bank(Eigen::AngleAxisd(step[1], Eigen::Vector3d::UnitZ()));
        const Eigen::Vector3d center = Center(old) - wc * (step.segment<3>(3) / old.scale());
        const double scale = old.scale() * std::exp(_fix_scale ? 0.0 : step[6]);
        setEstimate(FromCamera(heading * wc * bank, center, scale));
    }
private:
    Eigen::Vector3d up_;
};
class CenterEdge : public g2o::BaseUnaryEdge<3, Eigen::Vector3d, g2o::VertexSim3Expmap> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    void computeError() override {
        _error = Center(static_cast<const g2o::VertexSim3Expmap*>(_vertices[0])->estimate()) - _measurement;
    }
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};
// A measured world corner contributes a pixel observation to its own Sim3 camera.
class SurveyPixelEdge : public g2o::BaseUnaryEdge<2, Eigen::Vector2d, g2o::VertexSim3Expmap> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d world;
    Eigen::Vector4d intrinsic;
    Eigen::Vector3d cameraPoint() const {
        return static_cast<const g2o::VertexSim3Expmap*>(_vertices[0])->estimate().map(world);
    }
    void computeError() override {
        const auto p=cameraPoint();
        _error=intrinsic.head<2>().cwiseProduct(p.head<2>()/p.z())+intrinsic.tail<2>()-_measurement;
    }
    void linearizeOplus() override {
        const auto p=cameraPoint();
        Eigen::Matrix<double,2,3> j;
        j << intrinsic[0]/p.z(), 0, -intrinsic[0]*p.x()/(p.z()*p.z()),
             0, intrinsic[1]/p.z(), -intrinsic[1]*p.y()/(p.z()*p.z());
        Eigen::Matrix3d cross;
        cross << 0,p.z(),-p.y(), -p.z(),0,p.x(), p.y(),-p.x(),0;
        _jacobianOplusXi.leftCols<3>()=j*cross;
        _jacobianOplusXi.middleCols<3>(3)=j;
        _jacobianOplusXi.col(6).setZero();
    }
    bool read(std::istream&) override {return false;}
    bool write(std::ostream&) const override {return false;}
};
// A prefix or tail keyframe can move rigidly with a solved endpoint. Keep the
// original relative error (including the original tangent metric), not a reweighted surrogate.
class AttachedMotionEdge final : public V1::RelativeEdge {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    EndpointOffsets offsets;
    void computeError() override {
        const auto* j=static_cast<const g2o::VertexSim3Expmap*>(_vertices[0]);
        const auto* i=static_cast<const g2o::VertexSim3Expmap*>(_vertices[1]);
        const auto original_j=offsets.at_j*j->estimate();
        const auto original_i=offsets.at_i*i->estimate();
        _error=V1Math::Log(V1Math::Pose<double>::From(_measurement*original_j*original_i.inverse()));
    }
};
class HeightEdge : public g2o::BaseUnaryEdge<1, double, g2o::VertexSim3Expmap> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d axis;
    void computeError() override {
        _error[0] = axis.dot(Center(static_cast<const g2o::VertexSim3Expmap*>(_vertices[0])->estimate())) - _measurement;
    }
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};
class TwistGauge : public g2o::BaseUnaryEdge<1, double, g2o::VertexSim3Expmap> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d axis;
    Eigen::Matrix3d reference;
    void computeError() override {
        const auto& p = static_cast<const g2o::VertexSim3Expmap*>(_vertices[0])->estimate();
        Eigen::AngleAxisd a(reference.transpose()*p.rotation().toRotationMatrix());
        _error[0] = axis.dot(a.axis()*a.angle());
    }
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};
using TaggedEdges = std::vector<std::pair<std::string, g2o::OptimizableGraph::Edge*> >;
double Costs(const TaggedEdges& edges, std::map<std::string, double>& costs) {
    double total = 0;
    for(const auto& row : edges) {
        row.second->computeError();
        double cost = row.second->chi2();
        if(row.second->robustKernel()) {
            Eigen::Vector3d rho;
            row.second->robustKernel()->robustify(cost, rho);
            cost = rho[0];
        }
        costs[row.first] += cost;
        total += cost;
    }
    return total;
}
void WritePose(std::ostream& f, const g2o::Sim3& p) {
    const auto q = p.rotation(); const auto t = p.translation();
    f << ' ' << p.scale() << ' ' << q.w() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z()
      << ' ' << t.x() << ' ' << t.y() << ' ' << t.z();
}
g2o::Sim3 ReadPose(std::istream& f) {
    double s,w,x,y,z,tx,ty,tz;
    f >> s >> w >> x >> y >> z >> tx >> ty >> tz;
    return g2o::Sim3(Eigen::Quaterniond(w,x,y,z), Eigen::Vector3d(tx,ty,tz), s);
}
}
Solution Solve(const Problem& problem, bool geometric_seed, bool* stop, SolverMode mode,
               const Eigen::Vector3d* fixed_exit_pitch_up) {
    const auto start = std::chrono::steady_clock::now();
    g2o::SparseOptimizer optimizer;
    auto* linear = new g2o::LinearSolverEigen<g2o::BlockSolver_7_3::PoseMatrixType>();
    auto* block = new g2o::BlockSolver_7_3(linear);
    const bool strict=mode==SolverMode::StrictV1;
    V1::Levenberg* audited=strict ? new V1::Levenberg(block):nullptr;
    g2o::OptimizationAlgorithmLevenberg* lm=audited ? audited:new g2o::OptimizationAlgorithmLevenberg(block);
    // Pixel and relative Sim3 edges have different physical units. Use g2o's
    // Hessian-scaled initial damping for the mixed system.
    lm->setUserLambdaInit(problem.survey.empty() ? 1e-16 : 0.0);
    optimizer.setAlgorithm(lm);
    optimizer.setVerbose(false);
    if(stop) optimizer.setForceStopFlag(stop);
    std::map<unsigned long, g2o::VertexSim3Expmap*> vertices;
    Eigen::Vector3d right_board_center = Eigen::Vector3d::Zero();
    if(fixed_exit_pitch_up) {
        const auto view=std::find_if(problem.survey.begin(),problem.survey.end(),
            [](const SurveyView& v){return !v.left;});
        if(view==problem.survey.end()) {
            Solution out;
            out.audit.reason=StopReason::StructureFailure;
            return out;
        }
        for(const auto& corner:view->world) right_board_center+=0.25*corner;
    }
    int id = 0;
    for(const auto& n : problem.nodes) {
        const bool held = fixed_exit_pitch_up && n.id == problem.span.right_end;
        g2o::VertexSim3Expmap* v = held ? static_cast<g2o::VertexSim3Expmap*>(new FixedExitPitchVertex(*fixed_exit_pitch_up)) :
            strict ? static_cast<g2o::VertexSim3Expmap*>(new V1::Vertex):new g2o::VertexSim3Expmap;
        v->setId(id++);
        const bool boundary=!problem.survey.empty() &&
            (n.id<=problem.span.left_end || n.id>=problem.span.right_begin);
        const auto& seed = n.fixed ? n.target : ((geometric_seed || boundary) ? n.geometric : n.before);
        v->setEstimate(held ? SetElevation(seed, OpticalElevation(n.before, *fixed_exit_pitch_up), *fixed_exit_pitch_up, right_board_center) : seed);
        v->setFixed(n.fixed);
        v->_fix_scale = n.fixed_scale;
        optimizer.addVertex(v); vertices[n.id] = v;
    }
    TaggedEdges tagged;
    for(const auto& n : problem.nodes) {
        auto* v = vertices.at(n.id);
        if(n.position_prior && !n.fixed) {
            CenterEdge* e=strict ? static_cast<CenterEdge*>(new V1::Unary<CenterEdge>):new CenterEdge;
            e->setVertex(0,v); e->setMeasurement(Center(n.target));
            e->setInformation(Eigen::Matrix3d::Identity()*problem.position_information);
            optimizer.addEdge(e); tagged.emplace_back("position",e);
        }
        if(n.height_prior && !n.fixed) {
            HeightEdge* e=strict ? static_cast<HeightEdge*>(new V1::Unary<HeightEdge>):new HeightEdge;
            e->setVertex(0,v); e->setMeasurement(n.height); e->axis = n.height_axis;
            e->setInformation(Eigen::Matrix<double,1,1>::Identity()/std::pow(problem.height_sigma,2));
            auto* kernel = new g2o::RobustKernelHuber;
            kernel->setDelta(3); e->setRobustKernel(kernel);
            optimizer.addEdge(e); tagged.emplace_back("height",e);
        }
    }
    for(const auto& view:problem.survey) {
        auto* vertex=vertices.at(view.id);
        if(vertex->fixed()) continue;
        for(size_t j=0;j<4;++j) {
            SurveyPixelEdge* edge = fixed_exit_pitch_up && view.id == problem.span.right_end ?
                static_cast<SurveyPixelEdge*>(new V1::Unary<SurveyPixelEdge>) : new SurveyPixelEdge;
            edge->setVertex(0,vertex);
            edge->setMeasurement(view.image[j]);
            edge->world=view.world[j]; edge->intrinsic=view.intrinsic;
            edge->setInformation(Eigen::Matrix2d::Identity());
            auto* robust=new g2o::RobustKernelHuber;
            robust->setDelta(std::sqrt(5.991)); edge->setRobustKernel(robust);
            optimizer.addEdge(edge); tagged.emplace_back("survey_pixel",edge);
        }
    }
    if(problem.twist_gauge) {
        TwistGauge* e=strict ? static_cast<TwistGauge*>(new V1::Unary<TwistGauge>):new TwistGauge;
        e->setVertex(0, vertices.at(problem.gauge_id)); e->setMeasurement(0);
        e->axis = problem.gauge_axis; e->reference = problem.gauge_rotation;
        e->setInformation(Eigen::Matrix<double,1,1>::Identity()*1e6);
        optimizer.addEdge(e); tagged.emplace_back("gauge", e);
    }
    for(const auto& link : problem.links) {
        g2o::EdgeSim3* e=nullptr;
        if(link.attached) {
            auto* attachment=new AttachedMotionEdge;
            attachment->offsets=*link.attached;
            e=attachment;
        } else {
            e=strict ? static_cast<g2o::EdgeSim3*>(new V1::RelativeEdge):new g2o::EdgeSim3;
        }
        // EdgeSim3 computes Z_ij * S_j * inverse(S_i), not inverse(Z_ij)*S_i*inverse(S_j).
        e->setVertex(0,vertices.at(link.j)); e->setVertex(1,vertices.at(link.i));
        e->setMeasurement(link.measurement);
        e->setInformation(Eigen::Matrix<double,7,7>::Identity());
        optimizer.addEdge(e); tagged.emplace_back(link.kind,e);
    }
    Solution out;
    optimizer.initializeOptimization();
    out.initial_cost = Costs(tagged,out.initial_costs);
    if(!std::isfinite(out.initial_cost) || out.initial_cost <= 1e-12)
        throw std::runtime_error("Sim3 initial objective is zero/nonfinite; refusing to continue");
    const int iteration_limit=problem.survey.empty() ? 20 : 80;
    out.iterations = optimizer.optimize(iteration_limit);
    if(audited) { audited->finish(iteration_limit); out.audit=audited->audit(); }
    out.final_cost = Costs(tagged,out.final_costs);
    out.finite = std::isfinite(out.final_cost) && out.iterations >= 0;
    for(const auto& n : problem.nodes) {
        const auto& p = vertices.at(n.id)->estimate();
        out.finite = out.finite && std::isfinite(p.scale()) && p.scale()>1e-9 &&
                     p.translation().allFinite() && p.rotation().coeffs().allFinite();
        out.poses.emplace(n.id,p);
    }
    std::vector<Eigen::Vector3d,Eigen::aligned_allocator<Eigen::Vector3d> > before, after;
    for(const auto& n : problem.nodes) if(n.middle) {
        before.push_back(Center(n.before)); after.push_back(Center(out.poses.at(n.id)));
    }
    if(before.size() >= 3) {
        Eigen::Matrix<double,3,Eigen::Dynamic> a(3,before.size()), b(3,before.size());
        for(size_t k=0;k<before.size();++k) { a.col(k)=before[k]; b.col(k)=after[k]; }
        Eigen::Matrix4d fit = Eigen::umeyama(a,b,true);
        for(size_t k=0;k<before.size();++k) {
            const double d=(fit.block<3,3>(0,0)*before[k]+fit.block<3,1>(0,3)-after[k]).norm();
            out.similarity_mean_m+=d; out.similarity_max_m=std::max(out.similarity_max_m,d);
        }
        out.similarity_mean_m/=before.size();
    }
    out.elapsed_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
void AppendSolverAudit(const std::string& directory,unsigned long long plan,int pass,int seed,const Solution& solution) {
    const auto& a=solution.audit;
    std::ofstream stops(directory+"/solver_stops.csv",std::ios::app);
    std::ofstream trials(directory+"/lm_trials.csv",std::ios::app);
    std::ofstream iterations(directory+"/lm_iterations.csv",std::ios::app);
    std::ofstream increments(directory+"/lm_increments.csv",std::ios::app);
    if(!stops || !trials || !iterations || !increments) throw std::runtime_error("Cannot open typed solver audit");
    if(stops.tellp()==0) stops<<"plan_id,pass,seed,reason,converged,finite_poses,gradient_valid,finite_trials,linear_failures,iterations,accepted,rejected,active_cost,b_inf,scaled_b_inf,normalized_gradient\n";
    if(trials.tellp()==0) trials<<"plan_id,pass,seed,iteration,attempt,lambda,linear_ok,current_cost,candidate_cost,predicted_decrease,rho,accepted,step_norm,linear_s\n";
    if(iterations.tellp()==0) iterations<<"plan_id,pass,seed,iteration,trials,native_result,actual_result,native_reason,decision,before_cost,after_cost,gradient\n";
    if(increments.tellp()==0) increments<<"plan_id,pass,seed,index,wx,wy,wz,vx,vy,vz,sigma\n";
    stops<<std::setprecision(17)<<plan<<','<<pass<<','<<seed<<','<<StopReasonName(a.reason)<<','<<a.converged()<<','<<solution.finite<<','
        <<a.gradient_valid<<','<<a.finite_trials<<','<<a.linear_failures<<','<<solution.iterations<<','<<a.accepted_updates<<','
        <<a.rejected_trials<<','<<a.active_cost<<','<<a.b_inf<<','<<a.scaled_b_inf<<','<<a.normalized_gradient<<'\n';
    for(const auto& t:a.trials)
        trials<<std::setprecision(17)<<plan<<','<<pass<<','<<seed<<','<<t.iteration<<','<<t.attempt<<','<<t.lambda<<','<<t.linear_ok<<','
            <<t.current_cost<<','<<t.candidate_cost<<','<<t.predicted_decrease<<','<<t.rho<<','<<t.accepted<<','<<t.step_norm<<','<<t.linear_s<<'\n';
    for(const auto& i:a.iterations)
        iterations<<std::setprecision(17)<<plan<<','<<pass<<','<<seed<<','<<i.iteration<<','<<i.trials<<','<<i.native_result<<','<<i.actual_result<<','
            <<i.native_reason<<','<<i.decision<<','<<i.before_cost<<','<<i.after_cost<<','<<i.gradient<<'\n';
    for(size_t index=0;index<a.increments.size();++index) {
        increments<<std::setprecision(17)<<plan<<','<<pass<<','<<seed<<','<<index;
        for(int d=0;d<7;++d) increments<<','<<a.increments[index][d];
        increments<<'\n';
    }
}
void Dump(const Problem& p, const std::string& path) {
    std::ofstream f(path); f << std::setprecision(17);
    if(!f) throw std::runtime_error("Cannot write frozen Sim3 problem");
    f << p.nodes.size() << ' ' << p.links.size() << ' ' << p.position_information << ' '
      << p.height_sigma << ' ' << p.twist_gauge << ' ' << p.gauge_id << '\n';
    f << p.gauge_axis.transpose() << '\n' << p.gauge_rotation << '\n';
    for(const auto& n:p.nodes) {
        f << n.id << ' ' << n.timestamp << ' ' << n.fixed << ' ' << n.fixed_scale << ' '
          << n.position_prior << ' ' << n.height_prior << ' ' << n.middle << ' ' << n.right
          << ' ' << n.height << ' ' << n.height_axis.transpose();
        WritePose(f,n.before); WritePose(f,n.geometric); WritePose(f,n.target); f << '\n';
    }
    for(const auto& e:p.links) { f << e.i << ' ' << e.j << ' ' << e.kind; WritePose(f,e.measurement); f << '\n'; }
    if(!p.survey.empty()) {
        f << "JOINT_CORNERS_1 " << p.survey.size() << ' ' << p.span.left_begin << ' ' << p.span.left_end
          << ' ' << p.span.right_begin << ' ' << p.span.right_end << ' ' << p.span.first << '\n';
        for(const auto& v:p.survey) {
            f << v.id << ' ' << v.tag << ' ' << v.left << ' ' << v.intrinsic.transpose();
            for(size_t k=0;k<4;++k) f << ' ' << v.world[k].transpose() << ' ' << v.image[k].transpose();
            f << '\n';
        }
        size_t attached=0;
        for(const auto& link:p.links) if(link.attached) ++attached;
        if(attached) {
            f<<"ATTACHED_LINKS "<<attached<<'\n';
            for(size_t i=0;i<p.links.size();++i) if(p.links[i].attached) {
                f<<i;
                WritePose(f,p.links[i].attached->at_i);
                WritePose(f,p.links[i].attached->at_j);
                f<<'\n';
            }
        }
    }
}
bool Load(const std::string& path, Problem& p) {
    std::ifstream f(path); size_t nodes,edges;
    if(!(f >> nodes >> edges >> p.position_information >> p.height_sigma >> p.twist_gauge >> p.gauge_id)) return false;
    for(int k=0;k<3;++k) f >> p.gauge_axis[k];
    for(int r=0;r<3;++r) for(int c=0;c<3;++c) f >> p.gauge_rotation(r,c);
    for(size_t k=0;k<nodes;++k) {
        Node n; f >> n.id >> n.timestamp >> n.fixed >> n.fixed_scale >> n.position_prior
          >> n.height_prior >> n.middle >> n.right >> n.height;
        for(int i=0;i<3;++i) f >> n.height_axis[i];
        n.before=ReadPose(f); n.geometric=ReadPose(f); n.target=ReadPose(f); p.nodes.push_back(n);
    }
    for(size_t k=0;k<edges;++k) { Link e; f >> e.i >> e.j >> e.kind; e.measurement=ReadPose(f); p.links.push_back(e); }
    if(!f) return false;
    std::string format;
    if(!(f >> format)) return f.eof();
    size_t count=0;
    if(format!="JOINT_CORNERS_1" || !(f >> count >> p.span.left_begin >> p.span.left_end
        >> p.span.right_begin >> p.span.right_end >> p.span.first)) return false;
    for(size_t i=0;i<count;++i) {
        SurveyView v;
        f >> v.id >> v.tag >> v.left;
        for(int k=0;k<4;++k) f >> v.intrinsic[k];
        for(int j=0;j<4;++j) {
            for(int k=0;k<3;++k) f >> v.world[j][k];
            for(int k=0;k<2;++k) f >> v.image[j][k];
        }
        p.survey.push_back(v);
    }
    if(!f) return false;
    if(!(f>>format)) return f.eof();
    if(format!="ATTACHED_LINKS" || !(f>>count)) return false;
    for(size_t i=0;i<count;++i) {
        size_t k;
        if(!(f>>k) || k>=p.links.size()) return false;
        auto a=std::make_shared<EndpointOffsets>();
        a->at_i=ReadPose(f); a->at_j=ReadPose(f); p.links[k].attached=a;
    }
    return !f.fail();
}
} }
