#ifndef ORB_WINDOW_SIM3_V1_SOLVER_H
#define ORB_WINDOW_SIM3_V1_SOLVER_H

#include "WindowSim3Trial.h"
#include "WindowSim3StableMath.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/solver.h"
#include "Thirdparty/g2o/g2o/core/sparse_optimizer.h"
#include <chrono>
#include <limits>

namespace ORB_SLAM3::WindowSim3Trial::V1 {
inline constexpr double DifferenceStep=1e-6;
inline constexpr double GradientTolerance=1e-6;

class Vertex:public g2o::VertexSim3Expmap {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    void oplusImpl(const double* data) override {
        g2o::Vector7d u=Eigen::Map<const g2o::Vector7d>(data);
        if(_fix_scale) u[6]=0;
        const auto increment=V1Math::Exp(u);
        auto p=g2o::Sim3(increment.q,increment.t,increment.s)*estimate();
        p.rotation().normalize(); setEstimate(p);
    }
};
class RelativeEdge:public g2o::EdgeSim3 {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    void computeError() override {
        const auto* a=static_cast<const g2o::VertexSim3Expmap*>(_vertices[0]);
        const auto* b=static_cast<const g2o::VertexSim3Expmap*>(_vertices[1]);
        _error=V1Math::Log(V1Math::Pose<double>::From(_measurement*a->estimate()*b->estimate().inverse()));
    }
    void linearizeOplus() override {
        const auto error=_error;
        for(int side=0;side<2;++side) {
            auto* vertex=static_cast<g2o::VertexSim3Expmap*>(_vertices[side]);
            if(vertex->fixed()) continue;
            for(int d=0;d<7;++d) {
                g2o::Vector7d change=g2o::Vector7d::Zero();
                change[d]=DifferenceStep; vertex->push(); vertex->oplus(change.data()); computeError(); const auto plus=_error; vertex->pop();
                change[d]=-DifferenceStep; vertex->push(); vertex->oplus(change.data()); computeError(); const auto minus=_error; vertex->pop();
                if(side==0) _jacobianOplusXi.col(d)=(plus-minus)/(2*DifferenceStep);
                else _jacobianOplusXj.col(d)=(plus-minus)/(2*DifferenceStep);
            }
        }
        _error=error;
    }
};
template<class Base> class Unary:public Base {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    void linearizeOplus() override {
        auto* vertex=static_cast<g2o::VertexSim3Expmap*>(this->vertex(0));
        if(vertex->fixed()) return;
        const auto error=this->error();
        for(int d=0;d<7;++d) {
            g2o::Vector7d change=g2o::Vector7d::Zero();
            change[d]=DifferenceStep; vertex->push(); vertex->oplus(change.data()); this->computeError(); const auto plus=this->error(); vertex->pop();
            change[d]=-DifferenceStep; vertex->push(); vertex->oplus(change.data()); this->computeError(); const auto minus=this->error(); vertex->pop();
            this->_jacobianOplusXi.col(d)=(plus-minus)/(2*DifferenceStep);
        }
        this->error()=error;
    }
};

class Levenberg:public g2o::OptimizationAlgorithmLevenberg {
    SolverAudit audit_;
    bool system_available_=false;

    class Observer:public g2o::Solver {
        g2o::Solver* inner_;
        std::vector<TrialAudit>& records_;
        std::vector<g2o::Vector7d, Eigen::aligned_allocator<g2o::Vector7d> >& increments_;
    public:
        TrialAudit trial;
        Observer(g2o::Solver* solver,std::vector<TrialAudit>& rows,
                 std::vector<g2o::Vector7d, Eigen::aligned_allocator<g2o::Vector7d> >& increments,
                 int iteration):inner_(solver),records_(rows),increments_(increments) { trial.iteration=iteration; sync(); }
        ~Observer() override { _x=nullptr; _b=nullptr; }
        void sync() { _optimizer=inner_->optimizer(); _x=inner_->x(); _b=inner_->b(); _xSize=inner_->vectorSize(); _isLevenberg=inner_->levenberg(); }
        bool init(g2o::SparseOptimizer* o,bool online) override { const bool ok=inner_->init(o,online); sync(); return ok; }
        bool buildStructure(bool zero) override { const bool ok=inner_->buildStructure(zero); sync(); return ok; }
        bool updateStructure(const std::vector<g2o::HyperGraph::Vertex*>& v,const g2o::HyperGraph::EdgeSet& e) override { const bool ok=inner_->updateStructure(v,e); sync(); return ok; }
        bool buildSystem() override { const bool ok=inner_->buildSystem(); sync(); return ok; }
        bool solve() override {
            // Rejected estimates are popped, but their error cache is not.
            if(trial.attempt==0) trial.current_cost=_optimizer->activeRobustChi2();
            const auto start=std::chrono::steady_clock::now();
            trial.linear_ok=inner_->solve(); sync();
            if(trial.linear_ok) for(size_t k=0;k+7<=vectorSize();k+=7)
                increments_.emplace_back(Eigen::Map<const g2o::Vector7d>(_x+k));
            trial.linear_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            trial.predicted_decrease=0; trial.step_norm=0;
            for(size_t k=0;k<vectorSize();++k) {
                trial.predicted_decrease+=_x[k]*(trial.lambda*_x[k]+_b[k]);
                trial.step_norm+=_x[k]*_x[k];
            }
            trial.step_norm=std::sqrt(trial.step_norm); ++trial.attempt; return trial.linear_ok;
        }
        bool computeMarginals(g2o::SparseBlockMatrix<g2o::MatrixXd>& m,const std::vector<std::pair<int,int>>& b) override { return inner_->computeMarginals(m,b); }
        bool setLambda(double value,bool backup) override { trial.lambda=value; return inner_->setLambda(value,backup); }
        void restoreDiagonal() override {
            inner_->restoreDiagonal(); _optimizer->computeActiveErrors();
            trial.candidate_cost=_optimizer->activeRobustChi2();
            const double candidate=trial.linear_ok ? trial.candidate_cost:std::numeric_limits<double>::max();
            trial.rho=(trial.current_cost-candidate)/(trial.predicted_decrease+1e-3);
            trial.accepted=trial.rho>0 && std::isfinite(candidate); records_.push_back(trial);
        }
        bool supportsSchur() override { return inner_->supportsSchur(); }
        bool schur() override { return inner_->schur(); }
        void setSchur(bool value) override { inner_->setSchur(value); }
        void setWriteDebug(bool value) override { inner_->setWriteDebug(value); }
        bool writeDebug() const override { return inner_->writeDebug(); }
        bool saveHessian(const std::string& name) const override { return inner_->saveHessian(name); }
    };
    void measure() {
        audit_.gradient_valid=false;
        if(!system_available_) return;
        _optimizer->computeActiveErrors(); audit_.active_cost=_optimizer->activeRobustChi2();
        // This vendored buildSystem fills H/b and returns 0 even on success.
        _solver->buildSystem();
        bool valid=std::isfinite(audit_.active_cost) && audit_.active_cost>=0;
        size_t offset=0; audit_.b_inf=0; audit_.scaled_b_inf=0;
        for(auto* vertex:_optimizer->indexMapping()) {
            for(int d=0;d<vertex->dimension();++d,++offset) {
                const double h=vertex->hessian(d,d),b=_solver->b()[offset];
                if(!std::isfinite(h) || !std::isfinite(b)) { valid=false; continue; }
                audit_.b_inf=std::max(audit_.b_inf,std::abs(b));
                if(h>0) audit_.scaled_b_inf=std::max(audit_.scaled_b_inf,std::abs(b)/std::sqrt(h));
                else if(h<0 || b!=0) valid=false;
            }
        }
        audit_.normalized_gradient=audit_.scaled_b_inf/std::max(1.0,std::sqrt(std::max(0.0,audit_.active_cost)));
        audit_.gradient_valid=valid && offset==_solver->vectorSize() && std::isfinite(audit_.normalized_gradient);
    }
public:
    explicit Levenberg(g2o::Solver* solver):g2o::OptimizationAlgorithmLevenberg(solver) { setMaxTrialsAfterFailure(1000); }
    const SolverAudit& audit() const { return audit_; }
    SolverResult solve(int iteration,bool online=false) override {
        if(_optimizer->terminate()) { audit_.reason=StopReason::ExternalStop; return Terminate; }
        _optimizer->computeActiveErrors(); IterationAudit row;
        row.iteration=iteration+1; row.before_cost=_optimizer->activeRobustChi2();
        auto* original=_solver; Observer observer(original,audit_.trials,audit_.increments,row.iteration); _solver=&observer;
        SolverResult native;
        try { native=g2o::OptimizationAlgorithmLevenberg::solve(iteration,online); }
        catch(...) { _solver=original; throw; }
        _solver=original; _optimizer->computeActiveErrors();
        row.after_cost=_optimizer->activeRobustChi2(); row.trials=_levenbergIterations; row.native_result=native;
        if(native==Fail) row.native_reason="structure_failure";
        else if(native==Terminate && _levenbergIterations==maxTrialsAfterFailure()) row.native_reason="trial_limit";
        else if(native==Terminate && observer.trial.rho==0) row.native_reason="zero_gain_ratio";
        else if(native==Terminate && _nBad>=3) row.native_reason="three_small_gains";
        else row.native_reason=native==Terminate ? "other_terminate":"continue";
        audit_.accepted_updates=0; audit_.rejected_trials=0; audit_.linear_failures=0; audit_.finite_trials=true;
        for(const auto& trial:audit_.trials) {
            audit_.accepted_updates+=trial.accepted; audit_.rejected_trials+=!trial.accepted;
            audit_.linear_failures+=!trial.linear_ok;
            audit_.finite_trials=audit_.finite_trials && std::isfinite(trial.lambda) && std::isfinite(trial.candidate_cost) &&
                std::isfinite(trial.rho) && std::isfinite(trial.predicted_decrease) && std::isfinite(trial.step_norm);
        }
        SolverResult actual=native;
        if(native==Fail) { audit_.reason=StopReason::StructureFailure; row.decision="structure_failure"; }
        else {
            system_available_=true;
            if(_optimizer->terminate()) { audit_.reason=StopReason::ExternalStop; row.decision="external_stop"; actual=Terminate; }
            else if(audit_.linear_failures) { audit_.reason=StopReason::LinearFailure; row.decision="linear_failure"; actual=Fail; }
            else if(!audit_.finite_trials) { audit_.reason=StopReason::Nonfinite; row.decision="nonfinite"; actual=Fail; }
            else {
                measure(); row.gradient=audit_.normalized_gradient;
                if(!audit_.gradient_valid) { audit_.reason=StopReason::Nonfinite; row.decision="invalid_gradient"; actual=Fail; }
                else if(audit_.normalized_gradient<=GradientTolerance) { audit_.reason=StopReason::GradientConverged; row.decision="gradient_converged"; actual=Terminate; }
                else if(native==Terminate && row.native_reason=="three_small_gains") { _nBad=0; row.decision="continue_after_small_gains"; actual=OK; }
                else if(native==Terminate && observer.trial.accepted) { row.decision="continue_after_accepted_update"; actual=OK; }
                else if(native==Terminate) { audit_.reason=StopReason::StalledNonconverged; row.decision="stalled_nonconverged"; }
                else row.decision="continue";
            }
        }
        row.actual_result=actual; audit_.iterations.push_back(row); return actual;
    }
    void finish(int requested) {
        if(audit_.reason==StopReason::StructureFailure) system_available_=false;
        measure();
        if(_optimizer->terminate()) audit_.reason=StopReason::ExternalStop;
        if(audit_.reason==StopReason::NotRun)
            audit_.reason=audit_.iterations.size()>=size_t(requested) ? StopReason::IterationLimit:StopReason::StalledNonconverged;
        if(audit_.reason==StopReason::GradientConverged && !audit_.converged()) audit_.reason=StopReason::StalledNonconverged;
    }
};
}
#endif
