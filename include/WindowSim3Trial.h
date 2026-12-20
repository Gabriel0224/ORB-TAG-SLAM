#ifndef ORB_WINDOW_SIM3_TRIAL_H
#define ORB_WINDOW_SIM3_TRIAL_H

#include "Thirdparty/g2o/g2o/types/types_seven_dof_expmap.h"
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ORB_SLAM3 {
namespace WindowSim3Trial {

enum class SolverMode { Unchanged, StrictV1 };
enum class StopReason {
    NotRun, GradientConverged, IterationLimit, StalledNonconverged,
    StructureFailure, LinearFailure, Nonfinite, ExternalStop
};
const char* StopReasonName(StopReason reason);
struct TrialAudit {
    int iteration=0, attempt=0;
    double lambda=0, current_cost=0, candidate_cost=0, predicted_decrease=0;
    double rho=0, step_norm=0, linear_s=0;
    bool linear_ok=false, accepted=false;
};
struct IterationAudit {
    int iteration=0, trials=0, native_result=0, actual_result=0;
    double before_cost=0, after_cost=0, gradient=0;
    std::string native_reason, decision;
};
struct SolverAudit {
    StopReason reason=StopReason::NotRun;
    bool gradient_valid=false, finite_trials=true;
    double active_cost=0, b_inf=0, scaled_b_inf=0, normalized_gradient=0;
    int accepted_updates=0, rejected_trials=0, linear_failures=0;
    std::vector<TrialAudit> trials;
    std::vector<IterationAudit> iterations;
    std::vector<g2o::Vector7d, Eigen::aligned_allocator<g2o::Vector7d> > increments;
    bool converged() const {
        return reason==StopReason::GradientConverged && gradient_valid &&
               finite_trials && linear_failures==0 && normalized_gradient>=0 && normalized_gradient<=1e-6;
    }
};

struct Node {
    unsigned long id = 0;
    double timestamp = 0;
    g2o::Sim3 before, geometric, target;
    bool fixed = false;
    bool fixed_scale = false;
    bool position_prior = false;
    bool height_prior = false;
    bool middle = false;
    bool right = false;
    double height = 0;
    Eigen::Vector3d height_axis = Eigen::Vector3d::UnitZ();
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
struct EndpointOffsets {
    g2o::Sim3 at_i, at_j;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
struct Link {
    unsigned long i = 0, j = 0;
    std::string kind;
    g2o::Sim3 measurement;
    std::shared_ptr<const EndpointOffsets> attached;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
struct SurveyView {
    unsigned long id = 0;
    int tag = -1;
    bool left = false;
    Eigen::Vector4d intrinsic;
    std::array<Eigen::Vector3d,4> world;
    std::array<Eigen::Vector2d,4> image;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
struct JointSpan {
    unsigned long left_begin=0, left_end=0, right_begin=0, right_end=0;
    bool first=false;
};
struct Problem {
    std::vector<SurveyView, Eigen::aligned_allocator<SurveyView>> survey;
    JointSpan span;
    std::vector<Node, Eigen::aligned_allocator<Node> > nodes;
    std::vector<Link, Eigen::aligned_allocator<Link> > links;
    double position_information = 1e6;
    double height_sigma = 0.25;
    // Only the unobservable twist about a collinear position-prior baseline.
    bool twist_gauge = false;
    unsigned long gauge_id = 0;
    Eigen::Vector3d gauge_axis = Eigen::Vector3d::UnitX();
    Eigen::Matrix3d gauge_rotation = Eigen::Matrix3d::Identity();
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};
struct Solution {
    std::map<unsigned long, g2o::Sim3> poses;
    std::map<std::string, double> initial_costs, final_costs;
    double initial_cost = 0, final_cost = 0;
    int iterations = 0;
    double elapsed_s = 0;
    double similarity_mean_m = 0, similarity_max_m = 0;
    bool finite = false;
    SolverAudit audit;
};
double OpticalElevation(const g2o::Sim3& pose, const Eigen::Vector3d& unit_up);
Solution Solve(const Problem& problem, bool geometric_seed, bool* stop, SolverMode mode,
               const Eigen::Vector3d* fixed_exit_pitch_up = nullptr);
inline bool CanApplyV1(const Solution& solution) {
    return solution.finite && !solution.poses.empty() && solution.audit.converged();
}
void AppendSolverAudit(const std::string& directory, unsigned long long plan,
                       int pass, int seed, const Solution& solution);
Eigen::Vector3d Center(const g2o::Sim3& pose);
g2o::Sim3 Pose(const g2o::SE3Quat& pose, double scale = 1);
g2o::SE3Quat Rigid(const g2o::Sim3& pose);
void Dump(const Problem& problem, const std::string& path);
bool Load(const std::string& path, Problem& problem);
}
}
#endif
