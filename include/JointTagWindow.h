#ifndef ORB_JOINT_TAG_WINDOW_H
#define ORB_JOINT_TAG_WINDOW_H

#include "WindowSim3Trial.h"
namespace ORB_SLAM3::WindowSim3Trial::Joint {
struct VisitFit {
    size_t views=0, inliers=0;
    double rmse=0, edge_ratio=0, min_depth=0;
};
struct SeedQuality {
    double image_rmse=0, fit_m=0, visual_to_survey_scale=1, min_ray_angle_deg=0;
};
struct Outcome {
    // Negative pixel values indicate that the corresponding candidate was not solved.
    std::string pitch_decision = "disabled";
    double held_px = -1, free_px = -1, separation_px = -1, other_solve_s = 0;
    bool accepted=false;
    std::string reason;
    Solution audit_start, selected;
    std::array<VisitFit,2> initial{}, final{};
    std::array<SeedQuality,2> triangulation{};
    double seed_difference_m=0;
};
Problem Interval(const Problem& native);
bool TriangulatedSeed(Problem& problem, std::array<SeedQuality,2>& quality, std::string& reason);
std::array<VisitFit,2> PixelFit(const Problem& problem, const std::map<unsigned long,g2o::Sim3>& poses);
Outcome Optimize(Problem problem, bool triangulate, double max_rmse, double min_inliers, bool* stop,
                 double pitch_radius_px = 0, const Eigen::Vector3d& up = Eigen::Vector3d::UnitZ());
std::map<unsigned long,g2o::Sim3> Publication(const Problem& native, const Solution& fitted);
}
#endif
