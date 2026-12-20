#ifndef ORB_TAG_CORNER_RANGE_H
#define ORB_TAG_CORNER_RANGE_H
#include "WindowSim3Trial.h"

namespace ORB_SLAM3::TagCornerRange {
// The camera rotation is immutable. All four surveyed corners constrain only C.
struct Result {
    g2o::Sim3 pose;
    bool converged=false;
    int iterations=0;
    double before_cost=0, after_cost=0, gradient=0, min_depth=0;
};
Result Fit(const WindowSim3Trial::SurveyView& view,const g2o::Sim3& initial);
struct FixedWindow {
    WindowSim3Trial::Solution raw, selected;
    double seed_difference_m=0;
    bool accepted=false;
};
// Existing fixed-boundary Sim3 model, executed by the existing tag worker.
FixedWindow SolveFixedWindow(const WindowSim3Trial::Problem& input,bool* stop);
}
#endif
