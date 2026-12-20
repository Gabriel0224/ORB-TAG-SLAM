#ifndef ORB_WINDOW_SIM3_MID_ONLY_H
#define ORB_WINDOW_SIM3_MID_ONLY_H

#include "WindowSim3Trial.h"
#include <cmath>
#include <stdexcept>

namespace ORB_SLAM3::WindowSim3Trial::MidOnly {
inline void Configure(Problem& problem, unsigned long left, unsigned long right,
                      double post_scene_scale) {
    if(!std::isfinite(post_scene_scale) || post_scene_scale <= 1e-9)
        throw std::runtime_error("V2 requires the unchanged geometric tail scale");
    bool has_left=false, has_right=false, has_middle=false;
    for(auto& n:problem.nodes) {
        has_left=has_left || n.id==left;
        has_right=has_right || (n.id==right && n.right);
        has_middle=has_middle || n.middle;
        if(n.middle && (n.id<=left || n.id>=right || n.right))
            throw std::runtime_error("V2 inconsistent middle-node classification");
        n.fixed=!n.middle;
        n.fixed_scale=false;
        n.position_prior=false;
        if(n.fixed) {
            // Geometry remains authoritative outside the middle, including the first window.
            const double scale=(n.right || n.id>right) ? 1/post_scene_scale:1;
            n.target=Pose(Rigid(n.geometric),scale);
            n.geometric=n.target;
        }
    }
    if(!has_left || !has_right || !has_middle)
        throw std::runtime_error("V2 missing fixed boundary or intermediate keyframes");
    problem.twist_gauge=false;
}
}
#endif
