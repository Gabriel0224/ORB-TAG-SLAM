#ifndef ORB_TAG_SHARED_ROTATION_H
#define ORB_TAG_SHARED_ROTATION_H
#include "TagCornerRange.h"
#include <ostream>

namespace ORB_SLAM3::TagSharedRotation {
using Poses=std::map<unsigned long,g2o::Sim3>;
struct Rotation {
    Eigen::Matrix3d world_change=Eigen::Matrix3d::Identity();
    Eigen::Vector3d singular_values=Eigen::Vector3d::Zero();
    double before_cost=0,after_cost=0;
    size_t bearings=0;
};
Rotation Fit(const std::vector<WindowSim3Trial::SurveyView>& views,const Poses& fixed_positions);
g2o::Sim3 Apply(const g2o::Sim3& pose,const Rotation& rotation);
struct Window {
    WindowSim3Trial::Problem prepared;
    TagCornerRange::FixedWindow fitted;
};
Window SolveWindow(const WindowSim3Trial::Problem& native,bool* stop,std::ostream& audit);
struct MetricAlignment {
    Eigen::Matrix3d rotation;
    Eigen::Vector3d translation;
    double scale;
};
MetricAlignment RefineAlignment(const std::vector<WindowSim3Trial::SurveyView>& views,
    const Poses& source,std::ostream& audit);
}
#endif
