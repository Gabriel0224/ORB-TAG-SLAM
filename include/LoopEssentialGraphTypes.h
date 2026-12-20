#ifndef LOOP_ESSENTIAL_GRAPH_TYPES_H
#define LOOP_ESSENTIAL_GRAPH_TYPES_H

#include "Thirdparty/g2o/g2o/types/types_seven_dof_expmap.h"

#include <vector>

namespace ORB_SLAM3
{

struct LoopEssentialGraphSim3Correction
{
    unsigned long kf_id = 0;
    g2o::Sim3 before;
    g2o::Sim3 after;
    // History poses use before->after. Live tracking frames may already have
    // consumed loop-local correction before EG finishes, so they need the EG
    // initial estimate as a separate pre-optimization basis.
    g2o::Sim3 live_before;
    bool has_live_before = false;
    bool use_live_before_for_tracking_sync = false;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

typedef std::vector<LoopEssentialGraphSim3Correction,
    Eigen::aligned_allocator<LoopEssentialGraphSim3Correction> >
    LoopEssentialGraphSim3CorrectionList;

}

#endif
