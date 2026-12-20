#ifndef ORB_TAG_FRAME_HISTORY_H
#define ORB_TAG_FRAME_HISTORY_H

#include "sophus/se3.hpp"
#include <list>

namespace ORB_SLAM3 {
class Frame;
class KeyFrame;

struct TagHistoryUpdate {
    bool latest = false, previous = false;
    unsigned long stored_reference = 0, live_reference = 0;
    float seed_difference_before_m = 0, seed_difference_after_m = 0;
};

// At an image boundary both observed frames are already in the exported history.
// UpdateLastFrame reads a relative pose from this history and the reference from the live frame.
// Ordered publications provide their exact reference endpoint when a later
// correction has already reached the active map.
TagHistoryUpdate RefreshReturnedTagFrames(const Frame* latest, const Frame* previous,
    std::list<Sophus::SE3f>& relative, std::list<KeyFrame*>& references,
    const std::list<double>& times, const std::list<bool>& lost,
    const Sophus::SE3f* latest_reference_pose = nullptr,
    const Sophus::SE3f* previous_reference_pose = nullptr);
}
#endif
