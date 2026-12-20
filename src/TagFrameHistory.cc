#include "TagFrameHistory.h"
#include "Frame.h"
#include "KeyFrame.h"
#include <cmath>

namespace ORB_SLAM3 {
TagHistoryUpdate RefreshReturnedTagFrames(const Frame* latest, const Frame* previous,
    std::list<Sophus::SE3f>& relative, std::list<KeyFrame*>& references,
    const std::list<double>& times, const std::list<bool>& lost,
    const Sophus::SE3f* latest_reference_pose,
    const Sophus::SE3f* previous_reference_pose)
{
    TagHistoryUpdate result;
    if (relative.size() != references.size() || relative.size() != times.size() ||
        relative.size() != lost.size()) return result;
    auto pose = relative.rbegin();
    auto ref = references.rbegin();
    auto time = times.rbegin();
    auto invalid = lost.rbegin();
    for (const Frame* frame : {latest, previous}) {
        if (time == times.rend()) break;
        if (frame && frame->isSet() && !*invalid && frame->mpReferenceKF &&
            !frame->mpReferenceKF->isBad() && std::abs(*time - frame->mTimeStamp) < 1.e-9) {
            KeyFrame* const live = frame->mpReferenceKF;
            const auto* boundary=frame==latest?latest_reference_pose:previous_reference_pose;
            const auto reference_pose=boundary?*boundary:live->GetPose();
            const auto reference_inverse=boundary?boundary->inverse():live->GetPoseInverse();
            const auto center = frame->GetPose().inverse().translation();
            if (frame == latest) {
                result.stored_reference = *ref ? (*ref)->mnId : 0;
                result.live_reference = live->mnId;
                result.seed_difference_before_m = ((*pose * reference_pose).inverse().translation() - center).norm();
            }
            *pose = frame->GetPose() * reference_inverse;
            *ref = live;
            if (frame == latest) {
                result.latest = true;
                result.seed_difference_after_m = ((*pose * reference_pose).inverse().translation() - center).norm();
            } else result.previous = true;
        }
        ++pose; ++ref; ++time; ++invalid;
    }
    return result;
}
}
