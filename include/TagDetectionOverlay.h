#ifndef TAG_DETECTION_OVERLAY_H
#define TAG_DETECTION_OVERLAY_H

#include <array>

#include <opencv2/core/core.hpp>

namespace ORB_SLAM3
{

struct TagDetectionOverlay
{
    int tag_id = -1;
    std::array<cv::Point2f, 4> corners{};
    bool has_predicted = false;
    std::array<cv::Point2f, 4> predicted_corners{};
};

struct TagMapOverlayPolygon
{
    int tag_id = -1;
    std::array<cv::Point3f, 4> corners{};
};

} // namespace ORB_SLAM3

#endif // TAG_DETECTION_OVERLAY_H
