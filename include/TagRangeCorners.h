#ifndef ORB_SLAM3_TAG_RANGE_CORNERS_H
#define ORB_SLAM3_TAG_RANGE_CORNERS_H

#include <array>
#include <opencv2/core.hpp>

namespace ORB_SLAM3
{
namespace TagRangeCorners
{
using Quad = std::array<cv::Point2f, 4>;

double MeanSideLength(const Quad& corners);
// On failure, measured contains the original observation in its original order.
bool Measure(const cv::Mat& gray, const Quad& detected, Quad& measured);
}
}

#endif
