#include "TagRangeCorners.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace ORB_SLAM3
{
namespace TagRangeCorners
{
namespace
{
bool Inside(const cv::Mat& image, const cv::Point2f& p)
{
    return p.x >= 0.f && p.y >= 0.f && p.x < image.cols-1 && p.y < image.rows-1;
}

float Bilinear(const cv::Mat& gray, const cv::Point2f& p)
{
    const int x = static_cast<int>(p.x), y = static_cast<int>(p.y);
    const float fx = p.x-x, fy = p.y-y;
    const auto* top = gray.ptr<unsigned char>(y)+x;
    const auto* bottom = gray.ptr<unsigned char>(y+1)+x;
    return (1-fy)*(top[0]+fx*(top[1]-top[0])) + fy*(bottom[0]+fx*(bottom[1]-bottom[0]));
}

float Quantile(std::vector<float>& values, float fraction)
{
    std::sort(values.begin(), values.end());
    const float index = fraction*(values.size()-1);
    const auto lo = static_cast<size_t>(index);
    return values[lo] + (index-lo)*(values[std::min(lo+1,values.size()-1)]-values[lo]);
}

bool MeasureLine(const cv::Mat& gray, const cv::Point2f& a, const cv::Point2f& b,
                 const cv::Point2f& center, cv::Vec3d& line)
{
    const cv::Point2f edge = b-a;
    const double length = cv::norm(edge);
    if(length < 1.e-6 || !std::isfinite(length))
        return false;
    cv::Point2f normal(edge.y/length,-edge.x/length);
    if(normal.dot((a+b)*.5f-center)<0)
        normal *= -1.f;
    const float radius = static_cast<float>(std::clamp(length/8.,2.,4.));
    const int half_steps = static_cast<int>(std::ceil(radius*4));
    const float step = radius/half_steps;
    const int profiles = std::clamp(static_cast<int>(std::ceil(length)),17,64);
    std::vector<cv::Point2f> crossings;
    crossings.reserve(profiles);
    std::array<float,33> values{};
    std::vector<float> inside, outside;
    inside.reserve(half_steps);
    outside.reserve(half_steps);
    for(int i=0; i<profiles; ++i)
    {
        // Keep the endpoints out of the fit: at a corner both borders contribute to the intensity.
        const cv::Point2f probe = a+edge*(.15f+.70f*i/(profiles-1));
        if(!Inside(gray,probe-normal*radius) || !Inside(gray,probe+normal*radius))
            continue;
        inside.clear();
        outside.clear();
        for(int k=-half_steps; k<=half_steps; ++k)
        {
            const float offset = k*step;
            const float value = Bilinear(gray,probe+normal*offset);
            values[k+half_steps] = value;
            if(offset <= -.25f) inside.push_back(value);
            if(offset >= .25f) outside.push_back(value);
        }
        const float black = Quantile(inside,.20f);
        const float contrast = Quantile(outside,.80f)-black;
        if(contrast < 25.f)
            continue;
        const float midpoint = black+.5f*contrast;
        float closest = std::numeric_limits<float>::infinity();
        for(int k=0; k<2*half_steps; ++k)
        {
            const float rise = values[k+1]-values[k];
            if(values[k] <= midpoint && midpoint < values[k+1] && rise > .10f*contrast*step)
            {
                const float offset = (k-half_steps+(midpoint-values[k])/rise)*step;
                if(std::abs(offset) < std::abs(closest))
                    closest = offset;
            }
        }
        if(std::isfinite(closest))
            crossings.push_back(probe+normal*closest);
    }
    if(2*crossings.size() < static_cast<size_t>(profiles))
        return false;
    cv::Vec4f fit;
    cv::fitLine(crossings,fit,cv::DIST_HUBER,0,.001,.001);
    line = cv::Vec3d(fit[1],-fit[0],fit[0]*fit[3]-fit[1]*fit[2]);
    return true;
}
}

double MeanSideLength(const Quad& corners)
{
    double sum = 0.;
    for(size_t i=0; i<corners.size(); ++i)
        sum += std::hypot(double(corners[i].x)-corners[(i+1)%4].x,
                          double(corners[i].y)-corners[(i+1)%4].y);
    return sum/4.;
}

bool Measure(const cv::Mat& gray, const Quad& detected, Quad& measured)
{
    measured = detected;
    if(gray.empty() || gray.type()!=CV_8UC1)
        return false;
    cv::Point2f center;
    for(const auto& p : detected)
    {
        if(!Inside(gray,p))
            return false;
        center += p*.25f;
    }
    std::array<cv::Vec3d,4> lines;
    for(size_t i=0; i<4; ++i)
        if(!MeasureLine(gray,detected[i],detected[(i+1)%4],center,lines[i]))
            return false;
    Quad result;
    for(size_t i=0; i<4; ++i)
    {
        const cv::Vec3d point = lines[(i+3)%4].cross(lines[i]);
        if(std::abs(point[2]) < 1.e-6)
            return false;
        result[i] = cv::Point2f(point[0]/point[2],point[1]/point[2]);
        // Reject unstable line intersections outside the support of the normal searches.
        if(!Inside(gray,result[i]) || cv::norm(result[i]-detected[i]) > 8.)
            return false;
    }
    for(size_t i=0; i<4; ++i)
    {
        const size_t j=(i+1)%4,k=(i+2)%4;
        if((result[j]-result[i]).cross(result[k]-result[j]) *
           (detected[j]-detected[i]).cross(detected[k]-detected[j]) <= 0)
            return false;
    }
    measured = result;
    return true;
}
}
}
