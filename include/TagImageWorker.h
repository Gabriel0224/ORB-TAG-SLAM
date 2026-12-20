#ifndef ORB_TAG_IMAGE_WORKER_H
#define ORB_TAG_IMAGE_WORKER_H

#include "TagDetectionOverlay.h"
#include <opencv2/objdetect/aruco_detector.hpp>
#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ORB_SLAM3 {

std::vector<TagDetectionOverlay> FindImageTags(const cv::aruco::ArucoDetector& detector,
                                                const cv::Mat& gray);

struct TagImageResult {
    std::vector<TagDetectionOverlay> overlays;
    std::chrono::steady_clock::time_point started, finished;
    std::thread::id worker;
};

// A camera buffer may be externally owned. Even if building the ORB frame throws,
// finish reading its pixels before returning control to the camera.
class TagImageRequest {
public:
    explicit TagImageRequest(std::future<TagImageResult> future = {}) : future_(std::move(future)) {}
    TagImageRequest(TagImageRequest&&) = default;
    ~TagImageRequest() { if (future_.valid()) future_.wait(); }

    bool Valid() const { return future_.valid(); }
    TagImageResult Get() { return future_.get(); }

private:
    std::future<TagImageResult> future_;
};

class TagImageWorker {
public:
    explicit TagImageWorker(std::shared_ptr<const cv::aruco::ArucoDetector> detector);
    ~TagImageWorker();
    TagImageRequest Detect(cv::Mat gray);
    void Stop();

private:
    void Run();

    const std::shared_ptr<const cv::aruco::ArucoDetector> detector_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::packaged_task<TagImageResult()> pending_;
    bool stopping_ = false;
    std::once_flag stop_once_;
    std::thread thread_;
};

} // namespace ORB_SLAM3
#endif
