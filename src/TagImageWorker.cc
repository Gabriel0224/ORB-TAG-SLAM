#include "TagImageWorker.h"
#include <algorithm>
#include <stdexcept>

namespace ORB_SLAM3 {

std::vector<TagDetectionOverlay> FindImageTags(const cv::aruco::ArucoDetector& detector,
                                                const cv::Mat& gray)
{
    std::vector<std::vector<cv::Point2f>> corners, rejected;
    std::vector<int> ids;
    detector.detectMarkers(gray, corners, ids, rejected);
    std::vector<TagDetectionOverlay> found;
    found.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        if (corners[i].size() != 4) continue;
        TagDetectionOverlay overlay;
        overlay.tag_id = ids[i];
        std::copy_n(corners[i].begin(), 4, overlay.corners.begin());
        found.push_back(overlay);
    }
    return found;
}

TagImageWorker::TagImageWorker(std::shared_ptr<const cv::aruco::ArucoDetector> detector)
    : detector_(std::move(detector))
{
    if (!detector_) throw std::invalid_argument("A tag image worker requires a detector");
    thread_ = std::thread(&TagImageWorker::Run, this);
}

TagImageWorker::~TagImageWorker() { Stop(); }

TagImageRequest TagImageWorker::Detect(cv::Mat gray)
{
    std::packaged_task<TagImageResult()> task([this, gray = std::move(gray)] {
        TagImageResult result;
        result.worker = std::this_thread::get_id();
        result.started = std::chrono::steady_clock::now();
        result.overlays = FindImageTags(*detector_, gray);
        result.finished = std::chrono::steady_clock::now();
        return result;
    });
    auto future = task.get_future();
    {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return stopping_ || !pending_.valid(); });
        if (stopping_) throw std::logic_error("Tag image worker has stopped");
        pending_ = std::move(task);
    }
    changed_.notify_all();
    return TagImageRequest(std::move(future));
}

void TagImageWorker::Run()
{
    for (;;) {
        std::packaged_task<TagImageResult()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [this] { return pending_.valid() || stopping_; });
            if (!pending_.valid()) return;
            task = std::move(pending_);
        }
        changed_.notify_all();
        task();
    }
}

void TagImageWorker::Stop()
{
    std::call_once(stop_once_, [this] {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        thread_.join();
    });
}

} // namespace ORB_SLAM3
