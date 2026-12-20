#ifndef ORB_TAG_CORRECTION_WORKER_H
#define ORB_TAG_CORRECTION_WORKER_H

#include "TagSegmentOptimizer.h"
#include "TagMapPreparation.h"
#include "WindowSim3Trial.h"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace ORB_SLAM3 {

// Numerical graph data belong to the job. The continuation is the existing
// worker's map-publication controller; it is never part of the numerical graph.
struct JointCornerJob {
    TagSegmentTransactionPlan plan;
    WindowSim3Trial::Problem graph;
    std::shared_ptr<TagMapPreparation> map_preparation;
    std::map<unsigned long, unsigned long> frame_ids;
    std::string seed;
    double pitch_noise_radius_px = 0;
    Eigen::Vector3d world_up = Eigen::Vector3d::UnitZ();
    double max_error_px = 0, min_inlier_ratio = 0;
    uint64_t generation = 0;
    bool accepted = false;
    bool committed = false;
    std::shared_ptr<std::atomic<bool>> live = std::make_shared<std::atomic<bool>>(true);
    std::function<void(JointCornerJob&)> publish;
    std::exception_ptr error;
    bool Solve(bool* stop = nullptr);
};

class TagCorrectionWorker {
public:
    TagCorrectionWorker();
    ~TagCorrectionWorker();
    bool Busy();
    void WaitForComputation();
    std::shared_ptr<TagMapPreparation> NewMapPreparation();
    uint64_t Generation();
    bool Submit(std::unique_ptr<JointCornerJob> job);
    std::unique_ptr<JointCornerJob> Take();
    bool SubmitPreparation(std::function<void()> work);
    void Retire(std::shared_ptr<void> value);
    bool StartBundleAdjustment(std::function<void(const std::shared_ptr<std::atomic<bool>>&)> work);
    void CancelBundleAdjustment();
    void Reset();
    void ResumeAfterReset();
    void Stop();
private:
    void Run();
    struct Mailbox {
        std::mutex mutex;
        std::condition_variable wake;
        std::vector<std::unique_ptr<TagMapPreparation>> retired;
        bool accepting_retired = true;
    };
    std::shared_ptr<Mailbox> mailbox_ = std::make_shared<Mailbox>();
    std::function<void()> preparation_;
    std::vector<std::shared_ptr<void>> retired_states_;
    bool preparing_ = false;
    bool running_ = false, stopping_ = false, resetting_ = false;
    uint64_t generation_ = 0;
    std::unique_ptr<JointCornerJob> pending_, result_;
    std::shared_ptr<std::atomic<bool>> active_live_;
    std::thread thread_;
    std::mutex bundle_lifecycle_mutex_;
    std::thread bundle_thread_;
    std::shared_ptr<std::atomic<bool>> bundle_live_;
    bool bundle_running_ = false;
    std::exception_ptr bundle_failure_;
};
}
#endif
