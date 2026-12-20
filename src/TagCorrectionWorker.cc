#include "TagCorrectionWorker.h"
#include <chrono>
#include <iostream>
#include <sstream>

namespace ORB_SLAM3 {
namespace {
void LogJob(const char* stage, const JointCornerJob& job) {
    std::ostringstream out;
    out << "[TagWorker] stage=" << stage << " plan=" << job.plan.plan_id
        << " first_tag=" << job.plan.first_tag << " current_tag=" << job.plan.current_tag
        << " thread=" << std::this_thread::get_id() << " monotonic_ns="
        << std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count() << '\n';
    std::cout << out.str() << std::flush;
}
}

TagCorrectionWorker::TagCorrectionWorker() : thread_(&TagCorrectionWorker::Run, this) {}
TagCorrectionWorker::~TagCorrectionWorker() { Stop(); }

std::shared_ptr<TagMapPreparation> TagCorrectionWorker::NewMapPreparation()
{
    std::weak_ptr<Mailbox> owner = mailbox_;
    return std::shared_ptr<TagMapPreparation>(new TagMapPreparation, [owner](TagMapPreparation* finished) {
        std::unique_ptr<TagMapPreparation> storage(finished);
        if (auto box = owner.lock()) {
            std::lock_guard<std::mutex> lock(box->mutex);
            if (box->accepting_retired) {
                box->retired.push_back(std::move(storage));
                box->wake.notify_one();
            }
        }
    });
}

bool TagCorrectionWorker::Busy() {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    return running_ || preparation_ || pending_ || result_ || stopping_ || resetting_ || bool(bundle_failure_);
}

void TagCorrectionWorker::WaitForComputation() {
    std::unique_lock<std::mutex> lock(mailbox_->mutex);
    mailbox_->wake.wait(lock,[this] { return !running_ && !pending_ && !preparation_ && !bundle_running_; });
    if(bundle_failure_) {auto error=bundle_failure_;bundle_failure_=nullptr;std::rethrow_exception(error);}
}

uint64_t TagCorrectionWorker::Generation() {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    return generation_;
}

bool TagCorrectionWorker::Submit(std::unique_ptr<JointCornerJob> job) {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    if(stopping_ || resetting_ || running_ || preparation_ || pending_ || result_ || job->generation != generation_) return false;
    LogJob("submit", *job);
    pending_ = std::move(job);
    mailbox_->wake.notify_one();
    return true;
}

std::unique_ptr<JointCornerJob> TagCorrectionWorker::Take() {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    if(bundle_failure_) {auto error=bundle_failure_;bundle_failure_=nullptr;std::rethrow_exception(error);}
    return std::move(result_);
}

bool TagCorrectionWorker::SubmitPreparation(std::function<void()> work) {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    if (stopping_ || resetting_ || running_ || preparation_ || pending_ || result_) return false;
    preparation_ = std::move(work);
    mailbox_->wake.notify_one();
    return true;
}

void TagCorrectionWorker::Retire(std::shared_ptr<void> value) {
    if (!value) return;
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    if (!stopping_) retired_states_.push_back(std::move(value));
    mailbox_->wake.notify_one();
}

void TagCorrectionWorker::Reset() {
    std::unique_ptr<JointCornerJob> pending, result;
    {
        std::unique_lock<std::mutex> lock(mailbox_->mutex);
        resetting_ = true;
        if(bundle_live_)bundle_live_->store(false,std::memory_order_release);
        ++generation_;
        if (active_live_) active_live_->store(false, std::memory_order_release);
        preparation_ = {};
        pending = std::move(pending_);
        result = std::move(result_);
        // A publication continuation can still own native objects. Reset must
        // cancel it and wait before the caller destroys or switches the map.
        mailbox_->wake.wait(lock,[this]{ return !running_ && !bundle_running_; });
    }
    std::lock_guard<std::mutex> lifecycle(bundle_lifecycle_mutex_);
    if(bundle_thread_.joinable())bundle_thread_.join();
}

void TagCorrectionWorker::ResumeAfterReset() {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    // Called by the frontend only after the map reset/switch has completed.
    resetting_ = false;
}

void TagCorrectionWorker::Stop() {
    std::unique_ptr<JointCornerJob> pending, result;
    {
        std::lock_guard<std::mutex> lock(mailbox_->mutex);
        stopping_ = true;
        if(bundle_live_)bundle_live_->store(false,std::memory_order_release);
        if (active_live_) active_live_->store(false, std::memory_order_release);
        mailbox_->accepting_retired = false;
        ++generation_;
        pending = std::move(pending_);
        result = std::move(result_);
    }
    mailbox_->wake.notify_one();
    if(thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> lifecycle(bundle_lifecycle_mutex_);
    if(bundle_thread_.joinable())bundle_thread_.join();
}


void TagCorrectionWorker::CancelBundleAdjustment() {
    std::lock_guard<std::mutex> lifecycle(bundle_lifecycle_mutex_);
    std::exception_ptr failure;
    {
        std::unique_lock<std::mutex> lock(mailbox_->mutex);
        if(bundle_live_)bundle_live_->store(false,std::memory_order_release);
        mailbox_->wake.wait(lock,[this]{return !bundle_running_;});
        failure=bundle_failure_;bundle_failure_=nullptr;
    }
    if(bundle_thread_.joinable())bundle_thread_.join();
    if(failure)std::rethrow_exception(failure);
}

bool TagCorrectionWorker::StartBundleAdjustment(
    std::function<void(const std::shared_ptr<std::atomic<bool>>&)> work) {
    std::lock_guard<std::mutex> lifecycle(bundle_lifecycle_mutex_);
    {
        std::lock_guard<std::mutex> lock(mailbox_->mutex);
        if(stopping_ || resetting_ || bundle_running_)return false;
    }
    if(bundle_thread_.joinable())bundle_thread_.join();
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    if(stopping_ || resetting_)return false;
    bundle_live_=std::make_shared<std::atomic<bool>>(true);
    bundle_running_=true;
    const auto live=bundle_live_;
    try {
        bundle_thread_=std::thread([this,live,work=std::move(work)]() mutable {
            std::exception_ptr failure;
            try {work(live);}catch(...) {failure=std::current_exception();}
            work={};
            std::lock_guard<std::mutex> done(mailbox_->mutex);
            if(failure) {
                std::cout<<"[TagBAFailure] cancelled="<<!live->load(std::memory_order_acquire)<<std::endl;
                bundle_failure_=failure;
            }
            bundle_running_=false;
            live->store(false,std::memory_order_release);
            mailbox_->wake.notify_all();
        });
    } catch(...) {
        bundle_running_=false;bundle_live_->store(false,std::memory_order_release);
        throw;
    }
    return true;
}

void TagCorrectionWorker::Run() {
    std::unique_lock<std::mutex> lock(mailbox_->mutex);
    for(;;) {
        mailbox_->wake.wait(lock, [this] { return stopping_ || pending_ || preparation_ || !retired_states_.empty() || !mailbox_->retired.empty(); });
        if (!retired_states_.empty()) {
            std::vector<std::shared_ptr<void>> retired;
            retired.swap(retired_states_);
            lock.unlock();
            retired.clear();
            lock.lock();
            continue;
        }
        if (!mailbox_->retired.empty()) {
            std::vector<std::unique_ptr<TagMapPreparation>> retired;
            retired.swap(mailbox_->retired);
            lock.unlock();
            retired.clear();
            lock.lock();
            continue;
        }
        if(stopping_) return;
        if (preparation_) {
            auto work = std::move(preparation_);
            preparing_ = running_ = true;
            lock.unlock();
            work();
            work = {};
            lock.lock();
            preparing_ = running_ = false;
            mailbox_->wake.notify_all();
            continue;
        }
        auto job = std::move(pending_);
        active_live_ = job->live;
        running_ = true;
        lock.unlock();
        LogJob("start", *job);
        try {
            job->accepted = job->Solve();
            if (job->accepted && job->map_preparation) {
                const auto t0 = std::chrono::steady_clock::now();
                job->map_preparation->Compute(job->plan);
                job->plan.prepared_map = std::move(job->map_preparation);
                std::cout << "[TagWorkerMapPreparation] plan=" << job->plan.plan_id
                          << " keyframes=" << job->plan.prepared_map->rows.size()
                          << " points=" << job->plan.prepared_map->points.size()
                          << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()
                          << std::endl;
            }
            if (job->accepted && job->publish && job->live->load(std::memory_order_acquire))
                job->publish(*job);
            job->publish = {};
        }
        catch(...) { job->error = std::current_exception(); }
        LogJob("finish", *job);
        lock.lock();
        running_ = false;
        active_live_.reset();
        if(!stopping_ && job->generation == generation_) result_ = std::move(job);
        else {
            lock.unlock();
            job.reset();
            lock.lock();
        }
        mailbox_->wake.notify_all();
    }
}
}
