#ifndef ORB_TAG_VISUAL_BUNDLE_ADJUSTMENT_H
#define ORB_TAG_VISUAL_BUNDLE_ADJUSTMENT_H

#include "TagSegmentOptimizer.h"
#include <tuple>
#include <atomic>
#include <optional>
#include "CameraModels/GeometricCamera.h"

namespace ORB_SLAM3 {struct TagMapReadInput; class TagMapWrites;}

namespace ORB_SLAM3::TagVisualBundleAdjustment {
struct Camera {
    Sophus::SE3d pose;
    GeometricCamera* model = nullptr;
    bool fixed = true;
};
struct Observation {
    unsigned long point, camera;
    Eigen::Vector2d pixel;
    double information;
    int feature = -1;
};
struct Graph {
    std::map<unsigned long, Camera> cameras;
    std::map<unsigned long, Eigen::Vector3d> points;
    std::vector<Observation> observations;
    TagLocalWindowObservationVector surveyed;
};
struct Metrics { double pixel_rmse = 0, robust_cost = 0; size_t outliers = 0, behind = 0; };
struct Solution {
    std::map<unsigned long, Sophus::SE3d> cameras;
    std::map<unsigned long, Eigen::Vector3d> points;
    Metrics before, after;
    int iterations = 0;
    double solve_ms = 0;
    bool cancelled = false;
};
// Uses the existing native reprojection edge and solver; no map access or GT.
Solution Solve(const Graph& graph, const std::atomic<bool>* live = nullptr);
bool AddSurveyConstraints(const TagSegmentTransactionPlan& plan, Graph& graph);
// An immutable numerical job, not a native map or a copy of its object graph.
struct Prepared {
    Graph graph;
    Solution solution;
    std::map<unsigned long,std::pair<unsigned long,double>> camera_frames;
    std::set<unsigned long> existing_points;
    unsigned long last_keyframe = 0;
    size_t rejected_pixels = 0, replaced_slots = 0;
    double capture_ms = 0;
};
// The first correction needs the existing fixed/adjustable eligibility before
// RecordTagMapCommit runs. This contains pixel identities and fixed constraints,
// not BA point estimates or a second active map. Actual BA estimates are read
// only after that correction has been committed and native mapping released.
struct Selection {
    struct Camera {
        GeometricCamera* model = nullptr;
        bool fixed = true;
        std::optional<Sophus::SE3d> fixed_pose;
    };
    std::map<unsigned long,Camera> cameras;
    std::set<unsigned long> points;
    std::vector<Observation> observations;
    std::map<unsigned long,std::pair<unsigned long,double>> camera_frames;
    std::set<unsigned long> existing_points;
    unsigned long last_keyframe = 0;
    size_t rejected_pixels = 0, replaced_slots = 0;
};
// Value-only input for this numerical job. No Map/KeyFrame/MapPoint objects or
// runnable map are copied. Camera models outlive the worker via its existing
// reset/join lifetime contract.
struct InputCamera {
    Camera target;
    Sophus::SE3d original;
    unsigned long frame = 0;
    double time = 0;
};
struct InputPoint {
    Eigen::Vector3d original, target;
    std::vector<Observation> observations;
    size_t replaced_slots = 0;
    bool interval_candidate = false;
};
struct Input {
    uint64_t plan = 0;
    unsigned long left_begin = 0, left_end = 0, right_begin = 0, right_end = 0;
    std::map<unsigned long, InputCamera> cameras;
    std::map<unsigned long, InputPoint> points;
    std::set<unsigned long> existing_points;
    unsigned long last_keyframe = 0;
    double read_ms = 0;
};
// Only this task's numerical outputs and already selected fusion operations.
// No active native object or full observation table is copied or retained.
struct Publication {
    struct Slot { KeyFrame* frame; size_t index; MapPoint* expected; MapPoint* after; };
    TagSegmentOptimizer::Result result;
    std::map<unsigned long,std::pair<unsigned long,unsigned long>> owners;
    std::map<unsigned long,std::pair<KeyFrame*,KeyFrame*>> references;
    struct FusionOperation {
        MapPoint* source; MapPoint* target; KeyFrame* frame; size_t index;
        bool connection_pass = false;
        std::vector<KeyFrame*> connection_order;
        MapPoint* refresh_normal = nullptr;
    };
    std::vector<FusionOperation> fusion_operations;
    std::vector<Slot> slots;
};
// Retained-observation diagnostics are not inputs to either solver. As for
// InputCamera, only the immutable calibration is shared across Release().
struct ReprojectionAudit {
    struct Sample { Eigen::Vector3f world; cv::Point2f pixel; };
    struct View {
        Sophus::SE3f pose;
        GeometricCamera* model;
        std::vector<Sample> samples;
    };
    std::vector<View> views;
    double capture_s = 0;
    void Capture(Map* map, const TagSegmentOptimizer::Result& result, const TagMapValues& access);
    void Report(uint64_t plan_id, const char* phase) const;
};

struct Work {
    std::optional<ReprojectionAudit> reprojection;
    std::unique_ptr<Prepared> solved, pending;
    std::unique_ptr<Selection> selection;
    std::unique_ptr<Input> input;
    std::unique_ptr<Publication> publication;
    std::string recapture_reason;
    bool applied = false;
    bool scope_known = false;
    std::set<unsigned long> camera_scope, point_scope, original_points;
    unsigned long original_last_keyframe = 0;
};
void RememberPublication(const TagMapWrites& writes,
                         const TagSegmentOptimizer::Result& result, Work& work);
// First native correction publishes accepted tag targets and executes known
// fusion against current observations. A real conflict requests the same
// numerical preparation again, outside the native stop.
bool WriteCorrection(const TagSegmentTransactionPlan& plan, Map* map,
                     TagSegmentOptimizer::Result& result, const TagMapValues& access, Work& work);
// Second GBA publication writes solved values and propagates unsolved objects;
// it does not repeat fusion, connections or the first measured Sim3 scale.
bool WriteBack(const TagSegmentTransactionPlan& plan, Map* map,
               TagSegmentOptimizer::Result& result, const TagMapValues& access, Work& work);
// Preserve the original pre-correction pixel selector and boundary eligibility.
// Neither this function nor Select creates a BA graph or estimates a new pose.
Selection Select(const Input& input, const Work& scope);
bool PrepareCorrection(Work& work, const TagSegmentTransactionPlan* measured);
// Read the selected cameras/points from the already corrected native map while
// local mapping is allowed to run, then construct the actual numerical BA graph.
// Original geometry is retained solely for the existing pixel-eligibility test.
void ReadCommittedInput(const TagSegmentTransactionPlan& plan, Map* map, Work& work);
// Build/filter numerical values only, without map access or writer ownership.
Prepared Build(const Input& input, const Work& scope);
void Prepare(Work& work);
// Read the original correction's pixel eligibility from its value input.
void ReadCorrectionInput(const TagSegmentTransactionPlan& plan, Map* map,
            TagSegmentOptimizer::Result& result, const TagMapValues& access, Work& work);

}
#endif
