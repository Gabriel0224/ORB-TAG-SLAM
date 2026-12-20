#ifndef ORB_TAG_MAP_PREPARATION_H
#define ORB_TAG_MAP_PREPARATION_H

#include "TagMapValues.h"
#include <array>
#include <cstdint>
#include "sophus/se3.hpp"
#include "sophus/sim3.hpp"
#include "Thirdparty/g2o/g2o/types/types_seven_dof_expmap.h"
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ORB_SLAM3 {
class Map;
class KeyFrame;
class MapPoint;
struct TagSegmentTransactionPlan;

// Only IDs and observation revisions cross the thread boundary.
struct TagMapPreparation {
    using Id = unsigned long;
    using Counts = std::map<Id, int>;
    static constexpr Id empty = std::numeric_limits<Id>::max();
    struct Point {
        uint64_t revision = 0;
        Id reference = empty;
        Eigen::Vector3f position;
        Eigen::Vector3f expected;
        size_t column = std::numeric_limits<size_t>::max();
        std::vector<Id> observers, observing_rows;
    };
    struct Row {
        std::vector<Id> slots;
        Counts counts;
        uint64_t revision = 0;
        size_t occupied = 0;
        Sophus::SE3f before, fusion_pose;
        std::array<int, 4> bounds;
        std::array<float, 4> pinhole;
        bool has_pinhole = false;
        std::vector<float> ranges;
        bool has_transfer = false;
        g2o::Sim3 transfer_before, transfer_after;
    };
    std::unordered_map<Id, Point> points;
    std::unordered_map<Id, Row> rows;
    void Capture(Map* map, const TagSegmentTransactionPlan& plan);
    void Compute(const TagSegmentTransactionPlan& plan);
    bool SameTransfer(Id owner, const g2o::Sim3& before, const g2o::Sim3& after) const;
    bool PreparedPosition(Id id, Id owner, const Eigen::Vector3f& initial, Eigen::Vector3f& result) const;
};

// The native matcher first excludes points outside the view and distance range.
// Both fusion passes supply their own current range bounds and preserve candidate order.
class TagFusionInputs {
public:
    TagFusionInputs(const TagMapPreparation& work, const std::vector<MapPoint*>& points, const TagMapValues& access = {});
    void Select(KeyFrame* frame, const Sophus::Sim3f& pose, const std::vector<MapPoint*>& points,
                std::vector<MapPoint*>& selected) const;
private:
    struct Candidate { size_t column; float minimum, maximum; };
    const TagMapPreparation& work_;
    std::vector<Candidate> candidates_;
};

// A pass has exclusive graph-writer ownership. Its row counts read feature slots
// and point observations only. Publish before any graph consumer or fusion pass.
class TagConnectionBatch {
public:
    explicit TagConnectionBatch(TagMapValues access = {}) : access_(access) {}
    void Record(KeyFrame* frame, std::map<KeyFrame*, int> weights);
    size_t Publish();
private:
    TagMapValues access_;
    using Edges = std::vector<std::pair<int, KeyFrame*>>;
    struct Row {
        std::map<KeyFrame*, int> weights;
        Edges selected, incoming;
        KeyFrame* first_parent = nullptr;
    };
    bool PublishRow(KeyFrame* frame, Row& row);
    std::unordered_map<KeyFrame*, Row> writes_;
    std::vector<KeyFrame*> own_order_;
};

// Valid only during a single native map-write transaction. A changed observation
// contributes exactly its live incidence minus its frozen incidence, once per slot.
class TagConnectionUpdate {
public:
    TagConnectionUpdate(const TagMapPreparation& prepared, Map* map, const TagMapValues& access = {});
    void BeginPass();
    void Update(KeyFrame* frame, TagConnectionBatch* batch = nullptr);
    size_t rows = 0, unchanged = 0, changed = 0;
    struct PassTiming {
        double delta_ms = 0, resolve_ms = 0, connections_ms = 0;
        size_t missing_ids = 0, resolver_slots = 0;
    } timing;
private:
    TagMapValues access_;
    const TagMapPreparation& prepared_;
    Map* map_;
    struct Watch { MapPoint* live; const TagMapPreparation::Point* source; };
    std::vector<Watch> watches_;
    std::unordered_set<unsigned long> changed_rows_;
    std::unordered_map<unsigned long, KeyFrame*> frames_;
};
}
#endif
