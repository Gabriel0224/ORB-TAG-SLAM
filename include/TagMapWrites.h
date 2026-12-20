#ifndef ORB_TAG_MAP_WRITES_H
#define ORB_TAG_MAP_WRITES_H

#include "TagMapValues.h"
#include <optional>
#include <sstream>
#include <unordered_map>
#include <memory>

namespace ORB_SLAM3 {

// Values actually read by preparation. This constructs no Map, KeyFrame or
// MapPoint object and has no tracking/mapping operations. Values remain until
// prepared writes are validated and committed or cancelled. Images and immutable
// features are not copied. Native pointers identify rows; reset joins the reader.
struct TagMapReadInput {
    struct FrameRow {
        Map* map=nullptr; bool bad=false, first_connection=false;
        Sophus::SE3f pose,inverse,previous;
        Eigen::Vector3f velocity;
        uint64_t pose_revision=0, slot_revision=0;
        std::vector<MapPoint*> slots;
        std::map<KeyFrame*,int> weights;
        std::vector<KeyFrame*> neighbors;
        std::vector<int> ordered_weights;
        std::set<KeyFrame*> loop_edges;
    };
    struct PointRow {
        Map* map=nullptr; bool bad=false;
        Eigen::Vector3f position,normal;
        float minimum=0,maximum=0;
        KeyFrame* reference=nullptr;
        uint64_t position_revision=0, observation_revision=0;
        TagMapValues::Observations observations;
        int count=0;
        cv::Mat descriptor;
    };
    Map* source=nullptr;
    bool imu_initialized=false;
    unsigned long initial_kf=0;
    int epoch=0,change=0;
    uint64_t membership=0;
    std::vector<KeyFrame*> members;
    std::vector<MapPoint*> points;
    std::unordered_map<KeyFrame*,FrameRow> frame_rows;
    std::unordered_map<MapPoint*,PointRow> point_rows;
};

// Results for one publication. Uncaptured values use the protected native map
// only in the live mode. A read input makes every mutable read explicit/strict.
class TagMapWrites {
public:
    struct Depth { Eigen::Vector3f normal; float minimum,maximum; };
    struct PoseWrite {
        std::optional<Sophus::SE3f> pose,inverse,before;
        uint64_t source_pose_revision = 0;
        std::optional<Eigen::Vector3f> velocity;
    };
    struct PointWrite {
        std::optional<Eigen::Vector3f> position;
        uint64_t source_position_revision = 0;
        std::optional<Depth> depth;
        std::optional<std::pair<unsigned long,unsigned long>> owner;
        std::optional<KeyFrame*> reference;
    };
    struct ObservationWrite {
        TagMapValues::Observations after;
        uint64_t revision = 0, source_revision = 0;
        int count = 0;
        MapPoint* replaced_by = nullptr;
        std::optional<cv::Mat> descriptor;
    };
    struct SlotWrites {
        std::map<size_t,MapPoint*> after;
        uint64_t original_revision = 0, increments = 0;
    };
    struct Connections {
        std::map<KeyFrame*,int> weights;
        std::vector<KeyFrame*> order;
        std::vector<int> ordered_weights;
    };
    // Handoff membership filtering reads only the protected bad flag.
    // Native isBad() and all native writers retain their existing locks.
    static bool TrackingPointIsBad(MapPoint& point);
    // Fresh value-only input; LM may advance between reads as in native GBA.
    // Never reused as a live write certificate. Reset joins before deletion.
    static std::shared_ptr<const TagMapReadInput> CaptureOptimizationInput(Map& map);
    std::shared_ptr<const TagMapReadInput> input;
    void Begin(Map& map);
    // Constant-time source identity/generation check. Per-object checks remain
    // in Matches for callers without continuous native stopped-writer ownership.
    bool MatchesMapState(Map& map,std::string& reason) const;
    bool Matches(Map& map,std::string& reason) const;
    void Publish(Map& map);
    void RecordConnections(KeyFrame* frame, const std::map<KeyFrame*,int>& weights,
                           const std::vector<std::pair<int,KeyFrame*>>& ordered,KeyFrame* first_parent);
    std::map<KeyFrame*,int> Weights(KeyFrame* frame) const;
    ObservationWrite& EditObservations(MapPoint* point);
    struct FusionOperation {
        MapPoint* source; // non-null: native Replace; null: add an observation
        MapPoint* target;
        KeyFrame* frame;
        size_t index;
        // Native connection batches are ordered among the selected fusion
        // operations. A batch's own rows differ from reciprocal receivers.
        bool connection_pass = false;
        std::vector<KeyFrame*> connection_order;
        MapPoint* refresh_normal = nullptr;
    };
    std::vector<FusionOperation> fusion_operations;
    std::vector<std::pair<MapPoint*,MapPoint*>> replacements;
    std::unordered_map<KeyFrame*,PoseWrite> poses;
    std::unordered_map<MapPoint*,PointWrite> points;
    std::unordered_map<MapPoint*,ObservationWrite> observations;
    std::unordered_map<KeyFrame*,SlotWrites> slots;
    std::unordered_map<KeyFrame*,Connections> connections;
    std::unordered_map<KeyFrame*,KeyFrame*> new_parents;
    std::ostringstream audit;
    std::string diagnostic;
private:
    Map* source_ = nullptr;
    int epoch_ = 0, change_ = 0;
    uint64_t membership_ = 0;
};
}
#endif
