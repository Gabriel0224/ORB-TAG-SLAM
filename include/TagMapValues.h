#ifndef ORB_TAG_MAP_VALUES_H
#define ORB_TAG_MAP_VALUES_H

#include "sophus/se3.hpp"
#include <opencv2/core.hpp>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

namespace ORB_SLAM3 {
class KeyFrame;
class MapPoint;
class Map;
class TagMapWrites;

// An explicit argument to the tag solver and the existing Sim3 matcher. Without
// pending writes the same operations use the native objects directly.
class TagMapValues {
public:
    TagMapValues() = default;
    explicit TagMapValues(TagMapWrites& pending) : pending_(&pending) {}
    TagMapWrites* Pending() const { return pending_; }
    bool HasReadInput() const;
    Sophus::SE3f SourcePose(KeyFrame* frame) const;
    Eigen::Vector3f SourcePosition(MapPoint* point) const;
    bool SourceBad(MapPoint* point) const;
    std::vector<MapPoint*> SourceSlots(KeyFrame* frame) const;
    MapPoint* SourceSlot(KeyFrame* frame,size_t index) const;
    std::set<KeyFrame*> LoopEdges(KeyFrame* frame) const;
    bool ImuInitialized(Map* map) const;
    std::vector<KeyFrame*> KeyFrames(Map* map) const;
    std::vector<MapPoint*> Points(Map* map) const;
    Map* Owner(KeyFrame* frame) const;
    Map* Owner(MapPoint* point) const;
    std::unique_lock<std::mutex> WriteLock(Map* map) const;
    Sophus::SE3f Pose(KeyFrame* frame) const;
    Sophus::SE3f InversePose(KeyFrame* frame) const;
    Sophus::SE3f PreviousPose(KeyFrame* frame) const;
    Eigen::Vector3f CameraCenter(KeyFrame* frame) const;
    Eigen::Vector3f Velocity(KeyFrame* frame) const;
    void SetPose(KeyFrame* frame, const Sophus::SE3f& pose) const;
    void SetPreviousPose(KeyFrame* frame, const Sophus::SE3f& pose) const;
    void SetVelocity(KeyFrame* frame, const Eigen::Vector3f& velocity) const;
    Eigen::Vector3f Position(MapPoint* point) const;
    Eigen::Vector3f Normal(MapPoint* point) const;
    float MinRange(MapPoint* point) const;
    float MaxRange(MapPoint* point) const;
    int PredictScale(MapPoint* point,float distance,KeyFrame* frame) const;
    void SetPosition(MapPoint* point,const Eigen::Vector3f& position) const;
    void SetOwner(MapPoint* point,unsigned long by,unsigned long reference) const;
    KeyFrame* Reference(MapPoint* point) const;
    void SetReference(MapPoint* point,KeyFrame* frame) const;
    bool Bad(MapPoint* point) const;
    bool Bad(KeyFrame* frame) const;
    cv::Mat Descriptor(MapPoint* point) const;
    using Observations = std::map<KeyFrame*,std::tuple<int,int>>;
    Observations PointObservations(MapPoint* point) const;
    std::vector<KeyFrame*> Observers(MapPoint* point,uint64_t& revision) const;
    uint64_t ObservationRevision(MapPoint* point) const;
    uint64_t SlotRevision(KeyFrame* frame) const;
    MapPoint* Slot(KeyFrame* frame,size_t index) const;
    std::vector<MapPoint*> Slots(KeyFrame* frame) const;
    std::set<MapPoint*> MapPoints(KeyFrame* frame) const;
    bool HasObservation(MapPoint* point,KeyFrame* frame) const;
    void PutSlot(KeyFrame* frame,size_t index,MapPoint* point) const;
    bool ReplaceSlot(KeyFrame* frame,int index,MapPoint* expected,MapPoint* replacement) const;
    std::vector<KeyFrame*> Neighbors(KeyFrame* frame) const;
private:
    TagMapWrites* pending_ = nullptr;
};
}
#endif
