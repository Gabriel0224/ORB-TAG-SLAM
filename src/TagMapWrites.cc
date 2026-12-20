#include "TagMapWrites.h"
#include <unordered_set>
#include "Map.h"
#include "KeyFrame.h"
#include "MapPoint.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <chrono>

namespace ORB_SLAM3 {


bool TagMapWrites::TrackingPointIsBad(MapPoint& point)
{
    // Every concurrent mbBad writer holds mMutexFeatures, including
    // native culling/replacement and this module's map publication.
    // This read touches no position, replacement or ownership fields.
    std::lock_guard<std::mutex> lock(point.mMutexFeatures);
    return point.mbBad;
}

std::shared_ptr<const TagMapReadInput> TagMapWrites::CaptureOptimizationInput(Map& map)
{
    // Native-style numerical reads may observe later local-mapping rows.
    // This is a fresh, value-only input for correction preparation, never a
    // final-commit certificate. Reset joins its owner before native deletion.
    auto input=std::make_shared<TagMapReadInput>();
    input->source=&map; input->initial_kf=map.GetInitKFid();input->imu_initialized=map.isImuInitialized();
    input->epoch=map.GetLastBigChangeIdx(); input->change=map.GetMapChangeIndex();
    input->membership=map.TagMembershipRevision();
    input->members=map.GetAllKeyFrames(); input->points=map.GetAllMapPoints();
    if(input->frame_rows.empty())input->frame_rows.reserve(input->members.size());
    if(input->point_rows.empty())input->point_rows.reserve(input->points.size());
    std::vector<KeyFrame*> frames=input->members;
    std::vector<MapPoint*> points=input->points;
    std::unordered_set<KeyFrame*> queued_frames(frames.begin(),frames.end());
    std::unordered_set<MapPoint*> queued_points(points.begin(),points.end());
    auto add_frame=[&](KeyFrame* k){if(k && queued_frames.insert(k).second)frames.push_back(k);};
    auto add_point=[&](MapPoint* q){if(q && queued_points.insert(q).second)points.push_back(q);};
    size_t fi=0,pi=0;
    while (fi<frames.size() || pi<points.size()) {
        while (fi<frames.size()) {
            auto* k=frames[fi++];
            if (!k) continue;
            auto& row=input->frame_rows[k];
            row.map=k->GetMap();
            {
                std::lock_guard<std::mutex> lock(k->mMutexPose);
                row.pose=k->mTcw; row.inverse=k->mTwc; row.previous=k->mTcwBefGBA;
                row.velocity=k->mVw;row.pose_revision=k->TagPoseRevision();
            }
            {
                std::lock_guard<std::mutex> lock(k->mMutexFeatures);
                if(row.slots!=k->mvpMapPoints)row.slots=k->mvpMapPoints;
                row.slot_revision=k->TagSlotRevision();
            }
            {
                std::lock_guard<std::mutex> lock(k->mMutexConnections);
                row.bad=k->mbBad;row.first_connection=k->mbFirstConnection;
                if(row.weights!=k->mConnectedKeyFrameWeights)row.weights=k->mConnectedKeyFrameWeights;
                if(row.neighbors!=k->mvpOrderedConnectedKeyFrames)row.neighbors=k->mvpOrderedConnectedKeyFrames;
                if(row.ordered_weights!=k->mvOrderedWeights)row.ordered_weights=k->mvOrderedWeights;
                if(row.loop_edges!=k->mspLoopEdges)row.loop_edges=k->mspLoopEdges;
            }
            for(auto* q:row.slots)add_point(q);
            for(const auto& neighbor:row.weights)add_frame(neighbor.first);
            for(auto* k:row.loop_edges)add_frame(k);
        }
        while (pi<points.size()) {
            auto* point=points[pi++];
            if (!point) continue;
            auto& row=input->point_rows[point];
            row.map=point->GetMap();
            {
                std::scoped_lock lock(point->mMutexFeatures,point->mMutexPos);
                row.bad=point->mbBad;row.position=point->mWorldPos;row.normal=point->mNormalVector;
                row.minimum=point->mfMinDistance;row.maximum=point->mfMaxDistance;
                row.reference=point->mpRefKF;
                row.position_revision=point->TagPositionRevision();
                row.observation_revision=point->TagConnectionRevision();
                row.observations=point->mObservations;
                row.count=point->nObs;
                row.descriptor=point->mDescriptor.clone();
            }
            add_frame(row.reference);
            for(const auto& obs:row.observations)add_frame(obs.first);
        }
    }
    return input;
}
bool TagMapValues::HasReadInput() const { return pending_ && bool(pending_->input); }
bool TagMapValues::ImuInitialized(Map* map) const
{ return HasReadInput()?pending_->input->imu_initialized:map->isImuInitialized(); }
Sophus::SE3f TagMapValues::SourcePose(KeyFrame* k) const
{ return HasReadInput()?pending_->input->frame_rows.at(k).pose:k->GetPose(); }
bool TagMapValues::SourceBad(MapPoint* p) const
{ return HasReadInput()?pending_->input->point_rows.at(p).bad:p->isBad(); }
Eigen::Vector3f TagMapValues::SourcePosition(MapPoint* p) const
{ return HasReadInput()?pending_->input->point_rows.at(p).position:p->GetWorldPos(); }
std::vector<MapPoint*> TagMapValues::SourceSlots(KeyFrame* k) const
{ return HasReadInput()?pending_->input->frame_rows.at(k).slots:k->GetMapPointMatches(); }
MapPoint* TagMapValues::SourceSlot(KeyFrame* k,size_t index) const
{ return HasReadInput()?pending_->input->frame_rows.at(k).slots.at(index):k->GetMapPoint(index); }
std::set<KeyFrame*> TagMapValues::LoopEdges(KeyFrame* k) const
{ return HasReadInput()?pending_->input->frame_rows.at(k).loop_edges:k->GetLoopEdges(); }
std::vector<KeyFrame*> TagMapValues::KeyFrames(Map* map) const
{
    if(HasReadInput()) {
        if(pending_->input->source!=map)throw std::logic_error("Tag read input belongs to another map");
        return pending_->input->members;
    }
    return map->GetAllKeyFrames();
}
std::vector<MapPoint*> TagMapValues::Points(Map* map) const
{
    if(HasReadInput()) {
        if(pending_->input->source!=map)throw std::logic_error("Tag read input belongs to another map");
        return pending_->input->points;
    }
    return map->GetAllMapPoints();
}
Map* TagMapValues::Owner(KeyFrame* k) const {return HasReadInput()?pending_->input->frame_rows.at(k).map:k->GetMap();}
Map* TagMapValues::Owner(MapPoint* p) const {return HasReadInput()?pending_->input->point_rows.at(p).map:p->GetMap();}
std::unique_lock<std::mutex> TagMapValues::WriteLock(Map* map) const
{
    std::unique_lock<std::mutex> lock(map->mMutexMapUpdate,std::defer_lock);
    if (!pending_) lock.lock();
    return lock;
}
Sophus::SE3f TagMapValues::Pose(KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->poses.find(frame);
        if (i!=pending_->poses.end() && i->second.pose) return *i->second.pose;
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).pose:frame->GetPose();
}
Sophus::SE3f TagMapValues::InversePose(KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->poses.find(frame);
        if (i!=pending_->poses.end() && i->second.inverse) return *i->second.inverse;
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).inverse:frame->GetPoseInverse();
}
Eigen::Vector3f TagMapValues::CameraCenter(KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->poses.find(frame);
        if (i!=pending_->poses.end() && i->second.inverse) return i->second.inverse->translation();
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).inverse.translation():frame->GetCameraCenter();
}
Sophus::SE3f TagMapValues::PreviousPose(KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->poses.find(frame);
        if (i!=pending_->poses.end() && i->second.before) return *i->second.before;
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).previous:frame->mTcwBefGBA;
}
Eigen::Vector3f TagMapValues::Velocity(KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->poses.find(frame);
        if (i!=pending_->poses.end() && i->second.velocity) return *i->second.velocity;
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).velocity:frame->GetVelocity();
}
void TagMapValues::SetPose(KeyFrame* frame,const Sophus::SE3f& pose) const
{
    if (!pending_) { frame->SetPose(pose); return; }
    auto& row=pending_->poses[frame];
    if (!row.pose) row.source_pose_revision=HasReadInput()?pending_->input->frame_rows.at(frame).pose_revision:frame->TagPoseRevision();
    row.pose=pose;
    row.inverse=pose.inverse();
}
void TagMapValues::SetPreviousPose(KeyFrame* frame,const Sophus::SE3f& pose) const
{
    if (pending_) pending_->poses[frame].before=pose;
    else frame->mTcwBefGBA=pose;
}
void TagMapValues::SetVelocity(KeyFrame* frame,const Eigen::Vector3f& velocity) const
{
    if (pending_) pending_->poses[frame].velocity=velocity;
    else frame->SetVelocity(velocity);
}
Eigen::Vector3f TagMapValues::Position(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->points.find(point);
        if (i!=pending_->points.end() && i->second.position) return *i->second.position;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).position:point->GetWorldPos();
}
Eigen::Vector3f TagMapValues::Normal(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->points.find(point);
        if (i!=pending_->points.end() && i->second.depth) return i->second.depth->normal;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).normal:point->GetNormal();
}
float TagMapValues::MinRange(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->points.find(point);
        if (i!=pending_->points.end() && i->second.depth) return .8f*i->second.depth->minimum;
    }
    return HasReadInput()?.8f*pending_->input->point_rows.at(point).minimum:point->GetMinDistanceInvariance();
}
float TagMapValues::MaxRange(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->points.find(point);
        if (i!=pending_->points.end() && i->second.depth) return 1.2f*i->second.depth->maximum;
    }
    return HasReadInput()?1.2f*pending_->input->point_rows.at(point).maximum:point->GetMaxDistanceInvariance();
}
int TagMapValues::PredictScale(MapPoint* point,float distance,KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->points.find(point);
        if (i!=pending_->points.end() && i->second.depth)
            return MapPoint::ScaleLevel(i->second.depth->maximum/distance,frame);
    }
    return HasReadInput()?MapPoint::ScaleLevel(pending_->input->point_rows.at(point).maximum/distance,frame):point->PredictScale(distance,frame);
}
void TagMapValues::SetPosition(MapPoint* point,const Eigen::Vector3f& position) const
{
    if (pending_) {
        auto& write=pending_->points[point];
        if (!write.position) write.source_position_revision=HasReadInput()?pending_->input->point_rows.at(point).position_revision:point->TagPositionRevision();
        write.position=position;
    }
    else point->SetWorldPos(position);
}
void TagMapValues::SetOwner(MapPoint* point,unsigned long by,unsigned long reference) const
{
    if (pending_) pending_->points[point].owner=std::make_pair(by,reference);
    else { point->mnCorrectedByKF=by; point->mnCorrectedReference=reference; }
}
KeyFrame* TagMapValues::Reference(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->points.find(point);
        if (i!=pending_->points.end() && i->second.reference) return *i->second.reference;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).reference:point->GetReferenceKeyFrame();
}
void TagMapValues::SetReference(MapPoint* point,KeyFrame* frame) const
{
    if (pending_) pending_->points[point].reference=frame;
    else point->SetReferenceKeyFrame(frame);
}
bool TagMapValues::Bad(KeyFrame* frame) const { return HasReadInput()?pending_->input->frame_rows.at(frame).bad:frame->isBad(); }
bool TagMapValues::Bad(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->observations.find(point);
        if (i!=pending_->observations.end() && i->second.replaced_by) return true;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).bad:point->isBad();
}
cv::Mat TagMapValues::Descriptor(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->observations.find(point);
        if (i!=pending_->observations.end() && i->second.descriptor) return *i->second.descriptor;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).descriptor:point->GetDescriptor();
}
TagMapValues::Observations TagMapValues::PointObservations(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->observations.find(point);
        if (i!=pending_->observations.end()) return i->second.after;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).observations:point->GetObservations();
}
uint64_t TagMapValues::ObservationRevision(MapPoint* point) const
{
    if (pending_) {
        auto i=pending_->observations.find(point);
        if (i!=pending_->observations.end()) return i->second.revision;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).observation_revision:point->TagConnectionRevision();
}
std::vector<KeyFrame*> TagMapValues::Observers(MapPoint* point,uint64_t& revision) const
{
    if (pending_) {
        auto i=pending_->observations.find(point);
        if (i!=pending_->observations.end()) {
            revision=i->second.revision;
            std::vector<KeyFrame*> observers;
            for(const auto& entry:i->second.after) observers.push_back(entry.first);
            return observers;
        }
    }
    if(HasReadInput()) {
        const auto& row=pending_->input->point_rows.at(point);revision=row.observation_revision;
        std::vector<KeyFrame*> result;for(const auto& obs:row.observations)result.push_back(obs.first);return result;
    }
    return point->TagConnectionObservers(revision);
}
bool TagMapValues::HasObservation(MapPoint* point,KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->observations.find(point);
        if (i!=pending_->observations.end()) return i->second.after.count(frame)!=0;
    }
    return HasReadInput()?pending_->input->point_rows.at(point).observations.count(frame)!=0:point->IsInKeyFrame(frame);
}
uint64_t TagMapValues::SlotRevision(KeyFrame* frame) const
{
    if (pending_) {
        auto i=pending_->slots.find(frame);
        if(i!=pending_->slots.end()) return i->second.original_revision+i->second.increments;
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).slot_revision:frame->TagSlotRevision();
}
MapPoint* TagMapValues::Slot(KeyFrame* frame,size_t index) const
{
    if (pending_) {
        auto i=pending_->slots.find(frame);
        if (i!=pending_->slots.end()) {
            auto s=i->second.after.find(index);
            if (s!=i->second.after.end()) return s->second;
        }
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).slots.at(index):frame->GetMapPoint(index);
}
std::vector<MapPoint*> TagMapValues::Slots(KeyFrame* frame) const
{
    auto result=HasReadInput()?pending_->input->frame_rows.at(frame).slots:frame->GetMapPointMatches();
    if (pending_) {
        auto i=pending_->slots.find(frame);
        if (i!=pending_->slots.end()) for (const auto& e:i->second.after) result.at(e.first)=e.second;
    }
    return result;
}
std::set<MapPoint*> TagMapValues::MapPoints(KeyFrame* frame) const
{
    if (!pending_) return frame->GetMapPoints();
    std::set<MapPoint*> result;
    for (auto* point:Slots(frame)) if (point && !Bad(point)) result.insert(point);
    return result;
}
void TagMapValues::PutSlot(KeyFrame* frame,size_t index,MapPoint* point) const
{
    if (!pending_) {frame->AddMapPoint(point,index); return;}
    auto& writes=pending_->slots[frame];
    if (!writes.increments) writes.original_revision=HasReadInput()?pending_->input->frame_rows.at(frame).slot_revision:frame->TagSlotRevision();
    ++writes.increments;
    writes.after[index]=point;
}
bool TagMapValues::ReplaceSlot(KeyFrame* frame,int index,MapPoint* expected,MapPoint* replacement) const
{
    if (!pending_) return frame->ReplaceMapPointIfCurrent(index,expected,replacement);
    if (index<0 || index>=frame->N || Slot(frame,index)!=expected) return false;
    PutSlot(frame,index,replacement);
    return true;
}
std::vector<KeyFrame*> TagMapValues::Neighbors(KeyFrame* frame) const
{
    if (pending_) {
        auto row=pending_->connections.find(frame);
        if (row!=pending_->connections.end()) return row->second.order;
    }
    return HasReadInput()?pending_->input->frame_rows.at(frame).neighbors:frame->GetVectorCovisibleKeyFrames();
}


void TagMapWrites::Begin(Map& map)
{
    source_=&map; epoch_=map.GetLastBigChangeIdx(); change_=map.GetMapChangeIndex(); membership_=map.TagMembershipRevision();
}
bool TagMapWrites::MatchesMapState(Map& map,std::string& reason) const
{
    if (input) { reason="read_input_is_not_a_live_write_package"; return false; }
    if (source_!=&map || epoch_!=map.GetLastBigChangeIdx() || change_!=map.GetMapChangeIndex()) {
        reason="map_changed"; return false;
    }
    if (membership_!=map.TagMembershipRevision()) { reason="map_membership_changed"; return false; }
    return true;
}
bool TagMapWrites::Matches(Map& map,std::string& reason) const
{
    if(!MatchesMapState(map,reason))return false;
    for (const auto& [frame,w]:poses)
        if (w.pose && w.source_pose_revision!=frame->TagPoseRevision()) { reason="keyframe_pose_changed"; return false; }
    for (const auto& [point,w]:points)
        if (w.position && w.source_position_revision!=point->TagPositionRevision()) { reason="point_position_changed"; return false; }
    for (const auto& [point,w]:observations)
        if (w.source_revision!=point->TagConnectionRevision()) { reason="observations_changed"; return false; }
    for (const auto& row:slots) if (row.first->TagSlotRevision()!=row.second.original_revision) {
        reason="slot_changed"; return false;
    }
    return true;
}
TagMapWrites::ObservationWrite& TagMapWrites::EditObservations(MapPoint* point)
{
    auto row=observations.try_emplace(point);
    if(row.second && input) {
        const auto& source=input->point_rows.at(point);
        row.first->second.after=source.observations;
        row.first->second.source_revision=row.first->second.revision=source.observation_revision;
        row.first->second.count=source.count;
    } else if(row.second) {
        std::lock_guard<std::mutex> lock(point->mMutexFeatures);
        row.first->second.after=point->mObservations;
        row.first->second.source_revision=row.first->second.revision=point->TagConnectionRevision();
        row.first->second.count=point->nObs;
    }
    return row.first->second;
}
std::map<KeyFrame*,int> TagMapWrites::Weights(KeyFrame* frame) const
{
    auto row=connections.find(frame);
    if (row!=connections.end()) return row->second.weights;
    if (input) return input->frame_rows.at(frame).weights;
    std::lock_guard<std::mutex> lock(frame->mMutexConnections);
    return frame->mConnectedKeyFrameWeights;
}
void TagMapWrites::RecordConnections(KeyFrame* frame,const std::map<KeyFrame*,int>& weights,
        const std::vector<std::pair<int,KeyFrame*>>& ordered,KeyFrame* first_parent)
{
    std::unique_lock<std::mutex> lock(frame->mMutexConnections,std::defer_lock);
    if(!input)lock.lock();
    const bool first=input?input->frame_rows.at(frame).first_connection:frame->mbFirstConnection;
    const auto initial=input?input->initial_kf:frame->mpMap->GetInitKFid();
    const auto& native_weights=input?input->frame_rows.at(frame).weights:frame->mConnectedKeyFrameWeights;
    const auto& native_order=input?input->frame_rows.at(frame).neighbors:frame->mvpOrderedConnectedKeyFrames;
    const auto& native_ordered_weights=input?input->frame_rows.at(frame).ordered_weights:frame->mvOrderedWeights;
    if (first_parent && first && frame->mnId!=initial)
        new_parents.emplace(frame,first_parent);
    bool unchanged=weights==native_weights && ordered.size()==native_order.size();
    for(size_t i=0;unchanged && i<ordered.size();++i) {
        const auto& member=ordered[ordered.size()-1-i];
        unchanged=member.second==native_order[i] && member.first==native_ordered_weights[i];
    }
    if(unchanged) { connections.erase(frame); return; }
    auto& result=connections[frame]; result.weights=weights;
    result.order.clear(); result.ordered_weights.clear();
    for(auto i=ordered.rbegin();i!=ordered.rend();++i) {
        result.order.push_back(i->second); result.ordered_weights.push_back(i->first);
    }
}
void TagMapWrites::Publish(Map& map)
{
    if(input)throw std::logic_error("Numerical read-input preparation cannot be published as live writes");
    for (const auto& [frame,write]:poses) {
        if(write.before) frame->mTcwBefGBA=*write.before;
        if(write.pose) frame->SetPose(*write.pose);
        if(write.velocity) frame->SetVelocity(*write.velocity);
    }
    for (const auto& [point,write]:points) {
        if (write.position || write.depth) {
            std::lock_guard<std::mutex> lock(point->mMutexPos);
            if(write.position) { point->mWorldPos=*write.position; ++point->mTagPositionRevision; }
            if(write.depth) {
                point->mNormalVector=write.depth->normal;
                point->mfMinDistance=write.depth->minimum;
                point->mfMaxDistance=write.depth->maximum;
            }
        }
        if(write.owner) {
            point->mnCorrectedByKF=write.owner->first;
            point->mnCorrectedReference=write.owner->second;
        }
        if(write.reference) point->SetReferenceKeyFrame(*write.reference);
    }
    for(const auto& pair:replacements) {
        std::scoped_lock lock(pair.first->mMutexFeatures,pair.second->mMutexFeatures);
        pair.second->mnFound+=pair.first->mnFound;
        pair.second->mnVisible+=pair.first->mnVisible;
    }
    for(auto& [point,write]:observations) {
        {
            std::scoped_lock lock(point->mMutexFeatures,point->mMutexPos);
            point->mObservations.swap(write.after);
            point->mTagConnectionRevision.store(write.revision);
            point->nObs=write.count;
            if(write.replaced_by) {point->mbBad=true; point->mpReplaced=write.replaced_by;}
            if(write.descriptor) point->mDescriptor=*write.descriptor;
        }
        if(write.replaced_by) map.EraseMapPoint(point);
    }
    for(const auto& [frame,write]:slots) {
        std::lock_guard<std::mutex> lock(frame->mMutexFeatures);
        for(const auto& slot:write.after) frame->mvpMapPoints.at(slot.first)=slot.second;
        frame->mTagSlotRevision.fetch_add(write.increments);
    }
    for(auto& [frame,write]:connections) {
        std::lock_guard<std::mutex> lock(frame->mMutexConnections);
        frame->mConnectedKeyFrameWeights.swap(write.weights);
        frame->mvpOrderedConnectedKeyFrames.swap(write.order);
        frame->mvOrderedWeights.swap(write.ordered_weights);
    }
    for(const auto& [frame,parent]:new_parents) {
        {
            std::lock_guard<std::mutex> lock(frame->mMutexConnections);
            frame->mpParent=parent;
            frame->mbFirstConnection=false;
        }
        parent->AddChild(frame);
    }
}
}
