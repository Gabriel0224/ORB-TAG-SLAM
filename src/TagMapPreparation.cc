#include "TagMapPreparation.h"
#include "TagMapWrites.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"
#include "TagSegmentOptimizer.h"
#include "CameraModels/Pinhole.h"
#include <algorithm>
#include <set>
#include <chrono>

namespace ORB_SLAM3 {
constexpr TagMapPreparation::Id TagMapPreparation::empty;

void TagMapPreparation::Capture(Map* map, const TagSegmentTransactionPlan& plan)
{
    rows.clear();
    points.clear();
    const auto active = map->GetAllKeyFrames();
    std::set<Id> scope(plan.adjust_kf_ids.begin(), plan.adjust_kf_ids.end());
    scope.insert(plan.fixed_kf_ids.begin(), plan.fixed_kf_ids.end());
    Id split_frame = empty;
    for (Id id : plan.adjust_kf_ids)
        if (id > plan.first_anchor_last_kf) split_frame = std::min(split_frame, id);
    if (split_frame == empty) split_frame = plan.main_kf;
    for (KeyFrame* frame : active) {
        if (!frame || frame->isBad()) continue;
        if (frame->mnId == plan.matched_kf || frame->mnId == plan.main_kf || frame->mnId == split_frame) {
            scope.insert(frame->mnId);
            for (KeyFrame* neighbor : frame->GetVectorCovisibleKeyFrames())
                if (neighbor) scope.insert(neighbor->mnId);
        }
    }
    for (KeyFrame* frame : active) {
        if (!frame || !scope.count(frame->mnId)) continue;
        if (!frame || frame->isBad() || frame->GetMap() != map) continue;
        auto& row = rows[frame->mnId];
        row.before = frame->GetPose();
        row.bounds = {frame->mnMinX, frame->mnMaxX, frame->mnMinY, frame->mnMaxY};
        row.has_pinhole = dynamic_cast<Pinhole*>(frame->mpCamera) != nullptr;
        if (row.has_pinhole)
            for (int i = 0; i < 4; ++i) row.pinhole[i] = frame->mpCamera->getParameter(i);
        auto& slots = row.slots;
        const auto matches = frame->GetTagPointMatches(row.revision);
        slots.reserve(matches.size());
        for (MapPoint* point : matches) {
            slots.push_back(point ? point->mnId : empty);
            if (!point || points.count(point->mnId)) continue;
            Point& frozen = points[point->mnId];
            frozen.position = point->GetWorldPos();
            if (KeyFrame* ref = point->GetReferenceKeyFrame()) frozen.reference = ref->mnId;
            const auto observers = point->TagConnectionObservers(frozen.revision);
            frozen.observers.reserve(observers.size());
            for (KeyFrame* other : observers) frozen.observers.push_back(other->mnId);
        }
    }
}

void TagMapPreparation::Compute(const TagSegmentTransactionPlan& plan)
{
    for (auto& entry : points) {
        entry.second.observing_rows.clear();
        entry.second.column = std::numeric_limits<size_t>::max();
    }
    for (auto& entry : rows) {
        Row& row = entry.second;
        row.counts.clear();
        row.occupied = 0;
        row.ranges.clear();
        row.has_transfer = false;
        for (Id point : row.slots) {
            if (point == empty) continue;
            auto& source = points.at(point);
            ++row.occupied;
            if (source.observing_rows.empty() || source.observing_rows.back() != entry.first)
                source.observing_rows.push_back(entry.first);
            for (Id other : source.observers) ++row.counts[other];
        }
    }
    // Predict the exact coordinate inputs used by the two native Fuse calls. The publisher
    // verifies point positions and camera poses before consuming any negative visibility test.
    std::set<Id> scope(plan.fixed_kf_ids.begin(), plan.fixed_kf_ids.end());
    scope.insert(plan.adjust_kf_ids.begin(), plan.adjust_kf_ids.end());
    std::unordered_map<Id, g2o::Sim3> before, corrected;
    for (Id id : scope) {
        auto it = rows.find(id);
        if (it == rows.end()) continue;
        Row& row = it->second;
        auto native_pose = [&](const g2o::SE3Quat& pose) {
            return Optimizer::TagWindowPoseInSlam(pose, plan.R_tagworld_from_s, plan.t_tagworld_from_s,
                                                 plan.scale_tagworld_from_s);
        };
        Sophus::SE3f initial = row.before;
        const auto fixed = plan.fixed_pose_overrides_tagworld.find(id);
        if (fixed != plan.fixed_pose_overrides_tagworld.end()) initial = native_pose(fixed->second);
        const auto solved = plan.optimization.optimized_keyframe_poses.find(id);
        const auto after = solved == plan.optimization.optimized_keyframe_poses.end()
            ? initial : native_pose(solved->second);
        const auto scale_it = plan.optimized_scene_scales.find(id);
        const double scale = scale_it == plan.optimized_scene_scales.end() ? 1.0 : 1.0 / scale_it->second;
        before.emplace(id, g2o::Sim3(initial.unit_quaternion().cast<double>(), initial.translation().cast<double>(), 1.0));
        const g2o::Sim3 target(after.unit_quaternion().cast<double>(), scale * after.translation().cast<double>(), scale);
        corrected.emplace(id, target);
        row.transfer_before = before.at(id);
        row.transfer_after = target;
        row.has_transfer = true;
        const auto final_pose = Sophus::SE3d(target.rotation(), target.translation() / target.scale()).cast<float>();
        Sophus::Sim3f scw(final_pose.unit_quaternion(), final_pose.translation());
        scw.setScale(1.f);
        row.fusion_pose = Sophus::SE3f(scw.rotationMatrix(), scw.translation() / scw.scale());
    }
    const Id split = plan.first_anchor_last_kf ? plan.first_anchor_last_kf : (plan.first_kf ? plan.first_kf - 1 : 0);
    std::vector<Point*> columns;
    for (auto& entry : points) {
        Point& point = entry.second;
        point.expected = point.position;
        const auto owner = corrected.find(point.reference);
        if (owner != corrected.end() && plan.move_map_points)
            point.expected = owner->second.inverse().map(before.at(point.reference).map(point.position.cast<double>())).cast<float>();
        if (point.reference > split) continue;
        point.column = columns.size();
        columns.push_back(&point);
    }
    for (Id id : plan.adjust_kf_ids) {
        auto it = rows.find(id);
        if (it == rows.end()) continue;
        Row& row = it->second;
        const auto center = row.fusion_pose.inverse().translation();
        row.ranges.reserve(columns.size());
        for (const Point* point : columns) {
            const Eigen::Vector3f camera = row.fusion_pose * point->expected;
            bool visible = !(camera.z() < 0.f);
            if (visible && row.has_pinhole) {
                const auto uv = Pinhole::ProjectWithParameters(row.pinhole.data(), camera);
                visible = uv.x() >= row.bounds[0] && uv.x() < row.bounds[1]
                       && uv.y() >= row.bounds[2] && uv.y() < row.bounds[3];
            }
            row.ranges.push_back(visible ? (point->expected - center).norm() : -1.f);
        }
    }
}

bool TagMapPreparation::SameTransfer(Id owner, const g2o::Sim3& before, const g2o::Sim3& after) const
{
    auto it = rows.find(owner);
    if (it == rows.end() || !it->second.has_transfer) return false;
    const auto same = [](const g2o::Sim3& a, const g2o::Sim3& b) {
        return a.scale() == b.scale() && (a.translation().array() == b.translation().array()).all()
            && (a.rotation().coeffs().array() == b.rotation().coeffs().array()).all();
    };
    return same(before, it->second.transfer_before) && same(after, it->second.transfer_after);
}

bool TagMapPreparation::PreparedPosition(Id id, Id owner, const Eigen::Vector3f& initial,
                                        Eigen::Vector3f& result) const
{
    auto it = points.find(id);
    if (it == points.end() || it->second.reference != owner ||
        !(it->second.position.array() == initial.array()).all()) return false;
    result = it->second.expected;
    return true;
}

TagFusionInputs::TagFusionInputs(const TagMapPreparation& work, const std::vector<MapPoint*>& points, const TagMapValues& access)
    : work_(work)
{
    candidates_.reserve(points.size());
    for (MapPoint* point : points) {
        Candidate item{std::numeric_limits<size_t>::max(), 0.f, 0.f};
        if (point && !access.Bad(point)) {
            const auto it = work.points.find(point->mnId);
            if (it != work.points.end() && it->second.column != item.column
                && (access.Position(point).array() == it->second.expected.array()).all()) {
                item.column = it->second.column;
                item.minimum = access.MinRange(point);
                item.maximum = access.MaxRange(point);
            }
        }
        candidates_.push_back(item);
    }
}

void TagFusionInputs::Select(KeyFrame* frame, const Sophus::Sim3f& scw,
                             const std::vector<MapPoint*>& points, std::vector<MapPoint*>& selected) const
{
    const auto found = work_.rows.find(frame->mnId);
    const Sophus::SE3f tcw(scw.rotationMatrix(), scw.translation() / scw.scale());
    if (found == work_.rows.end() || found->second.ranges.empty() ||
        !(found->second.fusion_pose.params().array() == tcw.params().array()).all()) {
        selected = points;
        return;
    }
    const auto& row = found->second;
    if (row.has_pinhole) {
        if (!dynamic_cast<Pinhole*>(frame->mpCamera)) { selected = points; return; }
        for (int i = 0; i < 4; ++i)
            if (row.pinhole[i] != frame->mpCamera->getParameter(i)) { selected = points; return; }
    }
    selected.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& item = candidates_[i];
        if (item.column < row.ranges.size()) {
            const float range = row.ranges[item.column];
            if (range < 0.f || range < item.minimum || range > item.maximum) continue;
        }
        selected.push_back(points[i]);
    }

}

void TagConnectionBatch::Record(KeyFrame* frame, std::map<KeyFrame*, int> weights)
{
    if (weights.empty()) return;
    if (access_.Pending()) own_order_.push_back(frame);
    auto selected = KeyFrame::SelectConnectionNeighbors(weights);
    for (const auto& edge : selected)
        writes_[edge.second].incoming.emplace_back(edge.first, frame);
    std::sort(selected.begin(), selected.end());
    Row& row = writes_[frame];
    if (!row.first_parent) row.first_parent = selected.back().second;
    row.weights = std::move(weights);
    row.selected = std::move(selected);
    // A native own-row assignment supersedes all *earlier* reciprocal adds
    // to this row, including their temporary full-neighborhood ordering.
    row.incoming.clear();
}

bool TagConnectionBatch::PublishRow(KeyFrame* frame, Row& row)
{
    const bool has_own_counts = !row.weights.empty();
    if (!has_own_counts && access_.Pending()) {
        row.weights = access_.Pending()->Weights(frame);
    } else if (!has_own_counts) {
        std::lock_guard<std::mutex> lock(frame->mMutexConnections);
        row.weights = frame->mConnectedKeyFrameWeights;
    }
    // An effective AddConnection rebuilds the complete ordered list even
    // when a later add restores the original weight. An equal add does not.
    bool full_order = false;
    for (const auto& edge : row.incoming) {
        auto it = row.weights.find(edge.second);
        if (it != row.weights.end() && it->second == edge.first) continue;
        row.weights[edge.second] = edge.first;
        full_order = true;
    }
    if (!has_own_counts && !full_order) return false;
    if (full_order) {
        row.selected.clear();
        row.selected.reserve(row.weights.size());
        for (const auto& edge : row.weights)
            if (!access_.Bad(edge.first)) row.selected.emplace_back(edge.second, edge.first);
        std::sort(row.selected.begin(), row.selected.end());
    }

    if (access_.Pending()) {
        access_.Pending()->RecordConnections(frame,row.weights,row.selected,row.first_parent);
        return true;
    }
    KeyFrame* parent = nullptr;
    {
        std::lock_guard<std::mutex> lock(frame->mMutexConnections);
        if (frame->mConnectedKeyFrameWeights != row.weights)
            frame->mConnectedKeyFrameWeights.swap(row.weights);
        frame->mvpOrderedConnectedKeyFrames.resize(row.selected.size());
        frame->mvOrderedWeights.resize(row.selected.size());
        size_t index = 0;
        for (auto it = row.selected.rbegin(); it != row.selected.rend(); ++it, ++index) {
            frame->mvOrderedWeights[index] = it->first;
            frame->mvpOrderedConnectedKeyFrames[index] = it->second;
        }
        if (row.first_parent && frame->mbFirstConnection && frame->mnId != frame->mpMap->GetInitKFid()) {
            parent = row.first_parent;
            frame->mpParent = parent;
            frame->mbFirstConnection = false;
        }
    }
    if (parent) parent->AddChild(frame);
    return true;
}

size_t TagConnectionBatch::Publish()
{
    if (access_.Pending() && !own_order_.empty()) {
        TagMapWrites::FusionOperation pass{};
        pass.connection_pass = true;
        pass.connection_order = std::move(own_order_);
        access_.Pending()->fusion_operations.push_back(std::move(pass));
    }
    size_t published = 0;
    for (auto& item : writes_)
        if (PublishRow(item.first, item.second)) ++published;
    writes_.clear();
    return published;
}

TagConnectionUpdate::TagConnectionUpdate(const TagMapPreparation& prepared, Map* map, const TagMapValues& access)
    : access_(access), prepared_(prepared), map_(map)
{
    for (KeyFrame* frame : access_.KeyFrames(map))
        if (frame) frames_.emplace(frame->mnId, frame);
    std::unordered_map<unsigned long, MapPoint*> live;
    for (MapPoint* point : access_.Points(map))
        if (point && prepared.points.count(point->mnId)) live.emplace(point->mnId, point);
    watches_.reserve(prepared.points.size());
    for (const auto& entry : prepared.points) {
        auto it = live.find(entry.first);
        watches_.push_back({it == live.end() ? nullptr : it->second, &entry.second});
    }
}

void TagConnectionUpdate::BeginPass()
{
    timing = {};
    changed_rows_.clear();
    for (const auto& watch : watches_)
        if (!watch.live || access_.ObservationRevision(watch.live) != watch.source->revision)
            changed_rows_.insert(watch.source->observing_rows.begin(), watch.source->observing_rows.end());
}

void TagConnectionUpdate::Update(KeyFrame* frame, TagConnectionBatch* batch)
{
    const auto start = std::chrono::steady_clock::now();
    const auto found = prepared_.rows.find(frame->mnId);
    const TagMapPreparation::Row* source = found == prepared_.rows.end() ? nullptr : &found->second;
    TagMapPreparation::Counts counts;
    if (source) counts = source->counts;
    std::vector<MapPoint*> live;
    if (source && access_.SlotRevision(frame) == source->revision && !changed_rows_.count(frame->mnId)) {
        unchanged += source->occupied;
    } else {
        live = access_.Slots(frame);
        const size_t old_size = source ? source->slots.size() : 0;
        for (size_t i = 0; i < std::max(live.size(), old_size); ++i) {
            MapPoint* point = i < live.size() ? live[i] : nullptr;
            const auto old_id = i < old_size ? source->slots[i] : TagMapPreparation::empty;
            if (!point && old_id == TagMapPreparation::empty) continue;
            const auto* old = old_id == TagMapPreparation::empty ? nullptr : &prepared_.points.at(old_id);
            if (point && old && old_id == point->mnId && access_.ObservationRevision(point) == old->revision) {
                ++unchanged;
                continue;
            }
            ++changed;
            if (old) for (auto id : old->observers) --counts[id];
            if (point) {
                uint64_t revision;
                for (KeyFrame* observer : access_.Observers(point,revision)) {
                    ++counts[observer->mnId];
                    frames_.emplace(observer->mnId, observer);
                }
            }
        }
    }
    const auto delta_finished = std::chrono::steady_clock::now();
    std::map<KeyFrame*, int> native;
    for (const auto& entry : counts) {
        if (entry.second <= 0 || entry.first == frame->mnId) continue;
        auto it = frames_.find(entry.first);
        // An observation may name a queued keyframe before Map::AddKeyFrame.
        if (it == frames_.end()) {
            ++timing.missing_ids;
            if (live.empty()) live = access_.Slots(frame);
            for (MapPoint* point : live) {
                ++timing.resolver_slots;
                if (!point) continue;
                uint64_t revision;
                for (KeyFrame* observer : access_.Observers(point,revision))
                    frames_.emplace(observer->mnId, observer);
                it = frames_.find(entry.first);
                if (it != frames_.end()) break;
            }
        }
        if (it != frames_.end() && !access_.Bad(it->second) && access_.Owner(it->second) == map_)
            native.emplace(it->second, entry.second);
    }
    const auto resolved = std::chrono::steady_clock::now();
    if (batch) batch->Record(frame, std::move(native));
    else frame->ApplyConnectionCounts(native, true);
    using Milliseconds = std::chrono::duration<double, std::milli>;
    timing.delta_ms += Milliseconds(delta_finished - start).count();
    timing.resolve_ms += Milliseconds(resolved - delta_finished).count();
    timing.connections_ms += Milliseconds(std::chrono::steady_clock::now() - resolved).count();
    ++rows;
}
}
