/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/

#include "MapDrawer.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "TagSegmentOptimizer.h"
#include <pangolin/pangolin.h>
#include <mutex>

namespace ORB_SLAM3
{


MapDrawer::MapDrawer(Atlas* pAtlas, const string &strSettingPath, Settings* settings):mpAtlas(pAtlas)
{
    if(settings){
        newParameterLoader(settings);
    }
    else{
        cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);
        bool is_correct = ParseViewerParamFile(fSettings);

        if(!is_correct)
        {
            std::cerr << "**ERROR in the config file, the format is not correct**" << std::endl;
            try
            {
                throw -1;
            }
            catch(exception &e)
            {

            }
        }
    }
}

void MapDrawer::newParameterLoader(Settings *settings) {
    mKeyFrameSize = settings->keyFrameSize();
    mKeyFrameLineWidth = settings->keyFrameLineWidth();
    mGraphLineWidth = settings->graphLineWidth();
    mPointSize = settings->pointSize();
    mCameraSize = settings->cameraSize();
    mCameraLineWidth  = settings->cameraLineWidth();
}

bool MapDrawer::ParseViewerParamFile(cv::FileStorage &fSettings)
{
    bool b_miss_params = false;

    cv::FileNode node = fSettings["Viewer.KeyFrameSize"];
    if(!node.empty())
    {
        mKeyFrameSize = node.real();
    }
    else
    {
        std::cerr << "*Viewer.KeyFrameSize parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.KeyFrameLineWidth"];
    if(!node.empty())
    {
        mKeyFrameLineWidth = node.real();
    }
    else
    {
        std::cerr << "*Viewer.KeyFrameLineWidth parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.GraphLineWidth"];
    if(!node.empty())
    {
        mGraphLineWidth = node.real();
    }
    else
    {
        std::cerr << "*Viewer.GraphLineWidth parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.PointSize"];
    if(!node.empty())
    {
        mPointSize = node.real();
    }
    else
    {
        std::cerr << "*Viewer.PointSize parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.CameraSize"];
    if(!node.empty())
    {
        mCameraSize = node.real();
    }
    else
    {
        std::cerr << "*Viewer.CameraSize parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["Viewer.CameraLineWidth"];
    if(!node.empty())
    {
        mCameraLineWidth = node.real();
    }
    else
    {
        std::cerr << "*Viewer.CameraLineWidth parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    return !b_miss_params;
}

void MapDrawer::DrawMapPoints()
{
    Map* pActiveMap = mpAtlas->GetCurrentMap();
    if(!pActiveMap)
        return;

    const vector<MapPoint*> &vpMPs = pActiveMap->GetAllMapPoints();
    const vector<MapPoint*> &vpRefMPs = pActiveMap->GetReferenceMapPoints();

    set<MapPoint*> spRefMPs(vpRefMPs.begin(), vpRefMPs.end());
    if(!vpMPs.empty())
    {
        glPointSize(mPointSize);
        glBegin(GL_POINTS);
        glColor3f(0.0,0.0,0.0);

        for(size_t i=0, iend=vpMPs.size(); i<iend;i++)
        {
            if(vpMPs[i]->isBad() || spRefMPs.count(vpMPs[i]))
                continue;
            Eigen::Matrix<float,3,1> pos = vpMPs[i]->GetWorldPos();
            glVertex3f(pos(0),pos(1),pos(2));
        }
        glEnd();

        glPointSize(mPointSize);
        glBegin(GL_POINTS);
        glColor3f(1.0,0.0,0.0);

        for(set<MapPoint*>::iterator sit=spRefMPs.begin(), send=spRefMPs.end(); sit!=send; sit++)
        {
            if((*sit)->isBad())
                continue;
            Eigen::Matrix<float,3,1> pos = (*sit)->GetWorldPos();
            glVertex3f(pos(0),pos(1),pos(2));
        }

        glEnd();
    }

    std::vector<TagMapOverlayPolygon> detected_polygons_s;
    std::vector<TagMapOverlayPolygon> reprojected_polygons_s;
    std::vector<TagMapOverlayPolygon> corrected_polygons_s;
    {
        unique_lock<mutex> lock(mMutexTagOverlay);
        detected_polygons_s = mvDetectedTagPolygonsS;
        reprojected_polygons_s = mvReprojectedTagPolygonsS;
        corrected_polygons_s = mvCorrectedTagPolygonsS;
    }

    if(!detected_polygons_s.empty())
    {
        glPointSize(std::max(8.0f, mPointSize * 4.0f));
        glBegin(GL_POINTS);
        glColor3f(1.0f, 0.7f, 0.0f);
        for(const TagMapOverlayPolygon& polygon : detected_polygons_s)
        {
            for(const cv::Point3f& p : polygon.corners)
                glVertex3f(p.x, p.y, p.z);
        }
        glEnd();

        glLineWidth(3.0f);
        glColor3f(1.0f, 0.7f, 0.0f);
        for(const TagMapOverlayPolygon& polygon : detected_polygons_s)
        {
            glBegin(GL_LINE_LOOP);
            for(const cv::Point3f& p : polygon.corners)
                glVertex3f(p.x, p.y, p.z);
            glEnd();
        }
    }

    if(!reprojected_polygons_s.empty())
    {
        glPointSize(std::max(8.0f, mPointSize * 4.0f));
        glBegin(GL_POINTS);
        glColor3f(0.0f, 0.35f, 0.0f);
        for(const TagMapOverlayPolygon& polygon : reprojected_polygons_s)
        {
            for(const cv::Point3f& p : polygon.corners)
                glVertex3f(p.x, p.y, p.z);
        }
        glEnd();

        glLineWidth(3.0f);
        glColor3f(0.0f, 0.35f, 0.0f);
        for(const TagMapOverlayPolygon& polygon : reprojected_polygons_s)
        {
            glBegin(GL_LINE_LOOP);
            for(const cv::Point3f& p : polygon.corners)
                glVertex3f(p.x, p.y, p.z);
            glEnd();
        }
    }

    if(!corrected_polygons_s.empty())
    {
        glPointSize(std::max(8.0f, mPointSize * 4.0f));
        glBegin(GL_POINTS);
        glColor3f(0.4f, 0.9f, 1.0f);
        for(const TagMapOverlayPolygon& polygon : corrected_polygons_s)
        {
            for(const cv::Point3f& p : polygon.corners)
                glVertex3f(p.x, p.y, p.z);
        }
        glEnd();

        glLineWidth(3.0f);
        glColor3f(0.4f, 0.9f, 1.0f);
        for(const TagMapOverlayPolygon& polygon : corrected_polygons_s)
        {
            glBegin(GL_LINE_LOOP);
            for(const cv::Point3f& p : polygon.corners)
                glVertex3f(p.x, p.y, p.z);
            glEnd();
        }
    }
}

void MapDrawer::DrawKeyFrames(const bool bDrawKF, const bool bDrawGraph, const bool bDrawInertialGraph, const bool bDrawOptLba)
{
    const float &w = mKeyFrameSize;
    const float h = w*0.75;
    const float z = w*0.6;

    Map* pActiveMap = mpAtlas->GetCurrentMap();
    if(!pActiveMap)
        return;

    // DEBUG LBA
    std::set<long unsigned int> sOptKFs;
    std::set<long unsigned int> sFixedKFs;
    {
        unique_lock<mutex> lock(pActiveMap->mMutexLbaDebugKFs);
        sOptKFs = pActiveMap->msOptKFs;
        sFixedKFs = pActiveMap->msFixedKFs;
    }
    MapDrawerObservationSpan first_observation_span;
    MapDrawerObservationSpan current_observation_span;
    {
        unique_lock<mutex> lock(mMutexTagOverlay);
        first_observation_span = mFirstObservationSpan;
        current_observation_span = mCurrentObservationSpan;
    }

    auto is_kf_in_span = [](const unsigned long kf_id, const MapDrawerObservationSpan& span)
    {
        return span.IsValid() &&
               kf_id >= span.start_kf_id &&
               kf_id <= span.end_kf_id;
    };

    auto should_highlight_observation_span = [&](const KeyFrame* pKF, const Map* pMap)
    {
        return pMap == pActiveMap &&
               pKF &&
               (is_kf_in_span(pKF->mnId, first_observation_span) ||
                is_kf_in_span(pKF->mnId, current_observation_span));
    };

    auto draw_filled_keyframe = [&]()
    {
        glColor3f(1.0f, 0.0f, 0.0f);

        glBegin(GL_TRIANGLES);
        glVertex3f(0,0,0);
        glVertex3f(w,h,z);
        glVertex3f(w,-h,z);

        glVertex3f(0,0,0);
        glVertex3f(w,-h,z);
        glVertex3f(-w,-h,z);

        glVertex3f(0,0,0);
        glVertex3f(-w,-h,z);
        glVertex3f(-w,h,z);

        glVertex3f(0,0,0);
        glVertex3f(-w,h,z);
        glVertex3f(w,h,z);
        glEnd();

        glBegin(GL_QUADS);
        glVertex3f(w,h,z);
        glVertex3f(w,-h,z);
        glVertex3f(-w,-h,z);
        glVertex3f(-w,h,z);
        glEnd();
    };

    auto draw_keyframe_wire = [&](KeyFrame* pKF, const bool use_origin_color)
    {
        const unsigned int index_color = pKF->mnOriginMapId;
        const bool highlight_observation_span =
            should_highlight_observation_span(pKF, pKF ? pKF->GetMap() : nullptr);

        glPushMatrix();
        const Eigen::Matrix4f Twc = pKF->GetPoseInverse().matrix();
        glMultMatrixf((GLfloat*)Twc.data());

        if(highlight_observation_span)
            draw_filled_keyframe();

        if(!pKF->GetParent())
        {
            glLineWidth(mKeyFrameLineWidth*5);
            glColor3f(1.0f,0.0f,0.0f);
        }
        else
        {
            glLineWidth(mKeyFrameLineWidth);
            if(highlight_observation_span)
            {
                glColor3f(1.0f, 0.0f, 0.0f);
            }
            else if(use_origin_color)
            {
                glColor3f(mfFrameColors[index_color][0],
                          mfFrameColors[index_color][1],
                          mfFrameColors[index_color][2]);
            }
            else if(bDrawOptLba)
            {
                if(sOptKFs.find(pKF->mnId) != sOptKFs.end())
                    glColor3f(0.0f,1.0f,0.0f); // Green -> Opt KFs
                else if(sFixedKFs.find(pKF->mnId) != sFixedKFs.end())
                    glColor3f(1.0f,0.0f,0.0f); // Red -> Fixed KFs
                else
                    glColor3f(0.0f,0.0f,1.0f); // Basic color
            }
            else
            {
                glColor3f(0.0f,0.0f,1.0f); // Basic color
            }
        }

        glBegin(GL_LINES);
        glVertex3f(0,0,0);
        glVertex3f(w,h,z);
        glVertex3f(0,0,0);
        glVertex3f(w,-h,z);
        glVertex3f(0,0,0);
        glVertex3f(-w,-h,z);
        glVertex3f(0,0,0);
        glVertex3f(-w,h,z);

        glVertex3f(w,h,z);
        glVertex3f(w,-h,z);

        glVertex3f(-w,h,z);
        glVertex3f(-w,-h,z);

        glVertex3f(-w,h,z);
        glVertex3f(w,h,z);

        glVertex3f(-w,-h,z);
        glVertex3f(w,-h,z);
        glEnd();

        glPopMatrix();
    };

    const vector<KeyFrame*> vpKFs = pActiveMap->GetAllKeyFrames();

    if(bDrawKF)
    {
        for(size_t i=0; i<vpKFs.size(); i++)
        {
            KeyFrame* pKF = vpKFs[i];
            if(!pKF)
                continue;
            draw_keyframe_wire(pKF, false);
        }
    }

    if(bDrawGraph)
    {
        glLineWidth(mGraphLineWidth);
        glColor4f(0.0f,1.0f,0.0f,0.6f);
        glBegin(GL_LINES);

        // cout << "-----------------Draw graph-----------------" << endl;
        for(size_t i=0; i<vpKFs.size(); i++)
        {
            // Covisibility Graph
            const vector<KeyFrame*> vCovKFs = vpKFs[i]->GetCovisiblesByWeight(100);
            Eigen::Vector3f Ow = vpKFs[i]->GetCameraCenter();
            if(!vCovKFs.empty())
            {
                for(vector<KeyFrame*>::const_iterator vit=vCovKFs.begin(), vend=vCovKFs.end(); vit!=vend; vit++)
                {
                    if((*vit)->mnId<vpKFs[i]->mnId)
                        continue;
                    Eigen::Vector3f Ow2 = (*vit)->GetCameraCenter();
                    glVertex3f(Ow(0),Ow(1),Ow(2));
                    glVertex3f(Ow2(0),Ow2(1),Ow2(2));
                }
            }

            // Spanning tree
            KeyFrame* pParent = vpKFs[i]->GetParent();
            if(pParent)
            {
                Eigen::Vector3f Owp = pParent->GetCameraCenter();
                glVertex3f(Ow(0),Ow(1),Ow(2));
                glVertex3f(Owp(0),Owp(1),Owp(2));
            }

            // Loops
            set<KeyFrame*> sLoopKFs = vpKFs[i]->GetLoopEdges();
            for(set<KeyFrame*>::iterator sit=sLoopKFs.begin(), send=sLoopKFs.end(); sit!=send; sit++)
            {
                if((*sit)->mnId<vpKFs[i]->mnId)
                    continue;
                Eigen::Vector3f Owl = (*sit)->GetCameraCenter();
                glVertex3f(Ow(0),Ow(1),Ow(2));
                glVertex3f(Owl(0),Owl(1),Owl(2));
            }
        }

        glEnd();
    }

    if(bDrawInertialGraph && pActiveMap->isImuInitialized())
    {
        glLineWidth(mGraphLineWidth);
        glColor4f(1.0f,0.0f,0.0f,0.6f);
        glBegin(GL_LINES);

        //Draw inertial links
        for(size_t i=0; i<vpKFs.size(); i++)
        {
            KeyFrame* pKFi = vpKFs[i];
            Eigen::Vector3f Ow = pKFi->GetCameraCenter();
            KeyFrame* pNext = pKFi->mNextKF;
            if(pNext)
            {
                Eigen::Vector3f Owp = pNext->GetCameraCenter();
                glVertex3f(Ow(0),Ow(1),Ow(2));
                glVertex3f(Owp(0),Owp(1),Owp(2));
            }
        }

        glEnd();
    }

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();

    if(bDrawKF)
    {
        for(Map* pMap : vpMaps)
        {
            if(pMap == pActiveMap)
                continue;

            vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();

            for(size_t i=0; i<vpKFs.size(); i++)
            {
                KeyFrame* pKF = vpKFs[i];
                if(!pKF)
                    continue;
                draw_keyframe_wire(pKF, true);
            }
        }
    }
}

void MapDrawer::DrawCurrentCamera(pangolin::OpenGlMatrix &Twc)
{
    const float &w = mCameraSize;
    const float h = w*0.75;
    const float z = w*0.6;

    glPushMatrix();

#ifdef HAVE_GLES
        glMultMatrixf(Twc.m);
#else
        glMultMatrixd(Twc.m);
#endif

    glLineWidth(mCameraLineWidth);
    glColor3f(0.0f,1.0f,0.0f);
    glBegin(GL_LINES);
    glVertex3f(0,0,0);
    glVertex3f(w,h,z);
    glVertex3f(0,0,0);
    glVertex3f(w,-h,z);
    glVertex3f(0,0,0);
    glVertex3f(-w,-h,z);
    glVertex3f(0,0,0);
    glVertex3f(-w,h,z);

    glVertex3f(w,h,z);
    glVertex3f(w,-h,z);

    glVertex3f(-w,h,z);
    glVertex3f(-w,-h,z);

    glVertex3f(-w,h,z);
    glVertex3f(w,h,z);

    glVertex3f(-w,-h,z);
    glVertex3f(w,-h,z);
    glEnd();

    glPopMatrix();
}


void MapDrawer::SetCurrentCameraPose(const Sophus::SE3f &Tcw)
{
    unique_lock<mutex> lock(mMutexCamera);
    mCameraPose = Tcw.inverse();
}

void MapDrawer::SetTagOverlayPolygons(const std::vector<TagMapOverlayPolygon>& detected_polygons_s,
                                      const std::vector<TagMapOverlayPolygon>& reprojected_polygons_s,
                                      const std::vector<TagMapOverlayPolygon>& corrected_polygons_s)
{
    unique_lock<mutex> lock(mMutexTagOverlay);
    mvDetectedTagPolygonsS = detected_polygons_s;
    mvReprojectedTagPolygonsS = reprojected_polygons_s;
    mvCorrectedTagPolygonsS = corrected_polygons_s;
}

void MapDrawer::SetTagObservationSpans(const TagObservationKfSpan& first_span,
                                       const TagObservationKfSpan& current_span)
{
    unique_lock<mutex> lock(mMutexTagOverlay);
    mFirstObservationSpan.start_kf_id = first_span.start_kf_id;
    mFirstObservationSpan.end_kf_id = first_span.end_kf_id;
    mCurrentObservationSpan.start_kf_id = current_span.start_kf_id;
    mCurrentObservationSpan.end_kf_id = current_span.end_kf_id;
}

void MapDrawer::GetCurrentOpenGLCameraMatrix(pangolin::OpenGlMatrix &M, pangolin::OpenGlMatrix &MOw)
{
    Eigen::Matrix4f Twc;
    {
        unique_lock<mutex> lock(mMutexCamera);
        Twc = mCameraPose.matrix();
    }

    for (int i = 0; i<4; i++) {
        M.m[4*i] = Twc(0,i);
        M.m[4*i+1] = Twc(1,i);
        M.m[4*i+2] = Twc(2,i);
        M.m[4*i+3] = Twc(3,i);
    }

    MOw.SetIdentity();
    MOw.m[12] = Twc(0,3);
    MOw.m[13] = Twc(1,3);
    MOw.m[14] = Twc(2,3);
}
} //namespace ORB_SLAM
