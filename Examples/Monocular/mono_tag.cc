/**
* Monocular private-sequence and tagged KITTI runner for ORB-Tag-SLAM.
* The core library keeps the ORB_SLAM3 namespace for compatibility.
*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

#include <opencv2/core/core.hpp>

#include "System.h"

using namespace std;

namespace
{
const string kSettingsPath = string(ORB_TAG_SLAM_ROOT) + "/Examples/Monocular/mono_tag.yaml";

struct PlaybackControl
{
    bool realtime = true;
    double speed = 1.0;

    double SleepSeconds(const double frame_interval_s, const double tracking_time_s) const
    {
        if(!realtime || frame_interval_s <= 0.0)
            return 0.0;
        const double safe_speed = speed > 1e-6 ? speed : 1.0;
        const double target_interval_s = frame_interval_s / safe_speed;
        return std::max(0.0, target_interval_s - tracking_time_s);
    }
};

class TeeStreamBuf : public std::streambuf
{
public:
    TeeStreamBuf(std::streambuf* primary, std::streambuf* secondary)
        : mpPrimary(primary), mpSecondary(secondary)
    {
    }

protected:
    int overflow(int c) override
    {
        if(c == traits_type::eof())
            return traits_type::not_eof(c);

        const int primary = mpPrimary ? mpPrimary->sputc(static_cast<char>(c)) : traits_type::not_eof(c);
        const int secondary = mpSecondary ? mpSecondary->sputc(static_cast<char>(c)) : traits_type::not_eof(c);
        if(primary == traits_type::eof() || secondary == traits_type::eof())
            return traits_type::eof();
        return c;
    }

    int sync() override
    {
        const int primary = mpPrimary ? mpPrimary->pubsync() : 0;
        const int secondary = mpSecondary ? mpSecondary->pubsync() : 0;
        return (primary == 0 && secondary == 0) ? 0 : -1;
    }

private:
    std::streambuf* mpPrimary = nullptr;
    std::streambuf* mpSecondary = nullptr;
};

class ScopedStreamTee
{
public:
    ScopedStreamTee(std::ostream& stream, std::streambuf* secondary)
        : mStream(stream), mpOriginal(stream.rdbuf()), mTee(mpOriginal, secondary)
    {
        mStream.rdbuf(&mTee);
    }

    ~ScopedStreamTee()
    {
        mStream.rdbuf(mpOriginal);
    }

private:
    std::ostream& mStream;
    std::streambuf* mpOriginal = nullptr;
    TeeStreamBuf mTee;
};

bool EnsureDir(const string& path)
{
    if(path.empty())
        return false;

    string p = path;
    if(p.back() == '/')
        p.pop_back();

    size_t i = 0;
    while(i < p.size())
    {
        if(p[i] == '/')
        {
            string sub = p.substr(0, i);
            if(!sub.empty())
            {
                struct stat st;
                if(stat(sub.c_str(), &st) != 0)
                {
                    if(mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST)
                        return false;
                }
            }
        }
        ++i;
    }

    struct stat st;
    if(stat(p.c_str(), &st) != 0)
    {
        if(mkdir(p.c_str(), 0755) != 0 && errno != EEXIST)
            return false;
    }
    else if(!S_ISDIR(st.st_mode))
    {
        return false;
    }

    return true;
}

bool FileExists(const string& path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

string CreateRunDirectory(const string& base_path)
{
    std::time_t now = std::time(nullptr);
    std::tm local_tm{};
#if defined(_WIN32)
    localtime_s(&local_tm, &now);
#else
    localtime_r(&now, &local_tm);
#endif

    std::ostringstream oss;
    oss << base_path;
    if(!base_path.empty() && base_path.back() != '/')
        oss << "/";
    oss << std::put_time(&local_tm, "%Y%m%d_%H%M");
    if(!EnsureDir(base_path))
        throw runtime_error("Cannot create output root: " + base_path);
    const string stem = oss.str();
    // Reserve the directory atomically, including for concurrent launches.
    for(unsigned i = 0; ; ++i)
    {
        const string dir = i == 0 ? stem : stem + "(" + to_string(i) + ")";
        if(mkdir(dir.c_str(), 0755) == 0)
            return dir;
        if(errno != EEXIST)
            throw runtime_error("Cannot create run directory: " + dir);
    }
}

// System and Tracking reopen the YAML by filename. Keep the calibration
// and paths intact and bind the optimizer's output to this run only.
string PreparePrivateSettings(const string& source, const string& run_dir, const string& vocabulary)
{
    ifstream in(source);
    if(!in)
        throw runtime_error("Cannot read " + source);
    const string path = run_dir + "/settings.yaml";
    ofstream out(path);
    const auto write_paths = [&]() {
        out << "Paths.Vocabulary: " << quoted(vocabulary) << '\n'
            << "Tag.Sim3Window.AuditDirectory: " << quoted(run_dir + "/audit") << '\n';
    };
    bool written = false;
    string line;
    while(getline(in, line))
    {
        const size_t start = line.find_first_not_of(" \t");
        if(start != string::npos)
        {
            const string key = line.substr(start, line.find_first_of(" \t:", start) - start);
            if(key == "Tag.Sim3Window.AuditDirectory" || key == "Paths.Vocabulary")
                continue;
        }
        if(!written && line.compare(0, 3, "...") == 0)
        {
            write_paths();
            written = true;
        }
        out << line << '\n';
    }
    if(!written)
        write_paths();
    out.close();
    if(in.bad() || !out)
        throw runtime_error("Cannot prepare " + path);
    return path;
}

int DaysFromCivil(int y, unsigned m, unsigned d)
{
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int>(doe) - 719468;
}

bool ParseTimestamp(const string& line, double& out_seconds)
{
    string s = line;
    while(!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.pop_back();
    size_t start = 0;
    while(start < s.size() && std::isspace(static_cast<unsigned char>(s[start])))
        ++start;
    if(start > 0)
        s = s.substr(start);
    if(s.empty())
        return false;

    char* end = nullptr;
    errno = 0;
    const double numeric = std::strtod(s.c_str(), &end);
    if(end == s.data() + s.size())
    {
        out_seconds = numeric;
        return errno != ERANGE && std::isfinite(numeric);
    }

    // YYYY-MM-DD HH:MM:SS[.fraction], without truncating the fraction to ms.
    const string pattern = "dddd-dd-dd dd:dd:dd";
    if(s.size() < pattern.size())
        return false;
    for(size_t i = 0; i < pattern.size(); ++i)
    {
        if(pattern[i] == 'd' ? !std::isdigit(static_cast<unsigned char>(s[i])) : s[i] != pattern[i])
            return false;
    }
    double fraction = 0.0;
    if(s.size() > 19)
    {
        if(s[19] != '.' || s.size() == 20 || s.find_first_not_of("0123456789", 20) != string::npos)
            return false;
        fraction = std::strtod(s.c_str() + 19, &end);
        if(end != s.data() + s.size())
            return false;
    }
    const int year = stoi(s.substr(0, 4));
    const int month = stoi(s.substr(5, 2));
    const int day = stoi(s.substr(8, 2));
    const int hour = stoi(s.substr(11, 2));
    const int minute = stoi(s.substr(14, 2));
    const int second = stoi(s.substr(17, 2));
    if(year < 1 || month < 1 || month > 12 || day < 1 || day > 31 ||
       hour > 23 || minute > 59 || second > 59)
        return false;
    const int days = DaysFromCivil(year, month, day);
    const int next_month = month == 12 ? DaysFromCivil(year + 1, 1, 1) : DaysFromCivil(year, month + 1, 1);
    if(days >= next_month)
        return false;
    out_seconds = days * 86400.0 + hour * 3600.0 + minute * 60.0 + second + fraction;
    return true;
}

void LoadImages(const string& sequence_path, vector<string>& image_filenames,
                vector<double>& timestamps, bool kitti)
{
    ifstream times_file(sequence_path + "/times.txt");
    if(!times_file)
        throw runtime_error("Failed to open times.txt under: " + sequence_path);

    string line;
    size_t line_number = 0;
    while(getline(times_file, line))
    {
        ++line_number;
        double timestamp = 0.0;
        bool valid;
        if(kitti)
        {
            istringstream row(line);
            string extra;
            valid = (row >> timestamp) && !(row >> extra);
        }
        else
            valid = ParseTimestamp(line, timestamp);

        // The image name is the row index. Skipping a bad row shifts every later frame.
        if(!valid || !std::isfinite(timestamp) || (!timestamps.empty() && timestamp <= timestamps.back()))
            throw runtime_error(sequence_path + "/times.txt:" + to_string(line_number) +
                                ": expected a finite, strictly increasing timestamp");
        timestamps.push_back(timestamp);
    }
    if(timestamps.empty() || times_file.bad())
        throw runtime_error("Empty or unreadable times.txt under: " + sequence_path);

    const string prefix = sequence_path + (kitti ? "/image_2/" : "/image_0/");
    const string suffix = kitti ? ".png" : ".jpg";
    image_filenames.resize(timestamps.size());
    for(size_t i = 0; i < timestamps.size(); ++i)
    {
        stringstream ss;
        ss << setfill('0') << setw(6) << i;
        image_filenames[i] = prefix + ss.str() + suffix;
        if(kitti && !FileExists(image_filenames[i]))
            throw runtime_error("Missing " + image_filenames[i] + ". Restore the complete sequence with --full.");
    }

    if(kitti)
    {
        vector<cv::String> all_pngs;
        cv::glob(prefix + "*.png", all_pngs);
        if(all_pngs.size() != timestamps.size())
            throw runtime_error("KITTI image_2 and times.txt counts differ. Restore with --full.");
    }
    else
    {
        const double t0 = timestamps.front();
        for(double& timestamp : timestamps)
            timestamp -= t0;
    }
}

// The restored left color camera is rectified. Its intrinsics are the
// top-left 3x3 of P2. The fourth column is not a monocular translation prior.
cv::Matx34d ReadKittiP2(const string& path)
{
    ifstream file(path);
    if(!file)
        throw runtime_error("Cannot open " + path + ". Supply the KITTI odometry calibration files.");
    string line;
    while(getline(file, line))
    {
        istringstream row(line);
        string key;
        if(!(row >> key) || key != "P2:")
            continue;
        cv::Matx34d P;
        for(double& value : P.val)
            if(!(row >> value) || !std::isfinite(value))
                throw runtime_error("Invalid P2 in " + path);
        string extra;
        if(row >> extra || P(0,0) <= 0 || P(1,1) <= 0 ||
           P(0,1) != 0 || P(1,0) != 0 || P(2,0) != 0 || P(2,1) != 0 || P(2,2) != 1)
            throw runtime_error("Expected a rectified KITTI P2 in " + path);
        return P;
    }
    throw runtime_error("Missing P2 in " + path);
}

// System and Tracking both read settings by filename. Keep the resolved
// settings with this run, leaving the user's private YAML and input untouched.
string PrepareKittiSettings(const string& sequence, const string& output_root,
                            const vector<string>& images, string& run_dir)
{
    const auto p = ReadKittiP2(sequence + "/calib.txt");
    const cv::Mat first = cv::imread(images.front(), cv::IMREAD_UNCHANGED);
    if(first.type() != CV_8UC3 || first.empty())
        throw runtime_error("Expected a KITTI color PNG at " + images.front());

    const string tags = sequence + "/tags_local.csv";
    if(!ifstream(tags))
        throw runtime_error("Cannot open " + tags + ". Use the directory created by restore.py --full.");
    const string root = ORB_TAG_SLAM_ROOT;
    const string vocabulary = root + "/Vocabulary/ORBvoc.txt";
    if(!FileExists(vocabulary))
        throw runtime_error("Missing " + vocabulary + ". Extract Vocabulary/ORBvoc.txt.tar.gz first.");
    const string preset = root + "/Examples/Monocular/mono_tag_kitti.yaml.in";
    ifstream defaults(preset);
    if(!defaults)
        throw runtime_error("Cannot open " + preset);

    run_dir = CreateRunDirectory(output_root);
    const string path = run_dir + "/settings.yaml";
    ofstream out(path);
    out << defaults.rdbuf() << '\n' << fixed << setprecision(12)
        << "Camera1.fx: " << p(0,0) << '\n'
        << "Camera1.fy: " << p(1,1) << '\n'
        << "Camera1.cx: " << p(0,2) << '\n'
        << "Camera1.cy: " << p(1,2) << '\n'
        << "Camera.width: " << first.cols << '\n'
        << "Camera.height: " << first.rows << '\n'
        << "Paths.Vocabulary: " << quoted(vocabulary) << '\n'
        << "Paths.Sequence: " << quoted(sequence) << '\n'
        << "Paths.TagInfoCsv: " << quoted(tags) << '\n'
        << "Paths.Output: " << quoted(output_root) << '\n'
        << "Paths.EndFrame: " << images.size() << '\n'
        << "Tag.Sim3Window.AuditDirectory: " << quoted(run_dir + "/audit") << '\n';
    out.close();
    if(!out)
        throw runtime_error("Cannot write " + path);
    return path;
}

#if defined(__APPLE__)
struct ViewerThreadArgs
{
    ORB_SLAM3::System* slam = nullptr;
    const vector<string>* image_filenames = nullptr;
    const vector<double>* timestamps = nullptr;
    vector<float>* track_times = nullptr;
    bool* load_ok = nullptr;
    bool use_viewer = true;
    PlaybackControl playback;
};

void* RunSequenceThread(void* raw_args)
{
    ViewerThreadArgs* args = static_cast<ViewerThreadArgs*>(raw_args);
    const int n_images = static_cast<int>(args->image_filenames->size());
    const float image_scale = args->slam->GetImageScale();

    cv::Mat image;
    for(int i = 0; i < n_images; ++i)
    {
        image = cv::imread((*args->image_filenames)[i], cv::IMREAD_UNCHANGED);
        const double tframe = (*args->timestamps)[i];
        if(image.empty())
        {
            std::cerr << "Failed to load image at: " << (*args->image_filenames)[i] << std::endl;
            *args->load_ok = false;
            args->slam->Shutdown();
            return nullptr;
        }

        if(image_scale != 1.f)
        {
            const int width = image.cols * image_scale;
            const int height = image.rows * image_scale;
            cv::resize(image, image, cv::Size(width, height));
        }

        const auto t1 = std::chrono::steady_clock::now();
        args->slam->TrackMonocular(image, tframe, vector<ORB_SLAM3::IMU::Point>(), (*args->image_filenames)[i]);
        const auto t2 = std::chrono::steady_clock::now();
        const double tracked = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
        (*args->track_times)[i] = tracked;

        double T = 0.0;
        if(i < n_images - 1)
            T = (*args->timestamps)[i + 1] - tframe;
        else if(i > 0)
            T = tframe - (*args->timestamps)[i - 1];

        const double sleep_s = args->playback.SleepSeconds(T, tracked);
        if(args->use_viewer && sleep_s > 0.0)
            usleep(static_cast<useconds_t>(sleep_s * 1e6));
    }

    args->slam->Shutdown();
    return nullptr;
}
#endif
}

int main(int argc, char** argv) try
{
    string settings_path = kSettingsPath;
    string voc_override;
    string run_output_dir;
    vector<string> image_filenames;
    vector<double> timestamps;
    const bool prepare_kitti = argc > 1 && string(argv[1]) == "--kitti";
    const bool help = argc == 2 && string(argv[1]) == "--help";
    if(help || (prepare_kitti && (argc < 3 || argc > 4)))
    {
        cout << "Usage: mono_tag [settings.yaml] | mono_tag vocabulary settings.yaml\n"
             << "       mono_tag --kitti <restored-sequence> [output-root]\n"
             << "Use restore.py --full to prepare image_2, times.txt, calib.txt and tags_local.csv.\n";
        return help ? 0 : 1;
    }
    if(prepare_kitti)
    {
        try
        {
            const string sequence = argv[2];
            const string output = argc == 4 ? argv[3] : "OUT";
            if(sequence.empty() || output.empty())
                throw runtime_error("Specify nonempty KITTI sequence and output paths.");
            LoadImages(sequence, image_filenames, timestamps, true);
            settings_path = PrepareKittiSettings(sequence, output, image_filenames, run_output_dir);
        }
        catch(const exception& e)
        {
            cerr << e.what() << endl;
            return 1;
        }
    }
    else if(argc == 2)
    {
        settings_path = argv[1];
    }
    else if(argc >= 3)
    {
        voc_override = argv[1];
        settings_path = argv[2];
    }

    cv::FileStorage fs(settings_path, cv::FileStorage::READ);
    if(!fs.isOpened())
    {
        cerr << "Failed to open settings file: " << settings_path << endl;
        return 1;
    }

    string vocabulary_path = static_cast<string>(fs["Paths.Vocabulary"]);
    string sequence_path = static_cast<string>(fs["Paths.Sequence"]);
    string output_path = static_cast<string>(fs["Paths.Output"]);
    if(!voc_override.empty())
        vocabulary_path = voc_override;

    int start_frame = -1;
    int end_frame = -1;
    if(!fs["Paths.StartFrame"].empty())
        start_frame = static_cast<int>(fs["Paths.StartFrame"]);
    if(!fs["Paths.EndFrame"].empty())
        end_frame = static_cast<int>(fs["Paths.EndFrame"]);

    bool use_viewer = true;
    if(!fs["Viewer.Enable"].empty())
        use_viewer = static_cast<int>(fs["Viewer.Enable"]) != 0;

    PlaybackControl playback;
    if(!fs["Playback.Realtime"].empty())
        playback.realtime = static_cast<int>(fs["Playback.Realtime"]) != 0;
    if(!fs["Playback.Speed"].empty())
        playback.speed = fs["Playback.Speed"].real();
    if(playback.speed <= 1e-6)
        playback.speed = 1.0;

    const bool kitti = static_cast<string>(fs["Dataset.Format"]) == "kitti";
    const bool trial_record=!fs["Trial.Record.Enable"].empty() &&
                            static_cast<int>(fs["Trial.Record.Enable"])!=0;
    fs.release();

    if(vocabulary_path.empty() || sequence_path.empty() || output_path.empty())
    {
        cerr << "Paths.Vocabulary, Paths.Sequence, and Paths.Output must be set in " << settings_path << endl;
        return 1;
    }

    const auto trial_started = std::chrono::steady_clock::now();
    std::ofstream trial_frames;
    try
    {
        if(run_output_dir.empty())
        {
            run_output_dir = CreateRunDirectory(output_path);
            settings_path = PreparePrivateSettings(settings_path, run_output_dir, vocabulary_path);
        }
        const string audit_dir = run_output_dir + "/audit";
        cv::FileStorage resolved(settings_path, cv::FileStorage::READ);
        if(!resolved.isOpened() ||
           static_cast<string>(resolved["Paths.Vocabulary"]) != vocabulary_path ||
           static_cast<string>(resolved["Tag.Sim3Window.AuditDirectory"]) != audit_dir)
            throw runtime_error("Invalid per-run settings: " + settings_path);
        if(!EnsureDir(audit_dir) || access(audit_dir.c_str(), W_OK | X_OK) != 0)
            throw runtime_error("Cannot prepare the tag audit directory: " + audit_dir);
    }
    catch(const exception& e)
    {
        cerr << e.what() << endl;
        return 1;
    }
    if(trial_record) {
        trial_frames.open(run_output_dir+"/frame_status.csv");
        if(!trial_frames) throw std::runtime_error("Cannot open trial frame record");
        trial_frames << "input_index,timestamp,state,pose_valid,surveyed_world,inliers,track_s,wall_s,x,y,z,qx,qy,qz,qw\n";
    }
    const string console_log_path = run_output_dir + "/mono_tag.log";
    ofstream console_log(console_log_path.c_str(), ios::out | ios::trunc);
    if(!console_log.is_open())
    {
        cerr << "Failed to open console log file: " << console_log_path << endl;
        return 1;
    }

    ScopedStreamTee cout_tee(cout, console_log.rdbuf());
    ScopedStreamTee cerr_tee(cerr, console_log.rdbuf());

    cout << "mono_tag settings path: " << settings_path << endl;
    cout << "mono_tag vocabulary path: " << vocabulary_path << endl;
    cout << "mono_tag Viewer.Enable: " << (use_viewer ? 1 : 0) << endl;
    cout << "mono_tag Playback.Realtime: " << (playback.realtime ? 1 : 0) << endl;
    cout << "mono_tag Playback.Speed: " << playback.speed << endl;

    try
    {
        if(!prepare_kitti)
            LoadImages(sequence_path, image_filenames, timestamps, kitti);
    }
    catch(const exception& e)
    {
        cerr << e.what() << endl;
        return 1;
    }

    const int total_images = static_cast<int>(image_filenames.size());
    if(total_images == 0)
    {
        cerr << "No images found in sequence path: " << sequence_path << endl;
        return 1;
    }

    int first = start_frame;
    int last = end_frame;
    if(first > 0) first -= 1;
    if(last > 0) last -= 1;
    if(first < 0) first = 0;
    if(last < 0 || last >= total_images) last = total_images - 1;
    if(first > last)
    {
        cerr << "Invalid StartFrame/EndFrame range: " << first << " > " << last << endl;
        return 1;
    }

    if(first != 0 || last != total_images - 1)
    {
        vector<string> sliced_names(image_filenames.begin() + first, image_filenames.begin() + last + 1);
        vector<double> sliced_times(timestamps.begin() + first, timestamps.begin() + last + 1);
        image_filenames.swap(sliced_names);
        timestamps.swap(sliced_times);
    }

    const int n_images = static_cast<int>(image_filenames.size());
    cout << "[MonoTagRunConfig] execute=1"
         << " settings_path=" << settings_path
         << " configured_start_frame=" << start_frame
         << " configured_end_frame=" << end_frame
         << " total_images=" << total_images
         << " slice_first_index=" << first
         << " slice_last_index=" << last
         << " images_in_sequence=" << n_images
         << " viewer_enable=" << (use_viewer ? 1 : 0)
         << " playback_realtime=" << (playback.realtime ? 1 : 0)
         << " playback_speed=" << playback.speed
         << std::endl;

    ORB_SLAM3::System SLAM(vocabulary_path, settings_path, ORB_SLAM3::System::MONOCULAR, use_viewer);
    vector<float> track_times(n_images, 0.0f);
    bool load_ok = true;

    cout << endl << "-------" << endl;
    cout << "Start processing sequence ..." << endl;
    cout << "Images in the sequence: " << n_images << endl << endl;

#if defined(__APPLE__)
    if(use_viewer)
    {
        ViewerThreadArgs args;
        args.slam = &SLAM;
        args.image_filenames = &image_filenames;
        args.timestamps = &timestamps;
        args.track_times = &track_times;
        args.load_ok = &load_ok;
        args.use_viewer = use_viewer;
        args.playback = playback;

        pthread_t tracking_thread;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 64 * 1024 * 1024);
        pthread_create(&tracking_thread, &attr, RunSequenceThread, &args);
        pthread_attr_destroy(&attr);

        SLAM.RunViewer();
        pthread_join(tracking_thread, nullptr);
    }
    else
#endif
    {
        const float image_scale = SLAM.GetImageScale();
        cv::Mat image;
        for(int i = 0; i < n_images; ++i)
        {
            image = cv::imread(image_filenames[i], cv::IMREAD_UNCHANGED);
            const double tframe = timestamps[i];
            if(image.empty())
            {
                cerr << "Failed to load image at: " << image_filenames[i] << endl;
                load_ok = false;
                break;
            }

            if(image_scale != 1.f)
            {
                const int width = image.cols * image_scale;
                const int height = image.rows * image_scale;
                cv::resize(image, image, cv::Size(width, height));
            }

            const auto t1 = std::chrono::steady_clock::now();
            SLAM.TrackMonocular(image, tframe, vector<ORB_SLAM3::IMU::Point>(), image_filenames[i]);
            const auto t2 = std::chrono::steady_clock::now();
            const double tracked = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
            track_times[i] = tracked;
            if(trial_record) {
                bool valid=false,world=false; int inliers=0;
                const auto pose=SLAM.GetTrialOnlinePose(valid,world,inliers);
                const auto c=pose.translation(); const auto q=pose.unit_quaternion();
                const double elapsed=std::chrono::duration<double>(t2-trial_started).count();
                trial_frames << std::setprecision(17) << i << ',' << tframe << ','
                    << SLAM.GetTrackingState() << ',' << valid << ',' << world << ',' << inliers
                    << ',' << tracked << ',' << elapsed << ',' << c.x() << ',' << c.y() << ',' << c.z()
                    << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
                if(i%25==0) trial_frames.flush();
            }

            double T = 0.0;
            if(i < n_images - 1)
                T = timestamps[i + 1] - tframe;
            else if(i > 0)
                T = tframe - timestamps[i - 1];

            const double sleep_s = playback.SleepSeconds(T, tracked);
            if(sleep_s > 0.0)
                usleep(static_cast<useconds_t>(sleep_s * 1e6));
        }

        SLAM.Shutdown();
    }

    if(!load_ok)
        return 1;

    sort(track_times.begin(), track_times.end());
    float total_time = 0.0f;
    for(float value : track_times)
        total_time += value;

    cout << "-------" << endl << endl;
    cout << "median tracking time: " << track_times[n_images / 2] << endl;
    cout << "mean tracking time: " << total_time / n_images << endl;

    const string full_traj_tum = run_output_dir + "/FullTrajectory.txt";
    const string full_traj_euroc = run_output_dir + "/FullTrajectoryEuRoC.txt";
    const string keyframe_traj_tum = run_output_dir + "/KeyFrameTrajectory.txt";
    const string keyframe_traj_euroc = run_output_dir + "/KeyFrameTrajectoryEuRoC.txt";
    SLAM.SaveTrajectoryTUM(full_traj_tum);
    SLAM.SaveTrajectoryEuRoC(full_traj_euroc);
    SLAM.SaveKeyFrameTrajectoryTUM(keyframe_traj_tum);
    SLAM.SaveKeyFrameTrajectoryEuRoC(keyframe_traj_euroc);
    for(const auto& path : {full_traj_tum, full_traj_euroc, keyframe_traj_tum, keyframe_traj_euroc})
    {
        struct stat st{};
        if(stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size == 0)
            throw runtime_error("No trajectory written to " + path);
    }
    cout << "Output directory: " << run_output_dir << endl;
    return 0;
}
catch(const std::exception& error)
{
    cerr << "mono_tag: " << error.what() << endl;
    return 1;
}
