#ifndef REALSENSE_H
#define REALSENSE_H

#include <librealsense2/rs.hpp>
#include <vector>
#include <thread>
#include <atomic>

struct CtrlComponents;

class RealSense {
public:
    struct Config {
        int raw_width  = 480;
        int raw_height = 270;
        int fps        = 60;
        int out_width  = 32;
        int out_height = 18;
        float depth_clip_near = 0.0f;
        float depth_clip_far  = 2.5f;
        float output_min      = 0.0f;
        float output_max      = 1.0f;
        int   gaussian_kernel = 3;
        float gaussian_sigma  = 0.5f;
    };

    RealSense(CtrlComponents *ctrlComp);
    RealSense(CtrlComponents *ctrlComp, const Config &cfg);
    ~RealSense();

    bool start();
    void stop();
    bool isRunning() const { return _running.load(); }

private:
    void _run();

    CtrlComponents *_ctrlComp;
    Config _cfg;

    std::atomic<bool> _running{false};
    std::thread _thread;

    float _depth_scale = 0.001f;

    static constexpr int OUT_SIZE = 576;  // 32 * 18
};

#endif
