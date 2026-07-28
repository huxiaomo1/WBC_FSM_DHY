#ifdef HAS_REALSENSE2
#include "FSM/realsense.h"
#include "control/CtrlComponents.h"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <cstring>
#include <opencv2/opencv.hpp>

RealSense::RealSense(CtrlComponents *ctrlComp)
    : _ctrlComp(ctrlComp), _cfg(Config{}) {}

RealSense::RealSense(CtrlComponents *ctrlComp, const Config &cfg)
    : _ctrlComp(ctrlComp), _cfg(cfg) {}

RealSense::~RealSense()
{
    stop();
}

bool RealSense::start()
{
    if (_running.load()) return true;

    // A finished std::thread remains joinable until it is joined. Replacing a
    // joinable thread object calls std::terminate(), so always reap a stale
    // worker before starting a new camera session.
    if (_thread.joinable()) {
        _thread.join();
    }

    _running.store(true);
    try {
        _thread = std::thread(&RealSense::_run, this);
    } catch (const std::system_error &e) {
        _running.store(false);
        std::cerr << "[RealSense] Failed to create worker thread: "
                  << e.what() << std::endl;
        return false;
    }
    return true;
}

void RealSense::stop()
{
    _running.store(false);
    if (_thread.joinable()) {
        _thread.join();
    }
}

void RealSense::_run()
{
    try {
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_DEPTH,
                      _cfg.raw_width, _cfg.raw_height,
                      RS2_FORMAT_Z16, _cfg.fps);

    rs2::pipeline_profile profile;
    try {
        profile = pipe.start(cfg);
        _depth_scale = profile.get_device().first<rs2::depth_sensor>().get_depth_scale();
        std::cout << "[RealSense] Started: "
                  << _cfg.raw_width << "x" << _cfg.raw_height
                  << "@" << _cfg.fps << "Hz"
                  << ", depth_scale=" << _depth_scale
                  << ", output=" << _cfg.out_width << "x" << _cfg.out_height
                  << ", clip=[" << _cfg.depth_clip_near << ", " << _cfg.depth_clip_far << "]"
                  << ", output_range=[" << _cfg.output_min << ", " << _cfg.output_max << "]"
                  << ", gaussian=(" << _cfg.gaussian_kernel << ", " << _cfg.gaussian_sigma << ")"
                  << std::endl;
    } catch (const rs2::error &e) {
        std::cerr << "[RealSense] Failed to start pipeline: " << e.what() << std::endl;
        _running.store(false);
        return;
    }

    // Discard first frames (auto-exposure / white balance settling)
    for (int i = 0; i < 10 && _running.load(); ++i) {
        pipe.wait_for_frames();
    }

    int raw_h = _cfg.raw_height;
    int raw_w = _cfg.raw_width;
    int out_h = _cfg.out_height;
    int out_w = _cfg.out_width;

    // Pre-compute normalize range
    float depth_range_inv = 1.0f / (_cfg.depth_clip_far - _cfg.depth_clip_near);
    float out_range_scale = _cfg.output_max - _cfg.output_min;

    // Kernel must be odd
    int ksize = _cfg.gaussian_kernel;
    if (ksize % 2 == 0) ksize += 1;

    while (_running.load()) {
        rs2::frameset frames;
        try {
            frames = pipe.wait_for_frames(2000);
        } catch (const rs2::error &e) {
            std::cerr << "[RealSense] Frame error: " << e.what() << std::endl;
            continue;
        }

        rs2::depth_frame depth = frames.get_depth_frame();
        if (!depth) continue;

        // 1. Z16 → float meters (cv::Mat wrapping libRealSense buffer, no copy)
        cv::Mat raw_meters(raw_h, raw_w, CV_32FC1);
        const auto *z16 = reinterpret_cast<const uint16_t*>(depth.get_data());
        for (int i = 0; i < raw_h; ++i) {
            float *row = raw_meters.ptr<float>(i);
            const uint16_t *src = z16 + i * raw_w;
            for (int j = 0; j < raw_w; ++j) {
                row[j] = src[j] * _depth_scale;
            }
        }

        // 2. Resize: nearest-neighbor (matching cv2.INTER_NEAREST)
        cv::Mat resized;
        cv::resize(raw_meters, resized, cv::Size(out_w, out_h), 0, 0, cv::INTER_NEAREST);

        // 3. Inpaint near-field holes (< 0.2m), matching parkour_agent.py L288-289
        cv::Mat near_mask;
        cv::compare(resized, 0.2f, near_mask, cv::CMP_LT);  // uint8, 255 where depth < 0.2
        cv::inpaint(resized, near_mask, resized, 3, cv::INPAINT_NS);

        // 4. Gaussian blur (matching parkour_agent.py L298-300)
        cv::GaussianBlur(resized, resized, cv::Size(ksize, ksize), _cfg.gaussian_sigma);

        // 5. Clip & normalize (matching parkour_agent.py L303-306)
        std::vector<float> out(OUT_SIZE);
        for (int i = 0; i < out_h; ++i) {
            const float *row = resized.ptr<float>(i);
            float *out_row = out.data() + i * out_w;
            for (int j = 0; j < out_w; ++j) {
                float v = row[j];
                if (v < _cfg.depth_clip_near) v = _cfg.depth_clip_near;
                else if (v > _cfg.depth_clip_far) v = _cfg.depth_clip_far;
                v = (v - _cfg.depth_clip_near) * depth_range_inv;
                out_row[j] = v * out_range_scale + _cfg.output_min;
            }
        }

        // 6. Write to shared buffer
        {
            std::lock_guard<std::mutex> lock(_ctrlComp->depth_mutex);
            _ctrlComp->depth_image = std::move(out);
            _ctrlComp->depth_source_timestamp_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch())
                    .count();
            ++_ctrlComp->depth_sequence;
        }
    }

    pipe.stop();
    std::cout << "[RealSense] Pipeline stopped." << std::endl;
    } catch (const rs2::error &e) {
        std::cerr << "[RealSense] Pipeline error: " << e.what() << std::endl;
    } catch (const cv::Exception &e) {
        std::cerr << "[RealSense] Depth processing error: "
                  << e.what() << std::endl;
    } catch (const std::exception &e) {
        std::cerr << "[RealSense] Worker error: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "[RealSense] Worker stopped because of an unknown error."
                  << std::endl;
    }
    _running.store(false);
}
#endif
