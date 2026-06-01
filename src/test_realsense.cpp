#include "FSM/realsense.h"
#include "control/CtrlComponents.h"
#include <opencv2/opencv.hpp>
#include <fstream>
#include <chrono>
#include <csignal>
#include <thread>
#include <iostream>
#include <sys/stat.h>

volatile sig_atomic_t g_running = 1;

void sigHandler(int)
{
    g_running = 0;
    std::cout << "\n[Test] Caught signal, shutting down..." << std::endl;
}

int main()
{
    signal(SIGINT, sigHandler);

    CtrlComponents ctrlComp(nullptr);

    RealSense::Config cfg;
    cfg.raw_width  = 480;
    cfg.raw_height = 270;
    cfg.fps        = 60;
    cfg.out_width  = 32;
    cfg.out_height = 18;
    cfg.depth_clip_near = 0.0f;
    cfg.depth_clip_far  = 2.5f;

    RealSense rs(&ctrlComp, cfg);
    rs.start();

    if (!rs.isRunning()) {
        std::cerr << "[Test] RealSense failed to start." << std::endl;
        return 1;
    }

    std::ofstream file("depth_data.bin", std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        std::cerr << "[Test] Cannot open output file." << std::endl;
        rs.stop();
        return 1;
    }

    int32_t w = cfg.out_width;
    int32_t h = cfg.out_height;
    file.write(reinterpret_cast<const char*>(&w), sizeof(w));
    file.write(reinterpret_cast<const char*>(&h), sizeof(h));

    std::cout << "[Test] Saving " << w << "x" << h
              << " depth frames to depth_data.bin ..." << std::endl;

    std::vector<float> last_saved;
    int frame_count = 0;

    // 创建显示窗口
    cv::namedWindow("Depth Stream", cv::WINDOW_AUTOSIZE);

    while (g_running) {
        bool has_new = false;
        std::vector<float> frame_copy;

        {
            std::lock_guard<std::mutex> lock(ctrlComp.depth_mutex);
            if (!ctrlComp.depth_image.empty() && ctrlComp.depth_image != last_saved) {
                frame_copy = ctrlComp.depth_image;
                has_new = true;
            }
        }

        if (has_new) {
            auto now = std::chrono::system_clock::now();
            double ts = std::chrono::duration<double>(
                now.time_since_epoch()).count();

            file.write(reinterpret_cast<const char*>(&ts), sizeof(ts));
            file.write(reinterpret_cast<const char*>(frame_copy.data()),
                       frame_copy.size() * sizeof(float));

            // 将深度数据转换为可视化图像
            cv::Mat depth_img(h, w, CV_32FC1, frame_copy.data());
            cv::Mat display_img;

            // 归一化到 0-255 并转换为 8 位
            double min_val, max_val;
            cv::minMaxLoc(depth_img, &min_val, &max_val);
            depth_img.convertTo(display_img, CV_8UC1, 255.0 / (max_val - min_val),
                               -255.0 * min_val / (max_val - min_val));

            // 应用颜色映射使其更直观
            cv::Mat color_img;
            cv::applyColorMap(display_img, color_img, cv::COLORMAP_JET);

            // 放大显示（原始只有 32x18）
            cv::Mat resized;
            cv::resize(color_img, resized, cv::Size(320, 180), 0, 0, cv::INTER_NEAREST);

            // 显示图像
            cv::imshow("Depth Stream", resized);

            // 按 'q' 退出
            if (cv::waitKey(1) == 'q') {
                g_running = 0;
            }

            last_saved = std::move(frame_copy);
            ++frame_count;
            std::cout << "\r[Test] Frames processed: " << frame_count << std::flush;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }

    cv::destroyAllWindows();

    rs.stop();
    file.close();

    std::cout << "\n[Test] Done. Saved " << frame_count
              << " frames to depth_data.bin" << std::endl;
    return 0;
}
