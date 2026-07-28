#ifndef PARKOUR_H
#define PARKOUR_H

#include "FSM/FSMState.h"
#include <onnxruntime_cxx_api.h>
#include "common/mathTools.h"
#include <cstring> 
#include <vector>
#include <algorithm>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>
#include <deque>
#include <fstream>

class State_Parkour : public FSMState
{
public:
    State_Parkour(CtrlComponents *ctrlComp);
    void enter() override;
    void run() override;
    void exit() override;
    FSMStateName checkChange() override;

private:
    // --- ONNX Runtime (2个模型) ---
    Ort::Env _env;
    Ort::SessionOptions _session_options;
    std::unique_ptr<Ort::Session> _actor_session;    // actor.onnx
    std::unique_ptr<Ort::Session> _encoder_session;  // 0-depth_encoder.onnx

    // --- 观测相关 ---
    std::vector<float> _observation;    // 896 dims
    std::vector<float> _action;         // 29 dims
    // Per-term observation history (matching sim2sim grouped-by-term ordering)
    std::deque<std::vector<float>> _obs_ang_vel;    // 8帧, 每帧3 dims
    std::deque<std::vector<float>> _obs_gravity;    // 8帧, 每帧3 dims
    std::deque<std::vector<float>> _obs_commands;   // 8帧, 每帧3 dims
    std::deque<std::vector<float>> _obs_joint_pos;  // 8帧, 每帧29 dims
    std::deque<std::vector<float>> _obs_joint_vel;  // 8帧, 每帧29 dims
    std::deque<std::vector<float>> _obs_last_act;   // 8帧, 每帧29 dims
    std::deque<std::vector<float>> _depth_history;   // 30帧深度缓冲, 每帧32x18=576 dims

    float _joint_q[29];
    float _targetPos_rl[29];
    float _last_actions[29];

    // --- 配置常量 (来自 deploy.yaml) ---
    const int _num_obs_per_frame = 96;
    const int _history_length = 30;
    const int _obs_history_length = 8;
    const int _depth_width = 32;
    const int _depth_height = 18;
    const int _depth_encoder_output = 128;
    const int _actor_input_dim = 896;  // 96*8 + 128
    const float clip_observations = 100.0;
    const float clip_actions = 100.0;

    // --- Joint 符号翻转 (关键!) ---
    const float joint_signs[29] = {1,1,-1, 1,1,-1, 1,1,-1, 1,1,1, 1,1,1, 1,1,1,1,1,1, 1,1,1,1,1,1,1,1};
    // --- Parkour PD 增益 (policy order, 与 sim2sim deploy.yaml stiffness/damping 一致) ---
    const double dof_Kps[29] = {40.2, 99.1, 40.2, 99.1, 28.5, 28.5,
                                 40.2, 99.1, 40.2, 99.1, 28.5, 28.5,
                                 40.2, 28.5, 28.5, 14.3, 14.3, 14.3, 14.3, 14.3,
                                 16.8, 16.8, 14.3, 14.3, 14.3, 14.3, 14.3, 16.8, 16.8};
    const double dof_Kds[29] = {2.56, 6.31, 2.56, 6.31, 1.81, 1.81,
                                 2.56, 6.31, 2.56, 6.31, 1.81, 1.81,
                                 2.56, 1.81, 1.81, 0.907, 0.907, 0.907, 0.907, 0.907,
                                 1.07, 1.07, 0.907, 0.907, 0.907, 0.907, 0.907, 1.07, 1.07};

    // --- 默认关节位置 (policy order, 与 sim2sim deploy.yaml 一致) ---
    const float _default_dof_pos[29] = {
        0.2, 0.2, 0.0, 0.2, -0.2, 0.0, 0.0, 0.0, 0.0,
        0.6, 0.6, -0.312, -0.312, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.669, 0.669, -0.363, -0.363, 0.0, 0.0};

    // --- Per-joint action scale (来自 sim2sim deploy.yaml) ---
    const float _action_scale[29] = {
        0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.548,
        0.439, 0.439, 0.548, 0.548, 0.439, 0.439, 0.351, 0.351, 0.0745,
        0.0745, 0.548, 0.548, 0.0745, 0.0745, 0.351, 0.351, 0.439, 0.439,
        0.439, 0.439};

    // --- Joint 映射: policy index -> SDK motor index (与 sim2sim joint_ids_map 一致) ---
    const int dof_mapping[29] = {15, 22, 14, 16, 23, 13, 17, 24, 12, 18, 25,
                                  0, 6, 19, 26, 1, 7, 20, 27, 2, 8, 21, 28,
                                  3, 9, 4, 10, 5, 11};

    // --- 速度指令 ---
    Vec3 _vCmdBody;
    double _dYawCmd;
    Vec2 _vxLim, _vyLim, _wyawLim;
    float dead_zone = 0.1;

    // --- 安全检查 ---
    float _anchor_terminate_thresh = 1.0;  // bad_orientation 阈值 (rad)
    bool _terminate_flag = false;
    bool _first_run = true;
    const std::vector<float> _gravity_vec = std::vector<float>({0.0f, 0.0f, -1.0f});

    // --- 深度相机 ---
    std::vector<float> _latest_depth_image;  // 32x18 = 576
    uint64_t _last_depth_sequence = 0;

    // --- 模型路径 ---
    std::string _actor_model_path;
    std::string _encoder_model_path;

    // --- 日志 ---
    // std::ofstream _log_file;
    // int _log_step = 0;
    std::ofstream _depth_file;  // 深度数据 bin 文件
    bool _depth_log_write_failed = false;

    // --- 私有方法 ---
    void _loadPolicies();
    void _observations_compute();
    void _action_compute();
    void _getUserCmd();
    void _updateDepthBuffer(const std::vector<float>& depth);
    std::vector<float> _encodeDepth();
};

#endif  // PARKOUR_H
