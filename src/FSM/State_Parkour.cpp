
#include <iostream>
#include "FSM/State_Parkour.h"
#ifdef HAS_REALSENSE2
#include "FSM/realsense.h"
#endif

#include <fstream>
#include <algorithm>
#include <nlohmann/json.hpp>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <ctime>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>

using json = nlohmann::json;

State_Parkour::State_Parkour(CtrlComponents *ctrlComp)
    : FSMState(ctrlComp, FSMStateName::PARKOUR, "parkour")
{
    std::string config_path = std::string(PROJECT_ROOT_DIR) + "/config/parkour.json";
    std::ifstream config_file(config_path);
    if (!config_file.is_open()) {
        std::cerr << "[ERROR] Failed to open config file: " << config_path << std::endl;
        throw std::runtime_error("Cannot open config file");
    }
    try
    {
        json config = json::parse(config_file);
        std::string base_path = std::string(PROJECT_ROOT_DIR) + "/";
        _actor_model_path = base_path + config["actor_model_path"].get<std::string>();
        _encoder_model_path = base_path + config["encoder_model_path"].get<std::string>();
        _anchor_terminate_thresh = config["safe_projgravity_threshold"].get<float>();
        this->_vxLim << config["vx_limit_min"].get<float>(), config["vx_limit_max"].get<float>();
        this->_vyLim << config["vy_limit_min"].get<float>(), config["vy_limit_max"].get<float>();
        this->_wyawLim << config["wyaw_limit_min"].get<float>(), config["wyaw_limit_max"].get<float>();
        std::cout << "[Config Parkour] Actor model path: " << _actor_model_path << std::endl;
        std::cout << "[Config Parkour] Encoder model path: " << _encoder_model_path << std::endl;
    }
    catch(const std::exception& e)
    {
        std::cerr << "[ERROR] Failed to parse config file: " << e.what() << std::endl;
        throw;
    }

    _action = std::vector<float>(29, 0.0f);
    _last_actions[0] = 0;

    _loadPolicies();
}

void State_Parkour::_loadPolicies()
{
    _session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Actor model: input=[1,896], output=[1,29]
    _actor_session = std::make_unique<Ort::Session>(_env, _actor_model_path.c_str(), _session_options);

    // Depth encoder: input=[1,8,18,32], output=[1,128]
    _encoder_session = std::make_unique<Ort::Session>(_env, _encoder_model_path.c_str(), _session_options);

    std::cout << "[Parkour] Models loaded successfully." << std::endl;
}

// ---------------------------------------------------------------------------
// Observation computation: 896 dims = 96 * 8 history + 128 depth encoding
// Per-frame order: base_ang_vel(3), projected_gravity(3), commands(3),
//                  joint_pos_rel(29), joint_vel(29), last_action(29)
// ---------------------------------------------------------------------------
void State_Parkour::_observations_compute()
{
    // 1. Projected gravity (body frame)
    std::vector<float> base_quat = {
        static_cast<float>(_lowState->sec_imu.quaternion[0]),  // w
        static_cast<float>(_lowState->sec_imu.quaternion[1]),  // x
        static_cast<float>(_lowState->sec_imu.quaternion[2]),  // y
        static_cast<float>(_lowState->sec_imu.quaternion[3])}; // z
    std::vector<float> projected_gravity = QuatRotateInverse(base_quat, _gravity_vec);

    // Safety check
    float projected_gravity_error = std::abs(projected_gravity[2] - (-1.0f));
    if (projected_gravity_error > _anchor_terminate_thresh) {
        _terminate_flag = true;
        std::cout << "[Warning Parkour] Large projected gravity error: " << projected_gravity_error << std::endl;
    }

    // 2. Velocity commands (direct joystick mapping, no deadband)
    _getUserCmd();
    std::vector<float> obs_commands = {
        static_cast<float>(_vCmdBody(0)),
        static_cast<float>(_vCmdBody(1)),
        static_cast<float>(_dYawCmd)};

    // 3. Joint positions relative to default (policy order, with dof_mapping + joint_signs)
    //    Reference: CameraArticulation::update() applies joint_ids_map AND joint_signs
    std::vector<float> joint_pos_rel(29);
    for (int i = 0; i < 29; ++i) {
        joint_pos_rel[i] = _lowState->motorState[dof_mapping[i]].q * joint_signs[i]
                           - _default_dof_pos[i];
    }

    // 4. Joint velocities (policy order, with dof_mapping + joint_signs)
    std::vector<float> joint_vel(29);
    for (int i = 0; i < 29; ++i) {
        joint_vel[i] = _lowState->motorState[dof_mapping[i]].dq * joint_signs[i];
    }

    // 5. Base angular velocity
    std::vector<float> base_ang_vel = {
        static_cast<float>(_lowState->sec_imu.gyroscope[0]),
        static_cast<float>(_lowState->sec_imu.gyroscope[1]),
        static_cast<float>(_lowState->sec_imu.gyroscope[2])};

    // 6. Apply scaling (from deploy.yaml)
    //    ang_vel: 0.25, projected_gravity: 1.0, commands: 1.0
    //    joint_pos_rel: 1.0, joint_vel: 0.05, last_action: 1.0
    for (int i = 0; i < 3; ++i) base_ang_vel[i] *= 0.25f;
    for (int i = 0; i < 29; ++i) joint_vel[i] *= 0.05f;

    // 7. Store per-term observations (matching sim2sim grouped-by-term ordering)
    //    Each term stored independently; sim2sim get() concatenates all history per term
    auto push_and_cap = [](std::deque<std::vector<float>>& buf,
                           const std::vector<float>& data, int max_size) {
        buf.push_back(data);
        if (static_cast<int>(buf.size()) > max_size) buf.pop_front();
    };

    push_and_cap(_obs_ang_vel,  base_ang_vel,       _obs_history_length);
    push_and_cap(_obs_gravity,  projected_gravity,   _obs_history_length);
    push_and_cap(_obs_commands, obs_commands,         _obs_history_length);
    push_and_cap(_obs_joint_pos, joint_pos_rel,      _obs_history_length);
    push_and_cap(_obs_joint_vel, joint_vel,           _obs_history_length);
    push_and_cap(_obs_last_act, std::vector<float>(_last_actions, _last_actions + 29),
                 _obs_history_length);
}

// ---------------------------------------------------------------------------
// Depth image encoding: 32x18x8 -> 128
// Uses subsampled circular buffer matching reference project strategy:
//   history_skip_frames=5, real_downsample_factor=3,
//   distance_to_image_plane_noised=37
//   -> frames=8, start_idx=-22
//   -> indices: [-22, -19, -16, -13, -10, -7, -4, -1]
// ---------------------------------------------------------------------------
std::vector<float> State_Parkour::_encodeDepth()
{
    int depth_per_frame = _depth_width * _depth_height;  // 576
    int num_output_frames = 8;
    int buffer_size = static_cast<int>(_depth_history.size());

    // Subsampling parameters (from reference project)
    int history_skip_frames = 5;
    int real_downsample_factor = 3;
    int distance_to_image_plane_noised = 37;
    int frames = (distance_to_image_plane_noised - 1) / history_skip_frames + 1;  // = 8
    int start_idx = -1 - real_downsample_factor * (frames - 1);  // = -22

    // Generate linspace indices from start_idx to -1 (inclusive), frames entries
    // e.g. [-22, -19, -16, -13, -10, -7, -4, -1]
    std::vector<float> depth_input(num_output_frames * depth_per_frame, 0.0f);
    for (int i = 0; i < num_output_frames; ++i) {
        // linspace: start_idx + i * step, where step = (-1 - start_idx) / (frames - 1)
        int idx = start_idx + i * real_downsample_factor;  // = -22 + i*3

        // Convert negative index to positive (relative to end of deque)
        int src_idx = buffer_size + idx;
        if (src_idx >= 0 && src_idx < buffer_size) {
            const auto &frame = _depth_history[src_idx];
            int copy_len = std::min(static_cast<int>(frame.size()), depth_per_frame);
            std::copy(frame.begin(), frame.begin() + copy_len,
                      depth_input.begin() + i * depth_per_frame);
        }
        // else: frame not yet available, leave zeros (padding)
    }

    // Run encoder: input shape [1, 8, 18, 32]
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::vector<int64_t> enc_input_shape = {1, 8, _depth_height, _depth_width};

    std::vector<const char*> enc_input_names = {"input"};
    std::vector<const char*> enc_output_names = {"output"};

    auto enc_input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, depth_input.data(), depth_input.size(),
        enc_input_shape.data(), enc_input_shape.size());

    auto enc_output_tensors = _encoder_session->Run(
        Ort::RunOptions{nullptr},
        enc_input_names.data(), &enc_input_tensor, 1,
        enc_output_names.data(), 1);

    float* enc_out = enc_output_tensors[0].GetTensorMutableData<float>();
    int enc_out_size = static_cast<int>(enc_output_tensors[0].GetTensorTypeAndShapeInfo().GetShape()[1]);

    return std::vector<float>(enc_out, enc_out + enc_out_size);
}

// ---------------------------------------------------------------------------
// Action computation: 896 -> 29
// ---------------------------------------------------------------------------
void State_Parkour::_action_compute()
{
    // 1. Concatenate per-term history -> 768 (grouped-by-term, matching sim2sim)
    //    Order: [ang_vel×8帧(24), gravity×8帧(24), commands×8帧(24),
    //            joint_pos×8帧(232), joint_vel×8帧(232), last_act×8帧(232)]
    std::vector<float> history_flat;
    history_flat.reserve(768);

    // Helper: concatenate all history entries for one term, pad with zeros
    auto concat_term = [&](const std::deque<std::vector<float>>& buf, int term_dim) {
        int frames_available = static_cast<int>(buf.size());
        for (int h = 0; h < _obs_history_length; ++h) {
            if (h < frames_available) {
                const auto &frame = buf[h];
                history_flat.insert(history_flat.end(), frame.begin(), frame.end());
            } else {
                history_flat.insert(history_flat.end(), term_dim, 0.0f);
            }
        }
    };

    concat_term(_obs_ang_vel,  3);
    concat_term(_obs_gravity,  3);
    concat_term(_obs_commands, 3);
    concat_term(_obs_joint_pos, 29);
    concat_term(_obs_joint_vel, 29);
    concat_term(_obs_last_act, 29);

    // 2. Encode depth -> 128
    std::vector<float> depth_encoded = _encodeDepth();

    // 3. Concatenate: 768 + 128 = 896
    std::vector<float> actor_input;
    actor_input.reserve(_actor_input_dim);
    actor_input.insert(actor_input.end(), history_flat.begin(), history_flat.end());
    actor_input.insert(actor_input.end(), depth_encoded.begin(), depth_encoded.end());

    // 4. Run actor inference
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::vector<int64_t> actor_input_shape = {1, _actor_input_dim};

    std::vector<const char*> actor_input_names = {"input"};
    std::vector<const char*> actor_output_names = {"output"};

    auto actor_input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, actor_input.data(), actor_input.size(),
        actor_input_shape.data(), actor_input_shape.size());

    auto actor_output_tensors = _actor_session->Run(
        Ort::RunOptions{nullptr},
        actor_input_names.data(), &actor_input_tensor, 1,
        actor_output_names.data(), 1);

    float* raw_actions = actor_output_tensors[0].GetTensorMutableData<float>();

    // 5. Process actions: clip -> scale -> offset (match sim2sim JointPositionAction)
    for (int i = 0; i < 29; ++i) {
        float action_val = raw_actions[i];
        action_val = std::max(-clip_actions, std::min(action_val, clip_actions));
        _action[i] = action_val;

        // processed = raw * scale + offset (policy order, before sign flip)
        _joint_q[i] = action_val * _action_scale[i] + _default_dof_pos[i];
    }

    // Log network output
    // if (_log_file.is_open()) {
    //     _log_file << _log_step++;
    //     for (int i = 0; i < 29; ++i) _log_file << "," << _action[i];
    //     for (int i = 0; i < 29; ++i) _log_file << "," << _joint_q[i];
    //     _log_file << "," << _lowState->sec_imu.gyroscope[0]
    //               << "," << _lowState->sec_imu.gyroscope[1]
    //               << "," << _lowState->sec_imu.gyroscope[2];
    //     _log_file << "," << _lowState->sec_imu.quaternion[0]
    //               << "," << _lowState->sec_imu.quaternion[1]
    //               << "," << _lowState->sec_imu.quaternion[2];
    //     _log_file << "," << _vCmdBody(0)
    //               << "," << _vCmdBody(1)
    //               << "," << _dYawCmd << "\n";
    // }
}

// ---------------------------------------------------------------------------
// Velocity commands: direct joystick mapping (no deadband, no smoothing)
// ---------------------------------------------------------------------------
void State_Parkour::_getUserCmd()
{
    _userValue = _lowState->userValue;

    // Direct clamp like reference project's generated_commands
    _vCmdBody(0) = std::clamp(static_cast<float>(_userValue.ly),
                              static_cast<float>(_vxLim(0)), static_cast<float>(_vxLim(1)));
    _vCmdBody(1) = std::clamp(static_cast<float>(-_userValue.lx),
                              static_cast<float>(_vyLim(0)), static_cast<float>(_vyLim(1)));
    _dYawCmd = std::clamp(static_cast<float>(-_userValue.rx),
                          static_cast<float>(_wyawLim(0)), static_cast<float>(_wyawLim(1)));
}

// ---------------------------------------------------------------------------
// Depth buffer update
// ---------------------------------------------------------------------------
void State_Parkour::_updateDepthBuffer(const std::vector<float>& depth)
{
    // On first frame, fill entire buffer with this frame (matching sim2sim CircularBuffer)
    if (_depth_history.empty()) {
        _depth_history.resize(_history_length, depth);
    } else {
        _depth_history.push_back(depth);
        while (static_cast<int>(_depth_history.size()) > _history_length) {
            _depth_history.pop_front();
        }
    }
}

// ---------------------------------------------------------------------------
// State lifecycle
// ---------------------------------------------------------------------------
void State_Parkour::enter()
{
    _terminate_flag = false;
    _first_run = true;
    // _log_step = 0;
    _depth_history.clear();
    _latest_depth_image.clear();
    _last_depth_sequence = 0;
    _depth_log_write_failed = false;
    if (_depth_file.is_open()) {
        _depth_file.flush();
        _depth_file.close();
    }
    _depth_file.clear();

    // Open log file with timestamp (saved in project root)
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm = *std::localtime(&t);
    char time_str[64];
    std::strftime(time_str, sizeof(time_str), "%Y%m%d_%H%M%S", &tm);
    // std::string log_path = std::string(PROJECT_ROOT_DIR) + "/parkour_log_" + time_str + ".csv";
    // _log_file.open(log_path);
    // _log_file << "step,"
    //           << "raw_a0,raw_a1,raw_a2,raw_a3,raw_a4,raw_a5,raw_a6,raw_a7,raw_a8,"
    //           << "raw_a9,raw_a10,raw_a11,raw_a12,raw_a13,raw_a14,raw_a15,raw_a16,raw_a17,"
    //           << "raw_a18,raw_a19,raw_a20,raw_a21,raw_a22,raw_a23,raw_a24,raw_a25,raw_a26,"
    //           << "raw_a27,raw_a28,"
    //           << "tgt0,tgt1,tgt2,tgt3,tgt4,tgt5,tgt6,tgt7,tgt8,"
    //           << "tgt9,tgt10,tgt11,tgt12,tgt13,tgt14,tgt15,tgt16,tgt17,"
    //           << "tgt18,tgt19,tgt20,tgt21,tgt22,tgt23,tgt24,tgt25,tgt26,"
    //           << "tgt27,tgt28,"
    //           << "gyro_x,gyro_y,gyro_z,grav_x,grav_y,grav_z,"
    //           << "cmd_vx,cmd_vy,cmd_vyaw\n";
    // std::cout << "[Parkour] Logging to " << log_path << std::endl;

    for (int i = 0; i < 29; i++) {
        _lowCmd->motorCmd[i].mode = 10;
        _lowCmd->motorCmd[i].q = _lowState->motorState[i].q;
        _lowCmd->motorCmd[i].dq = 0;
        _lowCmd->motorCmd[i].tau = 0;
        _lowCmd->motorCmd[i].Kp = dof_Kps[i];
        _lowCmd->motorCmd[i].Kd = dof_Kds[i];
        _targetPos_rl[i] = _lowState->motorState[i].q;
        _last_actions[i] = 0;
        _joint_q[i] = 0;
    }
    _action = std::vector<float>(29, 0.0f);

    // Compute current observation values and pre-fill history (matching sim2sim reset())
    // sim2sim fills 8 frames with the current observation value, not zeros

    // Current base_ang_vel (sec_imu gyro, scaled)
    std::vector<float> cur_ang_vel = {
        static_cast<float>(_lowState->sec_imu.gyroscope[0]) * 0.25f,
        static_cast<float>(_lowState->sec_imu.gyroscope[1]) * 0.25f,
        static_cast<float>(_lowState->sec_imu.gyroscope[2]) * 0.25f};

    // Current projected_gravity (sec_imu quaternion)
    std::vector<float> cur_quat = {
        static_cast<float>(_lowState->sec_imu.quaternion[0]),
        static_cast<float>(_lowState->sec_imu.quaternion[1]),
        static_cast<float>(_lowState->sec_imu.quaternion[2]),
        static_cast<float>(_lowState->sec_imu.quaternion[3])};
    std::vector<float> cur_gravity = QuatRotateInverse(cur_quat, _gravity_vec);

    // Current commands (zero at enter)
    std::vector<float> cur_commands = {0.0f, 0.0f, 0.0f};

    // Current joint_pos_rel (with mapping + signs)
    std::vector<float> cur_joint_pos(29);
    for (int i = 0; i < 29; ++i) {
        cur_joint_pos[i] = _lowState->motorState[dof_mapping[i]].q * joint_signs[i]
                           - _default_dof_pos[i];
    }

    // Current joint_vel (with mapping + signs, scaled)
    std::vector<float> cur_joint_vel(29);
    for (int i = 0; i < 29; ++i) {
        cur_joint_vel[i] = _lowState->motorState[dof_mapping[i]].dq * joint_signs[i] * 0.05f;
    }

    // Current last_actions (zero at enter)
    std::vector<float> cur_last_act(29, 0.0f);

    // Pre-fill 8 frames with current values
    _obs_ang_vel.clear();
    _obs_gravity.clear();
    _obs_commands.clear();
    _obs_joint_pos.clear();
    _obs_joint_vel.clear();
    _obs_last_act.clear();
    for (int i = 0; i < _obs_history_length; ++i) {
        _obs_ang_vel.push_back(cur_ang_vel);
        _obs_gravity.push_back(cur_gravity);
        _obs_commands.push_back(cur_commands);
        _obs_joint_pos.push_back(cur_joint_pos);
        _obs_joint_vel.push_back(cur_joint_vel);
        _obs_last_act.push_back(cur_last_act);
    }

    // Start RealSense depth camera
#ifdef HAS_REALSENSE2
    if (_ctrlComp->realsense && !_ctrlComp->realsense->isRunning()) {
        if (!_ctrlComp->realsense->start()) {
            std::cerr << "[Parkour] Failed to launch RealSense camera worker."
                      << std::endl;
        }
    }
#endif

    // Open depth binary log file
    {
        const std::string depth_dir =
            std::string(PROJECT_ROOT_DIR) + "/parkour_depth_log";
        if (mkdir(depth_dir.c_str(), 0755) != 0 && errno != EEXIST) {
            std::cerr << "[Parkour] Failed to create depth log directory '"
                      << depth_dir << "': " << std::strerror(errno) << std::endl;
        }

        auto now = std::chrono::system_clock::now();
        auto t = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
        localtime_r(&t, &tm);
        char time_str[64];
        std::strftime(time_str, sizeof(time_str), "%Y%m%d_%H%M%S", &tm);
        const auto milliseconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch()) %
            1000;
        std::ostringstream depth_path_builder;
        depth_path_builder << depth_dir << "/depth_" << time_str << "_"
                           << std::setfill('0') << std::setw(3)
                           << milliseconds.count() << ".bin";
        const std::string depth_path = depth_path_builder.str();

        _depth_file.open(depth_path, std::ios::binary | std::ios::trunc);
        if (_depth_file.is_open()) {
            int32_t w = _depth_width, h = _depth_height;
            _depth_file.write(reinterpret_cast<const char*>(&w), sizeof(w));
            _depth_file.write(reinterpret_cast<const char*>(&h), sizeof(h));
            if (_depth_file.good()) {
                std::cout << "[Parkour] Depth logging to " << depth_path
                          << std::endl;
            } else {
                _depth_log_write_failed = true;
                std::cerr << "[Parkour] Failed to write depth log header: "
                          << depth_path << std::endl;
            }
        } else {
            std::cerr << "[Parkour] Failed to open depth log file." << std::endl;
        }
    }

    std::cout << "[Parkour] State entered." << std::endl;
}

void State_Parkour::run()
{
    uint64_t depth_sequence = 0;
    int64_t depth_source_timestamp_ns = 0;
    bool has_new_depth = false;

    // Only copy the latest shared snapshot while holding the producer mutex.
    {
        std::lock_guard<std::mutex> lock(_ctrlComp->depth_mutex);
        if (_ctrlComp->depth_sequence != _last_depth_sequence &&
            _ctrlComp->depth_image.size() ==
                static_cast<std::size_t>(_depth_width * _depth_height)) {
            _latest_depth_image = _ctrlComp->depth_image;
            depth_sequence = _ctrlComp->depth_sequence;
            depth_source_timestamp_ns =
                _ctrlComp->depth_source_timestamp_ns;
            has_new_depth = true;
        }
    }

    if (has_new_depth) {
        _last_depth_sequence = depth_sequence;
        _updateDepthBuffer(_latest_depth_image);

        // Keep the existing v1 layout:
        // [int32 width][int32 height] + N * [double timestamp][576 float32].
        if (_depth_file.is_open() && !_depth_log_write_failed) {
            double timestamp_seconds = 0.0;
            if (depth_source_timestamp_ns != 0) {
                timestamp_seconds =
                    static_cast<double>(depth_source_timestamp_ns) * 1.0e-9;
            } else {
                timestamp_seconds = std::chrono::duration<double>(
                                        std::chrono::system_clock::now()
                                            .time_since_epoch())
                                        .count();
            }
            _depth_file.write(
                reinterpret_cast<const char*>(&timestamp_seconds),
                sizeof(timestamp_seconds));
            _depth_file.write(
                reinterpret_cast<const char*>(_latest_depth_image.data()),
                _latest_depth_image.size() * sizeof(float));
            if (!_depth_file.good()) {
                _depth_log_write_failed = true;
                std::cerr << "[Parkour] Depth log write failed; "
                             "further frames will not be written."
                          << std::endl;
            }
        }
    }

    _observations_compute();
    _action_compute();

    // Write motor commands: policy order -> SDK order via dof_mapping + joint_signs
    for (int i = 0; i < 29; i++) {
        int sdk_idx = dof_mapping[i];
        _lowCmd->motorCmd[sdk_idx].mode = 10;
        _lowCmd->motorCmd[sdk_idx].q = _joint_q[i] * joint_signs[i];
        _lowCmd->motorCmd[sdk_idx].dq = 0;
        _lowCmd->motorCmd[sdk_idx].tau = 0;
        // _lowCmd->motorCmd[sdk_idx].Kp = dof_Kps[i];
        // _lowCmd->motorCmd[sdk_idx].Kd = dof_Kds[i];
        _lowCmd->motorCmd[sdk_idx].Kp = dof_Kps[sdk_idx];
        _lowCmd->motorCmd[sdk_idx].Kd = dof_Kds[sdk_idx];
    }

    // Update last actions for next observation
    std::memcpy(_last_actions, _action.data(), sizeof(_last_actions));
}

void State_Parkour::exit()
{
    // Stop RealSense depth camera
#ifdef HAS_REALSENSE2
    if (_ctrlComp->realsense) {
        _ctrlComp->realsense->stop();
        std::cout << "[Parkour] RealSense camera worker stopped." << std::endl;
    }
#endif

    // Close depth binary log file
    if (_depth_file.is_open()) {
        _depth_file.flush();
        const bool flush_ok = _depth_file.good();
        _depth_file.close();
        const bool close_ok = !_depth_file.fail();
        if (flush_ok && close_ok && !_depth_log_write_failed) {
            std::cout << "[Parkour] Depth log file closed." << std::endl;
        } else {
            std::cerr << "[Parkour] Depth log file closed with write errors."
                      << std::endl;
        }
    }
    _depth_file.clear();

    // if (_log_file.is_open()) {
    //     _log_file.close();
    //     std::cout << "[Parkour] Log file closed." << std::endl;
    // }
    std::cout << "[Parkour] State exited." << std::endl;
}

FSMStateName State_Parkour::checkChange()
{
    if (_terminate_flag || _lowState->userCmd == UserCommand::L2_B) {
        return FSMStateName::PASSIVE;
    }
    else if (_lowState->userCmd == UserCommand::SELECT) {
        throw std::runtime_error("exit..");
        return FSMStateName::PASSIVE;
    }
    return FSMStateName::PARKOUR;
}
