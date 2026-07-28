#include "interface/IOSDK.h"
#include "control/CtrlComponents.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdio.h>
#include <iostream>
#include <string>
#include <thread>
#include <unitree/idl/ros2/PointCloud2_.hpp>

namespace
{
constexpr std::size_t kDepthWidth = 32;
constexpr std::size_t kDepthHeight = 18;
constexpr std::size_t kDepthElementCount = kDepthWidth * kDepthHeight;
constexpr int64_t kDepthWarningIntervalNs = 2'000'000'000LL;

void WarnInvalidDepthMessage(const std::string &reason)
{
    static std::atomic<int64_t> last_warning_ns{0};
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
    int64_t previous = last_warning_ns.load(std::memory_order_relaxed);
    if (now_ns - previous < kDepthWarningIntervalNs) {
        return;
    }
    if (last_warning_ns.compare_exchange_strong(
            previous, now_ns, std::memory_order_relaxed)) {
        std::cerr << "[IOSDK] Rejected invalid depth frame: " << reason << std::endl;
    }
}
}  // namespace

uint32_t crc32_core(uint32_t *ptr, uint32_t len)
{
    unsigned int xbit = 0;
    unsigned int data = 0;
    unsigned int CRC32 = 0xFFFFFFFF;
    const unsigned int dwPolynomial = 0x04c11db7;

    for (unsigned int i = 0; i < len; i++)
    {
        xbit = 1 << 31;
        data = ptr[i];
        for (unsigned int bits = 0; bits < 32; bits++)
        {
            if (CRC32 & 0x80000000)
            {
                CRC32 <<= 1;
                CRC32 ^= dwPolynomial;
            }
            else
            {
                CRC32 <<= 1;
            }

            if (data & xbit)
                CRC32 ^= dwPolynomial;
            xbit >>= 1;
        }
    }

    return CRC32;
}

IOSDK::IOSDK(CtrlComponents *ctrlComp)
    : _ctrlComp(ctrlComp)
{
    // ChannelFactory::Instance()->Init(0, "eth0"); // eth0 for real robot
    ChannelFactory::Instance()->Init(1, "lo"); // lo for simulation

    // Release existing motion service to avoid control conflicts on real robot.
    msc_ = std::make_shared<unitree::robot::b2::MotionSwitcherClient>();
    msc_->SetTimeout(5.0f);
    msc_->Init();
    bool release_ok = false;
    std::string form;
    std::string name;
    for (int attempt = 0; attempt < 20; ++attempt)
    {
        int32_t check_ret = msc_->CheckMode(form, name);
        std::cout << "[INFO] CheckMode ret=" << check_ret << " form=" << form << " name=" << name << std::endl;
        if (name.empty())
        {
            release_ok = true;
            break;
        }
        int32_t rel_ret = msc_->ReleaseMode();
        if (rel_ret != 0)
        {
            std::cout << "[WARN] ReleaseMode failed (ret=" << rel_ret << "), retrying..." << std::endl;
        }
        else
        {
            std::cout << "[INFO] ReleaseMode succeeded." << std::endl;
        } 
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if (release_ok)
    {
        std::cout << "Motion control service shutdown successfully." << std::endl;
    }
    else
    {
        std::cout << "[WARN] Motion service may still be active after retries." << std::endl;
    }

    lowcmd_publisher_.reset(new ChannelPublisher<LowCmd_>(HG_CMD_TOPIC));
    lowcmd_publisher_->InitChannel();

    lowstate_subscriber_.reset(new ChannelSubscriber<LowState_>(HG_STATE_TOPIC));
    lowstate_subscriber_->InitChannel(std::bind(&IOSDK::LowStateHandler, this, std::placeholders::_1), 1);

    // Depth camera subscriber (PointCloud2)
    depth_subscriber_.reset(new ChannelSubscriber<sensor_msgs::msg::dds_::PointCloud2_>("rt/camera/processed_depth_cloud"));
    depth_subscriber_->InitChannel(std::bind(&IOSDK::DepthHandler, this, std::placeholders::_1), 1);
    std::cout << "[IOSDK] Subscribed to rt/camera/processed_depth_cloud" << std::endl;

    // Torso IMU subscriber
    torso_imu_subscriber_.reset(new ChannelSubscriber<unitree_hg::msg::dds_::IMUState_>(HG_IMU_TORSO));
    torso_imu_subscriber_->InitChannel(std::bind(&IOSDK::TorsoImuHandler, this, std::placeholders::_1), 1);
    std::cout << "[IOSDK] Subscribed to " << HG_IMU_TORSO << std::endl;

    counter_ = 0;
    userCmd_ = UserCommand::NONE;
    userValue_.setZero();
    mode_machine_ = 5;  // G1 29dof robot type
    release_ok_ = release_ok;
    low_state_ready_ = false;
    lowstate_valid_counter_ = 0;
    start_block_warned_ = false;
}

void IOSDK::sendRecv(const LowlevelCmd *cmd, LowlevelState *state)
{
    // send control cmd
    LowCmd_ dds_low_command;
    dds_low_command.mode_pr() = static_cast<uint8_t>(Mode::PR);
    dds_low_command.mode_machine() = mode_machine_;
    for (size_t i = 0; i < G1_NUM_MOTOR; i++)
    {
        
        dds_low_command.motor_cmd().at(i).mode() = 1; // 1:Enable, 0:Disable
        dds_low_command.motor_cmd().at(i).tau() = cmd->motorCmd[i].tau;
        dds_low_command.motor_cmd().at(i).q() = cmd->motorCmd[i].q;
        dds_low_command.motor_cmd().at(i).dq() = cmd->motorCmd[i].dq;
        dds_low_command.motor_cmd().at(i).kp() = cmd->motorCmd[i].Kp;
        dds_low_command.motor_cmd().at(i).kd() = cmd->motorCmd[i].Kd;
        // std::cout<<"des_q: "<<dds_low_command.motor_cmd().at(i).q()<<std::endl;
    }

    dds_low_command.crc() = crc32_core((uint32_t *)&dds_low_command, (sizeof(dds_low_command) >> 2) - 1);
    bool wrt = lowcmd_publisher_->Write(dds_low_command);

    for (int i = 0; i < G1_NUM_MOTOR; i++)
    {
        state->motorState[i].q = _lowState.motorState[i].q;
        state->motorState[i].dq = _lowState.motorState[i].dq;
    }
    for (int i = 0; i < 3; i++)
    {
        state->imu.quaternion[i] = _lowState.imu.quaternion[i];
        state->imu.accelerometer[i] = _lowState.imu.accelerometer[i];
        state->imu.gyroscope[i] = _lowState.imu.gyroscope[i];
    }
    state->imu.quaternion[3] = _lowState.imu.quaternion[3];

    for (int i = 0; i < 3; i++)
    {
        state->sec_imu.quaternion[i] = _lowState.sec_imu.quaternion[i];
        state->sec_imu.accelerometer[i] = _lowState.sec_imu.accelerometer[i];
        state->sec_imu.gyroscope[i] = _lowState.sec_imu.gyroscope[i];
    }
    state->sec_imu.quaternion[3] = _lowState.sec_imu.quaternion[3];

    state->userCmd = userCmd_;
    state->userValue = userValue_;
}

void IOSDK::LowStateHandler(const void *message)
{
    LowState_ low_state = *(const LowState_ *)message;
    if (low_state.crc() != crc32_core((uint32_t *)&low_state, (sizeof(LowState_) >> 2) - 1))
    {
        std::cout << "[ERROR] CRC Error" << std::endl;
        return;
    }

    // get motor state
    for (int i = 0; i < G1_NUM_MOTOR; ++i)
    {
        _lowState.motorState[i].q = low_state.motor_state()[i].q();
        _lowState.motorState[i].dq = low_state.motor_state()[i].dq();
    }
    
    // get imu state
    _lowState.imu.gyroscope[0] = low_state.imu_state().gyroscope()[0];
    _lowState.imu.gyroscope[1] = low_state.imu_state().gyroscope()[1];
    _lowState.imu.gyroscope[2] = low_state.imu_state().gyroscope()[2];

    _lowState.imu.quaternion[0] = low_state.imu_state().quaternion()[0];
    _lowState.imu.quaternion[1] = low_state.imu_state().quaternion()[1];
    _lowState.imu.quaternion[2] = low_state.imu_state().quaternion()[2];
    _lowState.imu.quaternion[3] = low_state.imu_state().quaternion()[3];

    _lowState.imu.accelerometer[0] = low_state.imu_state().accelerometer()[0];
    _lowState.imu.accelerometer[1] = low_state.imu_state().accelerometer()[1];
    _lowState.imu.accelerometer[2] = low_state.imu_state().accelerometer()[2];

    // update gamepad
    memcpy(rx_.buff, &low_state.wireless_remote()[0], 40);
    gamepad_.update(rx_.RF_RX);

    // update mode machine
    if (mode_machine_ != low_state.mode_machine())
    {
        if (mode_machine_ == 0)
            std::cout << "G1 type: " << unsigned(low_state.mode_machine()) << std::endl;
        mode_machine_ = low_state.mode_machine();
    }

    if(gamepad_.start.pressed)
    {
        userCmd_ = UserCommand::START;          
    }
    if(gamepad_.select.pressed)
    {
        userCmd_ = UserCommand::SELECT; 
    }

    if(gamepad_.R2.pressed)
    {
        userCmd_ = UserCommand::R2;
    }
    if (gamepad_.L2.pressed)
    {
        userCmd_ = UserCommand::L2;
    }
    if(gamepad_.R1.pressed)
    {
        userCmd_ = UserCommand::R1;
    }
    if (gamepad_.R2.pressed && gamepad_.A.pressed)
    {
        userCmd_ = UserCommand::R2_A;
    }
    if (gamepad_.L2.pressed && gamepad_.B.pressed)
    {
        userCmd_ = UserCommand::L2_B;
    }
    if (gamepad_.R1.pressed && gamepad_.up.pressed)
    {
        userCmd_ = UserCommand::R1_UP;
    }
    if (gamepad_.R1.pressed && gamepad_.left.pressed)
    {
        userCmd_ = UserCommand::R1_LEFT;
    }
    if (gamepad_.R1.pressed && gamepad_.right.pressed)
    {
        userCmd_ = UserCommand::R1_RIGHT;
    }
    if (gamepad_.R2.pressed && gamepad_.up.pressed)
    {
        userCmd_ = UserCommand::R2_UP;
    }
    if (gamepad_.R2.pressed && gamepad_.down.pressed)
    {
        userCmd_ = UserCommand::R2_DOWN;
    }
    if (gamepad_.R2.pressed && gamepad_.B.pressed)
    {
        userCmd_ = UserCommand::R2_B;
    }

    userValue_.lx = -gamepad_.lx;
    userValue_.ly = gamepad_.ly;
    userValue_.rx = -gamepad_.rx;
    userValue_.ry = gamepad_.ry;
}

void IOSDK::DepthHandler(const void *message)
{
    if (!_ctrlComp || !message) return;

    const auto &msg = *static_cast<const sensor_msgs::msg::dds_::PointCloud2_ *>(message);
    const std::size_t width = msg.width();
    const std::size_t height = msg.height();

    if (width == 0 || height == 0 ||
        width > std::numeric_limits<std::size_t>::max() / height ||
        width * height != kDepthElementCount) {
        WarnInvalidDepthMessage(
            "expected 576 samples (logical 32x18), got " +
            std::to_string(width) + "x" + std::to_string(height));
        return;
    }
    if (msg.is_bigendian()) {
        WarnInvalidDepthMessage("big-endian PointCloud2 is not supported");
        return;
    }

    const sensor_msgs::msg::dds_::PointField_ *depth_field = nullptr;
    for (const auto &field : msg.fields()) {
        if (field.name() == "z") {
            depth_field = &field;
            break;
        }
    }
    if (!depth_field ||
        depth_field->datatype() !=
            sensor_msgs::msg::dds_::PointField_Constants::FLOAT32_ ||
        depth_field->count() != 1) {
        WarnInvalidDepthMessage("missing scalar FLOAT32 field 'z'");
        return;
    }

    constexpr std::size_t float_bytes = sizeof(float);
    const std::size_t point_step = msg.point_step();
    const std::size_t row_step = msg.row_step();
    const std::size_t field_offset = depth_field->offset();
    if (point_step == 0 || field_offset > point_step ||
        point_step - field_offset < float_bytes) {
        WarnInvalidDepthMessage("field 'z' exceeds point_step");
        return;
    }
    if (width > std::numeric_limits<std::size_t>::max() / point_step ||
        row_step < width * point_step) {
        WarnInvalidDepthMessage("row_step is smaller than a complete row");
        return;
    }
    if (height > std::numeric_limits<std::size_t>::max() / row_step ||
        msg.data().size() < height * row_step) {
        WarnInvalidDepthMessage("PointCloud2 data buffer is truncated");
        return;
    }

    std::vector<float> depth;
    depth.reserve(kDepthElementCount);
    for (std::size_t row = 0; row < height; ++row) {
        const std::size_t row_offset = row * row_step;
        for (std::size_t col = 0; col < width; ++col) {
            float value = 0.0f;
            const std::size_t byte_offset =
                row_offset + col * point_step + field_offset;
            std::memcpy(&value, msg.data().data() + byte_offset, float_bytes);
            if (!std::isfinite(value) || value < -1.0e-4f || value > 1.0001f) {
                WarnInvalidDepthMessage(
                    "depth values must be finite and normalized to [0, 1]");
                return;
            }
            depth.push_back(std::clamp(value, 0.0f, 1.0f));
        }
    }

    const auto &stamp = msg.header().stamp();
    if (stamp.nanosec() >= 1'000'000'000U) {
        WarnInvalidDepthMessage("source timestamp has invalid nanoseconds");
        return;
    }
    const int64_t source_timestamp_ns =
        static_cast<int64_t>(stamp.sec()) * 1'000'000'000LL +
        static_cast<int64_t>(stamp.nanosec());

    {
        std::lock_guard<std::mutex> lock(_ctrlComp->depth_mutex);
        _ctrlComp->depth_image = std::move(depth);
        _ctrlComp->depth_source_timestamp_ns = source_timestamp_ns;
        ++_ctrlComp->depth_sequence;
    }
}

void IOSDK::TorsoImuHandler(const void *message)
{
    const auto &msg = *static_cast<const unitree_hg::msg::dds_::IMUState_ *>(message);

    _lowState.sec_imu.gyroscope[0] = msg.gyroscope()[0];
    _lowState.sec_imu.gyroscope[1] = msg.gyroscope()[1];
    _lowState.sec_imu.gyroscope[2] = msg.gyroscope()[2];

    _lowState.sec_imu.quaternion[0] = msg.quaternion()[0];
    _lowState.sec_imu.quaternion[1] = msg.quaternion()[1];
    _lowState.sec_imu.quaternion[2] = msg.quaternion()[2];
    _lowState.sec_imu.quaternion[3] = msg.quaternion()[3];

    _lowState.sec_imu.accelerometer[0] = msg.accelerometer()[0];
    _lowState.sec_imu.accelerometer[1] = msg.accelerometer()[1];
    _lowState.sec_imu.accelerometer[2] = msg.accelerometer()[2];
}
