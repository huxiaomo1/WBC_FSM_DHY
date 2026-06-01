#ifndef IOSDK_H
#define IOSDK_H

#include "interface/IOInterface.h"
#include <string>
#include "common/gamepad.hpp"
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include <unitree/idl/hg/IMUState_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>

struct CtrlComponents;

static const std::string HG_CMD_TOPIC = "rt/lowcmd";
static const std::string HG_IMU_TORSO = "rt/secondary_imu";
static const std::string HG_STATE_TOPIC = "rt/lowstate";

using namespace unitree::common;
using namespace unitree::robot;
using namespace unitree_hg::msg::dds_;

const int G1_NUM_MOTOR = 29;
enum class Mode {
  PR = 0,  // Series Control for Ptich/Roll Joints
  AB = 1   // Parallel Control for A/B Joints
};

class IOSDK : public IOInterface
{
private:
    ChannelPublisherPtr<LowCmd_> lowcmd_publisher_;
    ChannelSubscriberPtr<LowState_> lowstate_subscriber_;
    ChannelSubscriberPtr<sensor_msgs::msg::dds_::PointCloud2_> depth_subscriber_;
    ChannelSubscriberPtr<unitree_hg::msg::dds_::IMUState_> torso_imu_subscriber_;
    LowlevelCmd _lowCmd;
    LowlevelState _lowState;
    REMOTE_DATA_RX rx_;
    Gamepad gamepad_;
    uint8_t mode_machine_;
    int counter_;
    std::shared_ptr<unitree::robot::b2::MotionSwitcherClient> msc_;
    bool release_ok_;
    bool low_state_ready_;
    int lowstate_valid_counter_;
    bool start_block_warned_;
    UserCommand userCmd_;
    UserValue userValue_;
    CtrlComponents *_ctrlComp;

    void LowStateHandler(const void *message);
    void DepthHandler(const void *message);
    void TorsoImuHandler(const void *message);
public:
    IOSDK(CtrlComponents *ctrlComp = nullptr);
    ~IOSDK(){}
    void setCtrlComp(CtrlComponents *ctrlComp) { _ctrlComp = ctrlComp; }
    void sendRecv(const LowlevelCmd *cmd, LowlevelState *state);
};






#endif //IOSDK_H