#ifndef CTRLCOMPONENTS_H
#define CTRLCOMPONENTS_H

#include "message/LowlevelCmd.h"
#include "message/LowlevelState.h"
#include "interface/IOInterface.h"
#include "interface/CmdPanel.h"
#include <string>
#include <iostream>
#include <cstdint>
#include <vector>
#include <mutex>

class RealSense;

struct CtrlComponents{
public:
    CtrlComponents(IOInterface *ioInter):ioInter(ioInter){
        lowCmd = new LowlevelCmd();
        lowState = new LowlevelState();
        exitFlag = false;
    }
    ~CtrlComponents(){
        delete lowCmd;
        delete lowState;
        delete ioInter;
    }
    LowlevelCmd *lowCmd;
    LowlevelState *lowState;
    IOInterface *ioInter;

    double dt;
    bool *running;
    bool exitFlag;
    CtrlPlatform ctrlPlatform;

    // Depth image buffer (32x18 = 576 floats per frame)
    std::vector<float> depth_image;
    // Monotonically increasing generation and producer timestamp for depth_image.
    // These fields are protected by depth_mutex together with depth_image.
    uint64_t depth_sequence = 0;
    int64_t depth_source_timestamp_ns = 0;
    std::mutex depth_mutex;

    // RealSense camera (owned by main, started/stopped by Parkour state)
    RealSense *realsense = nullptr;

    void sendRecv(){
        ioInter->sendRecv(lowCmd, lowState);
    }



};

#endif  // CTRLCOMPONENTS_H
