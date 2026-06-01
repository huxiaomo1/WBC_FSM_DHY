#ifndef CTRLCOMPONENTS_H
#define CTRLCOMPONENTS_H

#include "message/LowlevelCmd.h"
#include "message/LowlevelState.h"
#include "interface/IOInterface.h"
#include "interface/CmdPanel.h"
#include <string>
#include <iostream>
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
    std::mutex depth_mutex;

    // RealSense camera (owned by main, started/stopped by Parkour state)
    RealSense *realsense = nullptr;

    void sendRecv(){
        ioInter->sendRecv(lowCmd, lowState);
    }



};

#endif  // CTRLCOMPONENTS_H