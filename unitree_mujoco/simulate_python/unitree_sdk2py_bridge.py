import time
import mujoco
import numpy as np
import pygame
import sys
import struct


from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher

from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
from unitree_sdk2py.idl.sensor_msgs.msg.dds_.PointField_Constants import FLOAT32_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_
from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__WirelessController_
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC



import config
if config.ROBOT=="g1":
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__IMUState_ as IMUState_default
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default
else:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_ as LowState_default

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_SECONDARY_IMU = "rt/secondary_imu"
TOPIC_HIGHSTATE = "rt/sportmodestate"
TOPIC_WIRELESS_CONTROLLER = "rt/wirelesscontroller"
TOPIC_CAMERA_RAW = "rt/camera/depth"
TOPIC_CAMERA_PROCESSED = "rt/camera/processed_depth_cloud"


MOTOR_SENSOR_NUM = 3
NUM_MOTOR_IDL_GO = 20
NUM_MOTOR_IDL_HG = 35

class UnitreeSdk2Bridge:

    def __init__(self, mj_model, mj_data, lock=None):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self.lock = lock

        self.num_motor = self.mj_model.nu
        self.dim_motor_sensor = MOTOR_SENSOR_NUM * self.num_motor
        self.have_imu_ = False
        self.have_frame_sensor_ = False
        self.dt = self.mj_model.opt.timestep
        self.idl_type = (self.num_motor > NUM_MOTOR_IDL_GO) # 0: unitree_go, 1: unitree_hg

        self.joystick = None
        self._low_cmd = None

        # Check sensor
        for i in range(self.dim_motor_sensor, self.mj_model.nsensor):
            name = mujoco.mj_id2name(
                self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, i
            )
            if name == "imu_quat":
                self.have_imu_ = True
            if name == "frame_pos":
                self.have_frame_sensor_ = True

        sensor_id = mujoco.mj_name2id(self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, "secondary_imu_quat")
        if sensor_id != -1:
            self.secondary_imu_quat_adr = self.mj_model.sensor_adr[sensor_id]

        sensor_id = mujoco.mj_name2id(self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, "secondary_imu_gyro")
        if sensor_id != -1:
            self.secondary_imu_gyro_adr = self.mj_model.sensor_adr[sensor_id]

        sensor_id = mujoco.mj_name2id(self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, "secondary_imu_acc")
        if sensor_id != -1:
            self.secondary_imu_acc_adr = self.mj_model.sensor_adr[sensor_id]

        # Unitree sdk2 message
        self.low_state = LowState_default()
        self.low_state_puber = ChannelPublisher(TOPIC_LOWSTATE, LowState_)
        self.low_state_puber.Init()
        self.lowStateThread = RecurrentThread(
            interval=self.dt, target=self.PublishLowState, name="sim_lowstate"
        )
        self.lowStateThread.Start()

        self.high_state = unitree_go_msg_dds__SportModeState_()
        self.high_state_puber = ChannelPublisher(TOPIC_HIGHSTATE, SportModeState_)
        self.high_state_puber.Init()
        self.HighStateThread = RecurrentThread(
            interval=self.dt, target=self.PublishHighState, name="sim_highstate"
        )
        self.HighStateThread.Start()

        self.wireless_controller = unitree_go_msg_dds__WirelessController_()
        self.wireless_controller_puber = ChannelPublisher(
            TOPIC_WIRELESS_CONTROLLER, WirelessController_
        )
        self.wireless_controller_puber.Init()
        self.WirelessControllerThread = RecurrentThread(
            interval=0.01,
            target=self.PublishWirelessController,
            name="sim_wireless_controller",
        )
        self.WirelessControllerThread.Start()

        self.secondary_imu = IMUState_default()
        self.secondary_imu_puber = ChannelPublisher(TOPIC_SECONDARY_IMU, IMUState_)
        self.secondary_imu_puber.Init()
        self.secondaryImuThread = RecurrentThread(
            interval=self.dt, target=self.PublishSecondaryImu, name="sim_secondary_imu"
        )
        self.secondaryImuThread.Start()

        self.low_cmd_suber = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
        self.low_cmd_suber.Init(self.LowCmdHandler, 10)

        # Camera point cloud publishers (raw + processed)
        if config.ENABLE_DEPTH_RENDER:
            self.camera_raw_puber = ChannelPublisher(TOPIC_CAMERA_RAW, PointCloud2_)
            self.camera_raw_puber.Init()
            self.camera_processed_puber = ChannelPublisher(TOPIC_CAMERA_PROCESSED, PointCloud2_)
            self.camera_processed_puber.Init()

        # joystick
        self.key_map = {
            "R1": 0,
            "L1": 1,
            "start": 2,
            "select": 3,
            "R2": 4,
            "L2": 5,
            "F1": 6,
            "F2": 7,
            "A": 8,
            "B": 9,
            "X": 10,
            "Y": 11,
            "up": 12,
            "right": 13,
            "down": 14,
            "left": 15,
        }

    def LowCmdHandler(self, msg: LowCmd_):
        crc = CRC()
        if msg.crc != crc.Crc(msg):
            print("[ERROR] LowCmd CRC Error")
            return
        self._low_cmd = msg


    def PublishCameraData(self, depth_raw: np.ndarray, depth_processed: np.ndarray):
        """Pack raw and processed depth arrays into PointCloud2_ messages and publish."""
        t = time.time()
        stamp = Time_(sec=int(t), nanosec=int((t % 1) * 1e9))
        header = Header_(stamp=stamp, frame_id=config.CAMERA_FRAME_ID)
        field = PointField_(name="z", offset=0, datatype=FLOAT32_, count=1)

        def _make_msg(arr: np.ndarray) -> PointCloud2_:
            flat = arr.flatten().astype(np.float32)
            total = flat.size
            return PointCloud2_(
                header=header,
                height=1,
                width=total,
                fields=[field],
                is_bigendian=False,
                point_step=4,
                row_step=4 * total,
                data=list(flat.tobytes()),
                is_dense=True,
            )

        self.camera_raw_puber.Write(_make_msg(depth_raw))
        self.camera_processed_puber.Write(_make_msg(depth_processed))
        
    def PublishLowState(self):
        if self.mj_data != None:
            if self.lock:
                self.lock.acquire()
            try:
                # 1. Compute ctrl from latest command (synced with state)
                if self._low_cmd is not None:
                    for i in range(self.num_motor):
                        self.mj_data.ctrl[i] = (
                            self._low_cmd.motor_cmd[i].tau
                            + self._low_cmd.motor_cmd[i].kp
                            * (self._low_cmd.motor_cmd[i].q - self.mj_data.sensordata[i])
                            + self._low_cmd.motor_cmd[i].kd
                            * (
                                self._low_cmd.motor_cmd[i].dq
                                - self.mj_data.sensordata[i + self.num_motor]
                            )
                        )

                # 2. Publish state (same sensordata as ctrl computation)
                for i in range(self.num_motor):
                    self.low_state.motor_state[i].q = self.mj_data.sensordata[i]
                    self.low_state.motor_state[i].dq = self.mj_data.sensordata[
                        i + self.num_motor
                    ]
                    self.low_state.motor_state[i].tau_est = self.mj_data.sensordata[
                        i + 2 * self.num_motor
                    ]

                if self.have_imu_:

                    self.low_state.imu_state.quaternion[0] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 0
                    ]
                    self.low_state.imu_state.quaternion[1] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 1
                    ]
                    self.low_state.imu_state.quaternion[2] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 2
                    ]
                    self.low_state.imu_state.quaternion[3] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 3
                    ]

                    self.low_state.imu_state.gyroscope[0] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 4
                    ]
                    self.low_state.imu_state.gyroscope[1] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 5
                    ]
                    self.low_state.imu_state.gyroscope[2] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 6
                    ]

                    self.low_state.imu_state.accelerometer[0] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 7
                    ]
                    self.low_state.imu_state.accelerometer[1] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 8
                    ]
                    self.low_state.imu_state.accelerometer[2] = self.mj_data.sensordata[
                        self.dim_motor_sensor + 9
                    ]
            finally:
                if self.lock:
                    self.lock.release()

            if self.joystick != None:
                pygame.event.get()
                # Buttons
                self.low_state.wireless_remote[2] = int(
                    "".join(
                        [
                            f"{key}"
                            for key in [
                                0,
                                0,
                                int(self.joystick.get_axis(self.axis_id["LT"]) > 0),
                                int(self.joystick.get_axis(self.axis_id["RT"]) > 0),
                                int(self.joystick.get_button(self.button_id["SELECT"])),
                                int(self.joystick.get_button(self.button_id["START"])),
                                int(self.joystick.get_button(self.button_id["LB"])),
                                int(self.joystick.get_button(self.button_id["RB"])),
                            ]
                        ]
                    ),
                    2,
                )
                self.low_state.wireless_remote[3] = int(
                    "".join(
                        [
                            f"{key}"
                            for key in [
                                int(self.joystick.get_hat(0)[0] < 0),  # left
                                int(self.joystick.get_hat(0)[1] < 0),  # down
                                int(self.joystick.get_hat(0)[0] > 0), # right
                                int(self.joystick.get_hat(0)[1] > 0),    # up
                                int(self.joystick.get_button(self.button_id["Y"])),     # Y
                                int(self.joystick.get_button(self.button_id["X"])),     # X
                                int(self.joystick.get_button(self.button_id["B"])),     # B
                                int(self.joystick.get_button(self.button_id["A"])),     # A
                            ]
                        ]
                    ),
                    2,
                )
                # Axes
                sticks = [
                    self.joystick.get_axis(self.axis_id["LX"]),
                    self.joystick.get_axis(self.axis_id["RX"]),
                    -self.joystick.get_axis(self.axis_id["RY"]),
                    -self.joystick.get_axis(self.axis_id["LY"]),
                ]
                packs = list(map(lambda x: struct.pack("f", x), sticks))
                self.low_state.wireless_remote[4:8] = packs[0]
                self.low_state.wireless_remote[8:12] = packs[1]
                self.low_state.wireless_remote[12:16] = packs[2]
                self.low_state.wireless_remote[20:24] = packs[3]
            crc = CRC()
            self.low_state.crc = crc.Crc(self.low_state)
            self.low_state_puber.Write(self.low_state)

    def PublishSecondaryImu(self):
        if self.mj_data != None:
            if self.have_imu_:
                self.secondary_imu.quaternion[0] = self.mj_data.sensordata[
                    self.secondary_imu_quat_adr + 0
                ]
                self.secondary_imu.quaternion[1] = self.mj_data.sensordata[
                    self.secondary_imu_quat_adr + 1
                ]
                self.secondary_imu.quaternion[2] = self.mj_data.sensordata[
                    self.secondary_imu_quat_adr + 2
                ]
                self.secondary_imu.quaternion[3] = self.mj_data.sensordata[
                    self.secondary_imu_quat_adr + 3
                ]
                
                self.secondary_imu.gyroscope[0] = self.mj_data.sensordata[
                    self.secondary_imu_gyro_adr + 0
                ]
                self.secondary_imu.gyroscope[1] = self.mj_data.sensordata[
                    self.secondary_imu_gyro_adr + 1
                ]
                self.secondary_imu.gyroscope[2] = self.mj_data.sensordata[
                    self.secondary_imu_gyro_adr + 2
                ]

                self.secondary_imu.accelerometer[0] = self.mj_data.sensordata[
                    self.secondary_imu_acc_adr + 0
                ]
                self.secondary_imu.accelerometer[1] = self.mj_data.sensordata[
                    self.secondary_imu_acc_adr + 1
                ]
                self.secondary_imu.accelerometer[2] = self.mj_data.sensordata[
                    self.secondary_imu_acc_adr + 2
                ]

            self.secondary_imu_puber.Write(self.secondary_imu)
            
    def PublishHighState(self):

        if self.mj_data != None:
            self.high_state.position[0] = self.mj_data.sensordata[
                self.dim_motor_sensor + 10
            ]
            self.high_state.position[1] = self.mj_data.sensordata[
                self.dim_motor_sensor + 11
            ]
            self.high_state.position[2] = self.mj_data.sensordata[
                self.dim_motor_sensor + 12
            ]

            self.high_state.velocity[0] = self.mj_data.sensordata[
                self.dim_motor_sensor + 13
            ]
            self.high_state.velocity[1] = self.mj_data.sensordata[
                self.dim_motor_sensor + 14
            ]
            self.high_state.velocity[2] = self.mj_data.sensordata[
                self.dim_motor_sensor + 15
            ]

        self.high_state_puber.Write(self.high_state)

    def PublishWirelessController(self):
        if self.joystick != None:
            pygame.event.get()
            key_state = [0] * 16
            key_state[self.key_map["R1"]] = self.joystick.get_button(
                self.button_id["RB"]
            )
            key_state[self.key_map["L1"]] = self.joystick.get_button(
                self.button_id["LB"]
            )
            key_state[self.key_map["start"]] = self.joystick.get_button(
                self.button_id["START"]
            )
            key_state[self.key_map["select"]] = self.joystick.get_button(
                self.button_id["SELECT"]
            )
            key_state[self.key_map["R2"]] = (
                self.joystick.get_axis(self.axis_id["RT"]) > 0
            )
            key_state[self.key_map["L2"]] = (
                self.joystick.get_axis(self.axis_id["LT"]) > 0
            )
            key_state[self.key_map["F1"]] = 0
            key_state[self.key_map["F2"]] = 0
            key_state[self.key_map["A"]] = self.joystick.get_button(self.button_id["A"])
            key_state[self.key_map["B"]] = self.joystick.get_button(self.button_id["B"])
            key_state[self.key_map["X"]] = self.joystick.get_button(self.button_id["X"])
            key_state[self.key_map["Y"]] = self.joystick.get_button(self.button_id["Y"])
            key_state[self.key_map["up"]] = self.joystick.get_hat(0)[1] > 0
            key_state[self.key_map["right"]] = self.joystick.get_hat(0)[0] > 0
            key_state[self.key_map["down"]] = self.joystick.get_hat(0)[1] < 0
            key_state[self.key_map["left"]] = self.joystick.get_hat(0)[0] < 0

            key_value = 0
            for i in range(16):
                key_value += key_state[i] << i

            self.wireless_controller.keys = key_value
            self.wireless_controller.lx = self.joystick.get_axis(self.axis_id["LX"])
            self.wireless_controller.ly = -self.joystick.get_axis(self.axis_id["LY"])
            self.wireless_controller.rx = self.joystick.get_axis(self.axis_id["RX"])
            self.wireless_controller.ry = -self.joystick.get_axis(self.axis_id["RY"])

            self.wireless_controller_puber.Write(self.wireless_controller)

    def SetupJoystick(self, device_id=0, js_type="xbox"):
        pygame.init()
        pygame.joystick.init()
        joystick_count = pygame.joystick.get_count()
        if joystick_count > 0:
            self.joystick = pygame.joystick.Joystick(device_id)
            self.joystick.init()
        else:
            print("No gamepad detected.")
            sys.exit()

        if js_type == "xbox":
            self.axis_id = {
                "LX": 0,  # Left stick axis x
                "LY": 1,  # Left stick axis y
                "RX": 3,  # Right stick axis x
                "RY": 4,  # Right stick axis y
                "LT": 2,  # Left trigger
                "RT": 5,  # Right trigger
                "DX": 6,  # Directional pad x
                "DY": 7,  # Directional pad y
            }

            self.button_id = {
                "X": 2,
                "Y": 3,
                "B": 1,
                "A": 0,
                "LB": 4,
                "RB": 5,
                "SELECT": 6,
                "START": 7,
            }

        elif js_type == "switch":
            self.axis_id = {
                "LX": 0,  # Left stick axis x
                "LY": 1,  # Left stick axis y
                "RX": 2,  # Right stick axis x
                "RY": 3,  # Right stick axis y
                "LT": 5,  # Left trigger
                "RT": 4,  # Right trigger
                "DX": 6,  # Directional pad x
                "DY": 7,  # Directional pad y
            }

            self.button_id = {
                "X": 3,
                "Y": 4,
                "B": 1,
                "A": 0,
                "LB": 6,
                "RB": 7,
                "SELECT": 10,
                "START": 11,
            }
        else:
            print("Unsupported gamepad. ")

    def PrintSceneInformation(self):
        print(" ")

        print("<<------------- Link ------------->> ")
        for i in range(self.mj_model.nbody):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_BODY, i)
            if name:
                print("link_index:", i, ", name:", name)
        print(" ")

        print("<<------------- Joint ------------->> ")
        for i in range(self.mj_model.njnt):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_JOINT, i)
            if name:
                print("joint_index:", i, ", name:", name)
        print(" ")

        print("<<------------- Actuator ------------->>")
        for i in range(self.mj_model.nu):
            name = mujoco.mj_id2name(
                self.mj_model, mujoco._enums.mjtObj.mjOBJ_ACTUATOR, i
            )
            if name:
                print("actuator_index:", i, ", name:", name)
        print(" ")

        print("<<------------- Sensor ------------->>")
        index = 0
        for i in range(self.mj_model.nsensor):
            name = mujoco.mj_id2name(
                self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, i
            )
            if name:
                print(
                    "sensor_index:",
                    index,
                    ", name:",
                    name,
                    ", dim:",
                    self.mj_model.sensor_dim[i],
                )
            index = index + self.mj_model.sensor_dim[i]
        print(" ")


class ElasticBand:

    def __init__(self):
        self.stiffness = 200
        self.damping = 100
        self.point = np.array([0, 0, 3])
        self.length = 0
        self.enable = True

    def Advance(self, x, dx):
        """
        Args:
          δx: desired position - current position
          dx: current velocity
        """
        δx = self.point - x
        distance = np.linalg.norm(δx)
        direction = δx / distance
        v = np.dot(dx, direction)
        f = (self.stiffness * (distance - self.length) - self.damping * v) * direction
        return f

    def MujuocoKeyCallback(self, key):
        glfw = mujoco.glfw.glfw
        if key == glfw.KEY_7:
            self.length -= 0.1
        if key == glfw.KEY_8:
            self.length += 0.1
        if key == glfw.KEY_9:
            self.enable = not self.enable
