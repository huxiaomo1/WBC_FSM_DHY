// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// !!! hack code: make glfw_adapter.window_ public
#define private public
#include "glfw_adapter.h"
#undef private

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>

#include <mujoco/mujoco.h>
#include "simulate.h"
#include "array_safety.h"
#include "unitree_sdk2_bridge.h"
#include "param.h"

// DDS message types for camera point cloud
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/idl/ros2/PointField_.hpp>
#include <unitree/idl/ros2/Header_.hpp>
#include <unitree/idl/ros2/Time_.hpp>

// OpenCV for depth image processing
#include <opencv2/opencv.hpp>

#define MUJOCO_PLUGIN_DIR "mujoco_plugin"
#define NUM_MOTOR_IDL_GO 20

extern "C"
{
#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <sys/errno.h>
#include <unistd.h>
#endif
}

class ElasticBand
{
public:
  ElasticBand(){};
  void Advance(std::vector<double> x, std::vector<double> dx)
  {
    std::vector<double> delta_x = {0.0, 0.0, 0.0};
    delta_x[0] = point_[0] - x[0];
    delta_x[1] = point_[1] - x[1];
    delta_x[2] = point_[2] - x[2];
    double distance = sqrt(delta_x[0] * delta_x[0] + delta_x[1] * delta_x[1] + delta_x[2] * delta_x[2]);

    std::vector<double> direction = {0.0, 0.0, 0.0};
    direction[0] = delta_x[0] / distance;
    direction[1] = delta_x[1] / distance;
    direction[2] = delta_x[2] / distance;

    double v = dx[0] * direction[0] + dx[1] * direction[1] + dx[2] * direction[2];

    f_[0] = (stiffness_ * (distance - length_) - damping_ * v) * direction[0];
    f_[1] = (stiffness_ * (distance - length_) - damping_ * v) * direction[1];
    f_[2] = (stiffness_ * (distance - length_) - damping_ * v) * direction[2];
  }


  double stiffness_ = 200;
  double damping_ = 100;
  // std::vector<double> point_ = {0, 0, 3};
  std::vector<double> point_ = {0.8 ,0, 5};
  double length_ = 0.0;
  bool enable_ = true;
  std::vector<double> f_ = {0, 0, 0};
};
inline ElasticBand elastic_band;


namespace
{
  namespace mj = ::mujoco;
  namespace mju = ::mujoco::sample_util;

  // constants
  const double syncMisalign = 0.1;       // maximum mis-alignment before re-sync (simulation seconds)
  const double simRefreshFraction = 0.7; // fraction of refresh available for simulation
  const int kErrorLength = 1024;         // load error string length

  // model and data
  mjModel *m = nullptr;
  mjData *d = nullptr;

  // control noise variables
  mjtNum *ctrlnoise = nullptr;

  using Seconds = std::chrono::duration<double>;

  struct StairVisibilityDebugState
  {
    const mjModel *model = nullptr;
    int robot_body_id = -1;
    int stair_body_id = -1;
    int target_stair_geom_id = -1;
    double last_front_edge_world_dx = 0.0;
    bool has_last_front_edge_world_dx = false;
  };

  StairVisibilityDebugState stair_visibility_debug;

  void ResetStairVisibilityDebug()
  {
    stair_visibility_debug = StairVisibilityDebugState();
  }

  int FindRobotBodyId(const mjModel *model)
  {
    const char *robot_body_names[] = {"pelvis", "torso_link", "base_link"};
    for (const char *name : robot_body_names)
    {
      int id = mj_name2id(model, mjOBJ_BODY, name);
      if (id >= 0)
      {
        return id;
      }
    }
    return -1;
  }

  bool UpdateStairVisibilityDebugIds()
  {
    if (!m || stair_visibility_debug.model == m)
    {
      return stair_visibility_debug.robot_body_id >= 0 &&
             stair_visibility_debug.target_stair_geom_id >= 0;
    }

    constexpr int kDownFirstStepBoxIndex = 10; // zero-based: XML box #11
    stair_visibility_debug.model = m;
    stair_visibility_debug.robot_body_id = FindRobotBodyId(m);
    stair_visibility_debug.stair_body_id = mj_name2id(m, mjOBJ_BODY, "staircases");
    stair_visibility_debug.target_stair_geom_id = -1;

    if (stair_visibility_debug.stair_body_id >= 0 &&
        m->body_geomnum[stair_visibility_debug.stair_body_id] > kDownFirstStepBoxIndex)
    {
      stair_visibility_debug.target_stair_geom_id =
          m->body_geomadr[stair_visibility_debug.stair_body_id] + kDownFirstStepBoxIndex;
    }

    if (stair_visibility_debug.robot_body_id < 0 ||
        stair_visibility_debug.target_stair_geom_id < 0)
    {
      std::printf(
          "[stair_debug] disabled: robot_body_id=%d stair_body_id=%d target_stair_geom_id=%d\n",
          stair_visibility_debug.robot_body_id,
          stair_visibility_debug.stair_body_id,
          stair_visibility_debug.target_stair_geom_id);
      return false;
    }

    std::printf(
        "[stair_debug] enabled: robot_body=%s target=down_first_step_box_11 target_stair_geom_id=%d min_delta=0.01m heading_threshold=30deg\n",
        mj_id2name(m, mjOBJ_BODY, stair_visibility_debug.robot_body_id),
        stair_visibility_debug.target_stair_geom_id);
    return true;
  }

  void ClearStairDistanceDebugLine(mj::Simulate &sim)
  {
    if (sim.user_scn)
    {
      sim.user_scn->ngeom = 0;
    }
  }

  void UpdateStairDistanceDebugLine(mj::Simulate &sim,
                                    const mjtNum *robot_pos,
                                    mjtNum stair_front_edge_x)
  {
    if (!sim.user_scn)
    {
      return;
    }

    sim.user_scn->ngeom = 0;

    mjvGeom *line = sim.user_scn->geoms + sim.user_scn->ngeom;
    mjtNum zero[3] = {0, 0, 0};
    mjtNum identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    mjv_initGeom(line, mjGEOM_CAPSULE, zero, zero, identity, red);

    mjtNum line_start[3] = {robot_pos[0], robot_pos[1], 0.08};
    mjtNum line_end[3] = {stair_front_edge_x, robot_pos[1], 0.08};
    mjv_connector(line, mjGEOM_CAPSULE, 0.015, line_start, line_end);
    line->rgba[0] = red[0];
    line->rgba[1] = red[1];
    line->rgba[2] = red[2];
    line->rgba[3] = red[3];
    sim.user_scn->ngeom = 1;
  }

  void PrintStairVisibilityDebug(mj::Simulate &sim)
  {
    if (!m || !d || !UpdateStairVisibilityDebugIds())
    {
      return;
    }

    const int robot_body_id = stair_visibility_debug.robot_body_id;
    const int stair_geom_id = stair_visibility_debug.target_stair_geom_id;

    const mjtNum *robot_pos = d->xpos + 3 * robot_body_id;
    const mjtNum *robot_xmat = d->xmat + 9 * robot_body_id;
    const mjtNum robot_heading_x = robot_xmat[0];

    constexpr mjtNum kHeadingAlignedThreshold = 0.8660254037844386; // cos(30 deg)
    if (robot_heading_x < kHeadingAlignedThreshold)
    {
      ClearStairDistanceDebugLine(sim);
      stair_visibility_debug.has_last_front_edge_world_dx = false;
      return;
    }

    const mjtNum *stair_center = d->geom_xpos + 3 * stair_geom_id;
    const mjtNum stair_half_x = m->geom_size[3 * stair_geom_id];

    const mjtNum stair_front_edge_x = stair_center[0] - stair_half_x;
    const mjtNum front_edge_world_dx = stair_front_edge_x - robot_pos[0];

    UpdateStairDistanceDebugLine(sim, robot_pos, stair_front_edge_x);

    if (stair_visibility_debug.has_last_front_edge_world_dx &&
        mju_abs(front_edge_world_dx - stair_visibility_debug.last_front_edge_world_dx) < 0.01)
    {
      return;
    }

    stair_visibility_debug.last_front_edge_world_dx = front_edge_world_dx;
    stair_visibility_debug.has_last_front_edge_world_dx = true;

    std::printf("[stair_debug] front_edge_world_dx=%.3f\n", front_edge_world_dx);
  }

  //---------------------------------------- plugin handling -----------------------------------------

  // return the path to the directory containing the current executable
  // used to determine the location of auto-loaded plugin libraries
  std::string getExecutableDir()
  {
#if defined(_WIN32) || defined(__CYGWIN__)
    constexpr char kPathSep = '\\';
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      DWORD buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        DWORD written = GetModuleFileNameA(nullptr, realpath.get(), buf_size);
        if (written < buf_size)
        {
          success = true;
        }
        else if (written == buf_size)
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
        else
        {
          std::cerr << "failed to retrieve executable path: " << GetLastError() << "\n";
          return "";
        }
      }
      return realpath.get();
    }();
#else
    constexpr char kPathSep = '/';
#if defined(__APPLE__)
    std::unique_ptr<char[]> buf(nullptr);
    {
      std::uint32_t buf_size = 0;
      _NSGetExecutablePath(nullptr, &buf_size);
      buf.reset(new char[buf_size]);
      if (!buf)
      {
        std::cerr << "cannot allocate memory to store executable path\n";
        return "";
      }
      if (_NSGetExecutablePath(buf.get(), &buf_size))
      {
        std::cerr << "unexpected error from _NSGetExecutablePath\n";
      }
    }
    const char *path = buf.get();
#else
    const char *path = "/proc/self/exe";
#endif
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      std::uint32_t buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        std::size_t written = readlink(path, realpath.get(), buf_size);
        if (written < buf_size)
        {
          realpath.get()[written] = '\0';
          success = true;
        }
        else if (written == -1)
        {
          if (errno == EINVAL)
          {
            // path is already not a symlink, just use it
            return path;
          }

          std::cerr << "error while resolving executable path: " << strerror(errno) << '\n';
          return "";
        }
        else
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
      }
      return realpath.get();
    }();
#endif

    if (realpath.empty())
    {
      return "";
    }

    for (std::size_t i = realpath.size() - 1; i > 0; --i)
    {
      if (realpath.c_str()[i] == kPathSep)
      {
        return realpath.substr(0, i);
      }
    }

    // don't scan through the entire file system's root
    return "";
  }

  // scan for libraries in the plugin directory to load additional plugins
  void scanPluginLibraries()
  {
    // check and print plugins that are linked directly into the executable
    int nplugin = mjp_pluginCount();
    if (nplugin)
    {
      std::printf("Built-in plugins:\n");
      for (int i = 0; i < nplugin; ++i)
      {
        std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
      }
    }

    // define platform-specific strings
#if defined(_WIN32) || defined(__CYGWIN__)
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif

    // try to open the ${EXECDIR}/plugin directory
    // ${EXECDIR} is the directory containing the simulate binary itself
    const std::string executable_dir = getExecutableDir();
    if (executable_dir.empty())
    {
      return;
    }

    const std::string plugin_dir = getExecutableDir() + sep + MUJOCO_PLUGIN_DIR;
    mj_loadAllPluginLibraries(
        plugin_dir.c_str(), +[](const char *filename, int first, int count)
                            {
        std::printf("Plugins registered by library '%s':\n", filename);
        for (int i = first; i < first + count; ++i) {
          std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
        } });
  }

  //------------------------------------------- simulation -------------------------------------------

  mjModel *LoadModel(const char *file, mj::Simulate &sim)
  {
    // this copy is needed so that the mju::strlen call below compiles
    char filename[mj::Simulate::kMaxFilenameLength];
    mju::strcpy_arr(filename, file);

    // make sure filename is not empty
    if (!filename[0])
    {
      return nullptr;
    }

    // load and compile
    char loadError[kErrorLength] = "";
    mjModel *mnew = 0;
    if (mju::strlen_arr(filename) > 4 &&
        !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                      mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
    {
      mnew = mj_loadModel(filename, nullptr);
      if (!mnew)
      {
        mju::strcpy_arr(loadError, "could not load binary model");
      }
    }
    else
    {
      mnew = mj_loadXML(filename, nullptr, loadError, kErrorLength);
      // remove trailing newline character from loadError
      if (loadError[0])
      {
        int error_length = mju::strlen_arr(loadError);
        if (loadError[error_length - 1] == '\n')
        {
          loadError[error_length - 1] = '\0';
        }
      }
    }

    mju::strcpy_arr(sim.load_error, loadError);

    if (!mnew)
    {
      std::printf("%s\n", loadError);
      return nullptr;
    }

    // compiler warning: print and pause
    if (loadError[0])
    {
      // mj_forward() below will print the warning message
      std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
      sim.run = 0;
    }

    return mnew;
  }

  // simulate in background thread (while rendering in main thread)
  void PhysicsLoop(mj::Simulate &sim)
  {
    // cpu-sim syncronization point
    std::chrono::time_point<mj::Simulate::Clock> syncCPU;
    mjtNum syncSim = 0;

    // ChannelFactory::Instance()->Init(0);
    // UnitreeDds ud(d);

    // run until asked to exit
    while (!sim.exitrequest.load())
    {
      if (sim.droploadrequest.load())
      {
        sim.LoadMessage(sim.dropfilename);
        mjModel *mnew = LoadModel(sim.dropfilename, sim);
        sim.droploadrequest.store(false);

        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.dropfilename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          mj_forward(m, d);
          ResetStairVisibilityDebug();

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = (mjtNum *)malloc(sizeof(mjtNum) * m->nu);
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      if (sim.uiloadrequest.load())
      {
        sim.uiloadrequest.fetch_sub(1);
        sim.LoadMessage(sim.filename);
        mjModel *mnew = LoadModel(sim.filename, sim);
        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.filename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          mj_forward(m, d);
          ResetStairVisibilityDebug();

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      // sleep for 1 ms or yield, to let main thread run
      //  yield results in busy wait - which has better timing but kills battery life
      if (sim.run && sim.busywait)
      {
        std::this_thread::yield();
      }
      else
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      {
        // lock the sim mutex
        const std::unique_lock<std::recursive_mutex> lock(sim.mtx);

        // run only if model is present
        if (m)
        {
          // running
          if (sim.run)
          {
            bool stepped = false;

            // record cpu time at start of iteration
            const auto startCPU = mj::Simulate::Clock::now();

            // elapsed CPU and simulation time since last sync
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim = d->time - syncSim;

            // inject noise
            if (sim.ctrl_noise_std)
            {
              // convert rate and scale to discrete time (Ornstein–Uhlenbeck)
              mjtNum rate = mju_exp(-m->opt.timestep / mju_max(sim.ctrl_noise_rate, mjMINVAL));
              mjtNum scale = sim.ctrl_noise_std * mju_sqrt(1 - rate * rate);

              for (int i = 0; i < m->nu; i++)
              {
                // update noise
                ctrlnoise[i] = rate * ctrlnoise[i] + scale * mju_standardNormal(nullptr);

                // apply noise
                d->ctrl[i] = ctrlnoise[i];
              }
            }

            // requested slow-down factor
            double slowdown = 100 / sim.percentRealTime[sim.real_time_index];

            // misalignment condition: distance from target sim time is bigger than syncmisalign
            bool misaligned =
                mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > syncMisalign;

            // out-of-sync (for any reason): reset sync times, step
            if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed)
            {
              // re-sync
              syncCPU = startCPU;
              syncSim = d->time;
              sim.speed_changed = false;

              // run single step, let next iteration deal with timing
              mj_step(m, d);
              stepped = true;
            }

            // in-sync: step until ahead of cpu
            else
            {
              bool measured = false;
              mjtNum prevSim = d->time;

              double refreshTime = simRefreshFraction / sim.refresh_rate;

              // step while sim lags behind cpu and within refreshTime
              while (Seconds((d->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                     mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
              {
                // measure slowdown before first step
                if (!measured && elapsedSim)
                {
                  sim.measured_slowdown =
                      std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
                  measured = true;
                }

                // elastic band on base link
                if (param::config.enable_elastic_band == 1)
                {
                  if (elastic_band.enable_)
                  {
                    std::vector<double> x = {d->qpos[0], d->qpos[1], d->qpos[2]};
                    std::vector<double> dx = {d->qvel[0], d->qvel[1], d->qvel[2]};

                    elastic_band.Advance(x, dx);

                    d->xfrc_applied[param::config.band_attached_link] = elastic_band.f_[0];
                    d->xfrc_applied[param::config.band_attached_link + 1] = elastic_band.f_[1];
                    d->xfrc_applied[param::config.band_attached_link + 2] = elastic_band.f_[2];
                  }
                }

                // call mj_step
                mj_step(m, d);
                stepped = true;

                // break if reset
                if (d->time < prevSim)
                {
                  break;
                }
              }
            }

            // save current state to history buffer
            if (stepped)
            {
              PrintStairVisibilityDebug(sim);
              sim.AddToHistory();
            }
          }

          // paused
          else
          {
            // run mj_forward, to update rendering and joint sliders
            mj_forward(m, d);
            sim.speed_changed = true;
          }
        }
      } // release std::lock_guard<std::mutex>
    }
  }
} // namespace

//-------------------------------------- physics_thread --------------------------------------------

void PhysicsThread(mj::Simulate *sim, const char *filename)
{
  // request loadmodel if file given (otherwise drag-and-drop)
  if (filename != nullptr)
  {
    sim->LoadMessage(filename);
    m = LoadModel(filename, *sim);
    if (m)
      d = mj_makeData(m);
    if (d)
    {
      sim->Load(m, d, filename);
      mj_forward(m, d);

      // allocate ctrlnoise
      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);
      ResetStairVisibilityDebug();
    }
    else
    {
      sim->LoadMessageClear();
    }
  }

  PhysicsLoop(*sim);

  // delete everything we allocated
  free(ctrlnoise);
  mj_deleteData(d);
  mj_deleteModel(m);

  exit(0);
}

void *UnitreeSdk2BridgeThread(void *arg)
{
  // Wait for mujoco data
  while (true)
  {
    if (d)
    {
      std::cout << "Mujoco data is prepared" << std::endl;
      break;
    }
    usleep(500000);
  }

  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);


  int body_id = mj_name2id(m, mjOBJ_BODY, "torso_link");
  if (body_id < 0) {
    body_id = mj_name2id(m, mjOBJ_BODY, "base_link");
  }
  param::config.band_attached_link = 6 * body_id;
  
  std::unique_ptr<UnitreeSDK2BridgeBase> interface = nullptr;
  if (m->nu > NUM_MOTOR_IDL_GO) {
    interface = std::make_unique<G1Bridge>(m, d);
  } else {
    interface = std::make_unique<Go2Bridge>(m, d);
  }
  interface->start();
  
  while (true)
  {
    sleep(1);
  }
}

//------------------------------------------ Depth Render Thread ----------------------------------

// DDS message type aliases
using PointCloud2_t = sensor_msgs::msg::dds_::PointCloud2_;
using PointField_t = sensor_msgs::msg::dds_::PointField_;
using ROSHeader = std_msgs::msg::dds_::Header_;
using Time_t = builtin_interfaces::msg::dds_::Time_;

void DepthRenderThread(mj::Simulate *sim)
{
  // Wait for mujoco data
  while (!d)
  {
    usleep(100000);
  }

  std::cout << "Depth render thread: starting" << std::endl;

  // --- Initialize DDS ---
  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);

  // --- Initialize DDS publishers ---
  auto camera_raw_puber = std::make_shared<
      unitree::robot::ChannelPublisher<PointCloud2_t>>("rt/camera/depth");
  camera_raw_puber->InitChannel();

  auto camera_processed_puber = std::make_shared<
      unitree::robot::ChannelPublisher<PointCloud2_t>>("rt/camera/processed_depth_cloud");
  camera_processed_puber->InitChannel();

  // --- Initialize MuJoCo rendering in this thread ---
  // Create a hidden GLFW window to obtain an OpenGL context for this thread
  if (!glfwInit())
  {
    std::cerr << "DepthRenderThread: glfwInit failed" << std::endl;
    return;
  }
  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  GLFWwindow *offscreen_window = glfwCreateWindow(
      param::config.camera_width, param::config.camera_height,
      "depth_offscreen", nullptr, nullptr);
  if (!offscreen_window)
  {
    std::cerr << "DepthRenderThread: failed to create offscreen window" << std::endl;
    glfwTerminate();
    return;
  }
  glfwMakeContextCurrent(offscreen_window);

  // Create MuJoCo rendering context and scene
  mjrContext con;
  mjvScene scn;
  mjvCamera depth_cam;
  mjvOption opt;

  mjv_defaultScene(&scn);
  mjv_defaultCamera(&depth_cam);
  mjv_defaultOption(&opt);

  {
    const std::lock_guard<std::recursive_mutex> lock(sim->mtx);
    mjv_makeScene(m, &scn, 2000);
    mjr_makeContext(m, &con, 50);
  }

  // Set camera to fixed camera by name
  int cam_id = mj_name2id(m, mjOBJ_CAMERA, param::config.camera_name.c_str());
  if (cam_id >= 0)
  {
    depth_cam.type = mjCAMERA_FIXED;
    depth_cam.fixedcamid = cam_id;
    std::cout << "DepthRenderThread: using camera '" << param::config.camera_name
              << "' (id=" << cam_id << ")" << std::endl;
  }
  else
  {
    std::cerr << "DepthRenderThread: camera '" << param::config.camera_name
              << "' not found, using default free camera" << std::endl;
  }

  // Switch to offscreen buffer
  mjr_setBuffer(mjFB_OFFSCREEN, &con);

  // --- Depth image processing constants (matching Python DepthProcessorConfig) ---
  const int sim_width = 64;
  const int sim_height = 36;
  const int crop_up = 18;
  const int crop_down = 0;
  const int crop_left = 16;
  const int crop_right = 16;
  const int out_height = sim_height - crop_up - crop_down;
  const int out_width = sim_width - crop_left - crop_right;

  // --- Main loop ---
  while (!sim->exitrequest.load())
  {
    auto start = std::chrono::steady_clock::now();

    // --- Render depth image ---
    mjrRect viewport = {0, 0, param::config.camera_width, param::config.camera_height};

    {
      const std::lock_guard<std::recursive_mutex> lock(sim->mtx);
      mjv_updateScene(m, d, &opt, nullptr, &depth_cam, mjCAT_ALL, &scn);
    }

    mjr_render(viewport, &scn, &con);

    // Read depth pixels (OpenGL NDC depth [0,1])
    std::vector<float> depth_raw(param::config.camera_width * param::config.camera_height);
    mjr_readPixels(nullptr, depth_raw.data(), viewport, &con);

    // Flip vertically (OpenGL origin is bottom-left)
    int w = param::config.camera_width;
    int h = param::config.camera_height;
    for (int r = 0; r < h / 2; ++r)
    {
      float *top = &depth_raw[w * r];
      float *bot = &depth_raw[w * (h - 1 - r)];
      for (int c = 0; c < w; ++c)
      {
        std::swap(top[c], bot[c]);
      }
    }

    // Convert OpenGL NDC depth to linear depth (meters)
    float z_near = 0.01f;
    float z_far = 10.0f;
    cv::Mat depth_mat(h, w, CV_32FC1, depth_raw.data());
    cv::Mat linear_depth;
    // depth_ndc = (z_far + z_near - 2*z_near*z_far/linear) / (z_far - z_near)
    // => linear = 2*z_near*z_far / (z_far + z_near - depth_ndc*(z_far - z_near))
    linear_depth = 2.0f * z_near * z_far /
                   (z_far + z_near - depth_mat.mul(z_far - z_near));

    // Clamp invalid values
    linear_depth.setTo(0, linear_depth < 0);

    // --- Depth image processing pipeline (matching Python img_process) ---
    cv::Mat processed;

    // 1. Resize to sim resolution
    cv::Mat resized;
    cv::resize(linear_depth, resized, cv::Size(sim_width, sim_height), 0, 0, cv::INTER_NEAREST);

    // 2. Crop
    cv::Mat cropped = resized(cv::Rect(crop_left, crop_up, out_width, out_height)).clone();

    // 3. Add Gaussian noise
    cv::Mat noise(cropped.size(), CV_32FC1);
    cv::randn(noise, 0, 0.02);
    cropped += noise;

    // 4. Inpaint invalid/near pixels (< 0.2m)
    cv::Mat invalid_mask;
    cv::threshold(cropped, invalid_mask, 0.2, 255, cv::THRESH_BINARY_INV);
    invalid_mask.convertTo(invalid_mask, CV_8UC1);
    if (cv::countNonZero(invalid_mask) > 0)
    {
      cv::Mat inpainted;
      cropped.convertTo(inpainted, CV_8UC1, 255.0 / param::config.camera_max_depth);
      cv::inpaint(inpainted, invalid_mask, inpainted, 3, cv::INPAINT_NS);
      inpainted.convertTo(cropped, CV_32FC1, param::config.camera_max_depth / 255.0);
    }

    // 5. Gaussian blur
    cv::GaussianBlur(cropped, cropped, cv::Size(3, 3), 1.0, 1.0);

    // 6. Clip and normalize to [0, 1]
    cv::threshold(cropped, processed, param::config.camera_max_depth,
                  param::config.camera_max_depth, cv::THRESH_TRUNC);
    processed = (processed - 0.0) / (param::config.camera_max_depth - 0.0);

    // --- Publish raw + processed depth as PointCloud2 ---
    auto now = std::chrono::system_clock::now();
    auto sec = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    auto nsec = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    now.time_since_epoch())
                    .count() %
                1000000000;

    auto make_msg = [&](const cv::Mat &img) -> PointCloud2_t
    {
      Time_t stamp;
      stamp.sec(static_cast<int32_t>(sec));
      stamp.nanosec(static_cast<uint32_t>(nsec));

      ROSHeader header;
      header.stamp(stamp);
      header.frame_id(param::config.camera_frame_id);

      PointField_t field;
      field.name("z");
      field.offset(0);
      field.datatype(sensor_msgs::msg::dds_::PointField_Constants::FLOAT32_);
      field.count(1);

      int total = img.total();
      std::vector<uint8_t> raw_bytes(total * sizeof(float));
      std::memcpy(raw_bytes.data(), img.ptr<float>(), total * sizeof(float));

      PointCloud2_t msg;
      msg.header(header);
      msg.height(1);
      msg.width(static_cast<uint32_t>(total));
      msg.fields({field});
      msg.is_bigendian(false);
      msg.point_step(sizeof(float));
      msg.row_step(sizeof(float) * total);
      msg.data(raw_bytes);
      msg.is_dense(true);

      return msg;
    };

    // Publish raw depth (original resolution, linear depth)
    cv::Mat raw_1d = linear_depth.reshape(1, 1);
    camera_raw_puber->Write(make_msg(raw_1d));

    // Publish processed depth
    cv::Mat proc_1d = processed.reshape(1, 1);
    camera_processed_puber->Write(make_msg(proc_1d));

    // --- Visualize depth image (like Python cv2.imshow) ---
    cv::Mat vis;
    double max_val;
    cv::minMaxLoc(linear_depth, nullptr, &max_val);
    if (max_val > 0)
      linear_depth.convertTo(vis, CV_8UC1, 255.0 / max_val);
    else
      vis = cv::Mat::zeros(linear_depth.size(), CV_8UC1);
    cv::imshow("depth image", vis);
    cv::waitKey(1);

    // --- Frame rate control ---
    auto elapsed = std::chrono::steady_clock::now() - start;
    auto sleep_time = std::chrono::duration<double>(param::config.camera_dt) - elapsed;
    if (sleep_time.count() > 0)
    {
      std::this_thread::sleep_for(
          std::chrono::duration_cast<std::chrono::microseconds>(sleep_time));
    }
  }

  // Cleanup
  cv::destroyAllWindows();
  mjv_freeScene(&scn);
  mjr_freeContext(&con);
  glfwDestroyWindow(offscreen_window);
  glfwTerminate();
  std::cout << "Depth render thread: exiting" << std::endl;
}
//------------------------------------------ main --------------------------------------------------

// machinery for replacing command line error by a macOS dialog box when running under Rosetta
#if defined(__APPLE__) && defined(__AVX__)
extern void DisplayErrorDialogBox(const char *title, const char *msg);
static const char *rosetta_error_msg = nullptr;
__attribute__((used, visibility("default"))) extern "C" void _mj_rosettaError(const char *msg)
{
  rosetta_error_msg = msg;
}
#endif

// user keyboard callback
void user_key_cb(GLFWwindow* window, int key, int scancode, int act, int mods) {
  if (act==GLFW_PRESS)
  {
    if(param::config.enable_elastic_band == 1) {
      if (key==GLFW_KEY_9) {
        elastic_band.enable_ = !elastic_band.enable_;
      } else if (key==GLFW_KEY_7 || key==GLFW_KEY_UP) {
        elastic_band.length_ -= 0.1;
      } else if (key==GLFW_KEY_8 || key==GLFW_KEY_DOWN) {
        elastic_band.length_ += 0.1;
      }
    }
    if(key==GLFW_KEY_BACKSPACE) {
      mj_resetData(m, d);
      mj_forward(m, d);
    }
  }
}

// run event loop
int main(int argc, char **argv)
{

  // display an error if running on macOS under Rosetta 2
#if defined(__APPLE__) && defined(__AVX__)
  if (rosetta_error_msg)
  {
    DisplayErrorDialogBox("Rosetta 2 is not supported", rosetta_error_msg);
    std::exit(1);
  }
#endif

  // print version, check compatibility
  std::printf("MuJoCo version %s\n", mj_versionString());
  if (mjVERSION_HEADER != mj_version())
  {
    mju_error("Headers and library have different versions");
  }

  // scan for libraries in the plugin directory to load additional plugins
  scanPluginLibraries();

  mjvCamera cam;
  mjv_defaultCamera(&cam);

  mjvOption opt;
  mjv_defaultOption(&opt);

  mjvPerturb pert;
  mjv_defaultPerturb(&pert);

  // Load simulation configuration
  std::filesystem::path proj_dir = std::filesystem::path(getExecutableDir()).parent_path();
  param::config.load_from_yaml(proj_dir / "config.yaml");
  param::helper(argc, argv);
  if(param::config.robot_scene.is_relative()) {
    param::config.robot_scene = proj_dir.parent_path() / "unitree_robots" / param::config.robot / param::config.robot_scene;
  }

  // simulate object encapsulates the UI
  auto sim = std::make_unique<mj::Simulate>(
    std::make_unique<mj::GlfwAdapter>(),
    &cam, &opt, &pert, /* is_passive = */ false);

  mjvScene stair_debug_scene;
  mjv_defaultScene(&stair_debug_scene);
  mjv_makeScene(nullptr, &stair_debug_scene, 4);
  sim->user_scn = &stair_debug_scene;

  std::thread unitree_thread(UnitreeSdk2BridgeThread, nullptr);

  // start physics thread
  std::thread physicsthreadhandle(&PhysicsThread, sim.get(), param::config.robot_scene.c_str());

  // start depth render thread (if enabled)
  std::thread depth_thread;
  if (param::config.enable_depth_render)
  {
    depth_thread = std::thread(DepthRenderThread, sim.get());
  }
  // start simulation UI loop (blocking call)
  glfwSetKeyCallback(static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window_,user_key_cb);
  sim->RenderLoop();
  physicsthreadhandle.join();
  if (depth_thread.joinable())
  {
    depth_thread.join();
  }
  sim->user_scn = nullptr;
  mjv_freeScene(&stair_debug_scene);

  pthread_exit(NULL);
  return 0;
}
