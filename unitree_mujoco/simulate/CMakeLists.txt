cmake_minimum_required(VERSION 3.16)
project(unitree_mujoco)

if (CMAKE_BUILD_TYPE MATCHES "Debug")
  message("Debug mode")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -g -O0 -fPIC")
else()
  message("Release mode")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -O3 -DNDEBUG -fPIC")
endif()

list(APPEND CMAKE_PREFIX_PATH "/opt/unitree_robotics/lib/cmake")
find_package(unitree_sdk2 REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(OpenCV REQUIRED)


include_directories(
  mujoco/include
  mujoco/simulate
  src/lodepng
  ${OpenCV_INCLUDE_DIRS}
)
link_directories(mujoco/lib)

file(GLOB SIM_SRC
  src/joystick/joystick.cc

  # exclude mujoco/simulate/main.cc
  mujoco/simulate/glfw_*.cc
  mujoco/simulate/platform_*.cc
  mujoco/simulate/simulate.cc
  src/lodepng/lodepng.cpp
)

set(COMMON_LIBS
  pthread
  mujoco
  glfw
  yaml-cpp
  unitree_sdk2
  boost_program_options
  fmt
)

add_executable(unitree_mujoco ${SIM_SRC} src/main.cc)
# OpenCV libs first, then force tiff into NEEDED to resolve GDAL's runtime symbols
# Use system libtiff path to avoid conda env version mismatch (LIBTIFF_4.0 vs 4.1)
target_link_libraries(unitree_mujoco ${COMMON_LIBS} ${OpenCV_LIBS}
  -Wl,--no-as-needed -ltiff -Wl,--as-needed
)
# Set RPATH to prefer system libs over conda env libs at runtime
set_target_properties(unitree_mujoco PROPERTIES
  BUILD_RPATH "/lib/x86_64-linux-gnu;/usr/lib/x86_64-linux-gnu"
  INSTALL_RPATH "/lib/x86_64-linux-gnu;/usr/lib/x86_64-linux-gnu"
)

add_executable(jstest src/joystick/jstest.cc src/joystick/joystick.cc)
target_link_libraries(jstest ${COMMON_LIBS})
