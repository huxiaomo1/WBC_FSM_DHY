cmake_minimum_required(VERSION 3.14)
project(g1_onnx_rl)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDA REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(Boost)
find_package(nlohmann_json 3.7.3 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(unitree_sdk2 REQUIRED)
find_package(OpenCV REQUIRED)

option(ENABLE_REALSENSE "Build physical RealSense depth-camera support" OFF)
if(ENABLE_REALSENSE)
    find_library(REALSENSE2_LIB realsense2)
    find_path(REALSENSE2_INCLUDE_DIR librealsense2/rs.hpp)
    if(NOT REALSENSE2_LIB OR NOT REALSENSE2_INCLUDE_DIR)
        message(FATAL_ERROR
            "ENABLE_REALSENSE=ON, but librealsense2 was not found")
    endif()
endif()

set(ONNXRUNTIME_ROOT ${PROJECT_SOURCE_DIR}/onnxruntime-linux-x64-1.22.0)
# set(ONNXRUNTIME_ROOT ${PROJECT_SOURCE_DIR}/onnxruntime-linux-aarch64-1.22.0)

include_directories(
    include
    ${ONNXRUNTIME_ROOT}/include
    ${ONNXRUNTIME_ROOT}/include/onnxruntime
    ${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session
    ${Boost_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
    ${OpenSSL_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -pthread")

link_directories(${ONNXRUNTIME_ROOT}/lib)

file(GLOB_RECURSE SRC_LIST
    "src/*/*.cpp"
    "src/*/*.cc"
)

add_executable(wbc_fsm src/main.cpp ${SRC_LIST})

target_compile_definitions(wbc_fsm PRIVATE 
    PROJECT_ROOT_DIR="${PROJECT_SOURCE_DIR}"
)

target_link_libraries(wbc_fsm PRIVATE
    ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so.1.22.0
    unitree_sdk2
    ${CUDA_LIBRARIES}
    nlohmann_json::nlohmann_json
    Eigen3::Eigen
    ${Boost_LIBRARIES}
    ${OpenCV_LIBS}
)
if(ENABLE_REALSENSE)
    target_include_directories(wbc_fsm PRIVATE ${REALSENSE2_INCLUDE_DIR})
    target_link_libraries(wbc_fsm PRIVATE ${REALSENSE2_LIB})
    target_compile_definitions(wbc_fsm PRIVATE HAS_REALSENSE2)

    add_executable(test_realsense
        src/test_realsense.cpp
        src/FSM/realsense.cpp
    )
    target_include_directories(test_realsense PRIVATE
        include
        ${REALSENSE2_INCLUDE_DIR}
    )
    target_link_libraries(test_realsense PRIVATE ${REALSENSE2_LIB} pthread ${OpenCV_LIBS} tiff)
    target_compile_definitions(test_realsense PRIVATE HAS_REALSENSE2)
endif()
