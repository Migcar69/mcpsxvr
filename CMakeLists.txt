cmake_minimum_required(VERSION 3.20)
project(mcvr CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
  add_compile_options(/W3 /MP /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
endif()

file(GLOB CORE_SRC src/core/*.cpp)
file(GLOB VR_SRC src/vr/*.cpp)

add_executable(mcvr src/platform/main_win32.cpp ${CORE_SRC} ${VR_SRC})
set(OPENXR_DIR ${CMAKE_SOURCE_DIR}/third_party/openxr)
target_include_directories(mcvr PRIVATE ${OPENXR_DIR}/include)
target_compile_definitions(mcvr PRIVATE PSX_PAL)  # Magic Carpet SLES-00211 is PAL (50 Hz)
target_link_libraries(mcvr PRIVATE d3d11 dxgi d3dcompiler xaudio2 xinput ${OPENXR_DIR}/x64/lib/openxr_loader.lib)
add_custom_command(TARGET mcvr POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${OPENXR_DIR}/x64/bin/openxr_loader.dll $<TARGET_FILE_DIR:mcvr>)
