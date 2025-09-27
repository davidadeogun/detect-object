cmake_minimum_required(VERSION 3.12)
project(ObjectDetectTemplates CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(object_detect
    src/object_detect.cpp
)

target_link_libraries(object_detect PRIVATE ${OpenCV_LIBS})

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(object_detect PRIVATE -Wall -Wextra -Wpedantic)
endif()
