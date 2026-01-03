cmake_minimum_required(VERSION 3.16)
project(optiver_challenge)

set(CMAKE_CXX_STANDARD 17)

find_package(Eigen3 REQUIRED)
find_package(Arrow REQUIRED)

add_executable(main main.cpp)
target_link_libraries(main PRIVATE Eigen3::Eigen Arrow::arrow_shared)