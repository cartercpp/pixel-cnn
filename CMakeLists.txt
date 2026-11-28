cmake_minimum_required(VERSION 4.4)
project(PixelCNN)

set(CMAKE_CXX_STANDARD 26)

add_executable(PixelCNN main.cpp
        feature_map.hpp
        convolutional_layer.hpp
        convolutional_layer.cpp
        pixel_cnn.hpp
        pixel_cnn.cpp)
