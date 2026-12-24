cmake_minimum_required(VERSION 3.22)
project(miehog LANGUAGES CXX)
add_library(miehog SHARED hog.cpp)
target_link_options(miehog PRIVATE -Wl,-z,max-page-size=16384)
