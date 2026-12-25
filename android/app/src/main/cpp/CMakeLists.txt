# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(tikauhog LANGUAGES CXX)
add_library(tikauhog SHARED hog.cpp)
target_link_options(tikauhog PRIVATE -Wl,-z,max-page-size=16384)
