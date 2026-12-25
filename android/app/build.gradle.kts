// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// tikau test app: plain Java and platform widgets only (no AndroidX). The engine comes from the library in ../tikau,
// used through its low-level class because the tests need more than an app does.
plugins {
    id("com.android.application")
}

android {
    namespace = "dev.tikaurt.testapp"
    compileSdk = 36
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "dev.tikaurt.testapp"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += listOf("arm64-v8a") }
        externalNativeBuild {
            cmake { arguments += listOf("-DANDROID_STL=c++_static") }
        }
    }
    buildTypes {
        // The native code is built optimized in both types (the engine's CMake defaults to Release); debug only
        // means the APK is signed with the debug key, which is all a test app needs.
        debug {
            externalNativeBuild { cmake { arguments += listOf("-DCMAKE_BUILD_TYPE=Release") } }
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging { jniLibs { useLegacyPackaging = false } }
}

dependencies {
    implementation(project(":tikau"))
    implementation(project(":look"))
}
