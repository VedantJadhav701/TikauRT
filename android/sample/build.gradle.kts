// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// The smallest useful app on top of the library: what an app developer writes. See ../../docs/LIBRARY.md
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.tikaurt.sample"
    compileSdk = 36
    ndkVersion = "27.2.12479018"  // only to strip the native library

    defaultConfig {
        applicationId = "dev.tikaurt.sample"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
    }
    buildTypes {
        // Shrunk like a real app, to notice when the library's keep rules miss something.
        release {
            isMinifyEnabled = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin { compilerOptions { jvmTarget = JvmTarget.JVM_17 } }

dependencies {
    implementation(project(":tikau"))
    implementation("androidx.work:work-runtime:2.12.0")  // only for DownloadWorker
}
