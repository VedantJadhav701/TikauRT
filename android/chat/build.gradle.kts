// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// TikauRT to try without writing code: an offline chat on top of the public library. scripts/release_app.sh makes the file for users.
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.tikaurt.chat"
    compileSdk = 36
    ndkVersion = "27.2.12479018"  // only to strip the native library

    defaultConfig {
        applicationId = "dev.tikaurt.chat"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        manifestPlaceholders["label"] = "@string/app_name"
    }
    buildFeatures { buildConfig = true }
    buildTypes {
        // Beside the app of the release, whose chats and models stay as they are.
        debug {
            applicationIdSuffix = ".debug"
            manifestPlaceholders["label"] = "TikauRT test"
        }
        // Not signed here: the key belongs to the owner of the project.
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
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
    implementation(project(":look"))
    implementation("androidx.work:work-runtime:2.12.0")  // the download goes on while the user does something else
}
