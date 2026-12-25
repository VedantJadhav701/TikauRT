// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// How our own apps look: colours, icons, a few building blocks in platform widgets. Not part of the published library.
plugins { id("com.android.library") }

android {
    namespace = "dev.tikaurt.look"
    compileSdk = 36
    defaultConfig { minSdk = 29 }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
