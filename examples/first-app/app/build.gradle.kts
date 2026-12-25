plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.example.firstapp"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.example.firstapp"
        minSdk = 29  // TikauRT needs Android 10
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }
    buildFeatures { compose = true }
}

dependencies {
    implementation("io.github.vedantjadhav701:tikaurt:0.1.0")  // the only line that is not from Android Studio

    implementation(platform("androidx.compose:compose-bom:2026.01.00"))
    implementation("androidx.activity:activity-compose:1.12.3")
    implementation("androidx.compose.material3:material3")
}
