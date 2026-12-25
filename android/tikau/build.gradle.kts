// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// The engine as an Android library (AAR): build/outputs/aar/tikau-release.aar
// As a package for other projects on this computer: ./gradlew :tikau:publishToMavenLocal; for Maven Central: scripts/release_bundle.sh
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.KotlinVersion

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    `maven-publish`
}

// The licence, the credit and the licences of others travel with the library: into the package and into the apps that use it.
abstract class Notices : DefaultTask() {
    @get:InputFiles abstract val from: ConfigurableFileCollection
    @get:OutputDirectory abstract val out: DirectoryProperty

    @TaskAction
    fun copy() = from.forEach { it.copyTo(out.get().file("META-INF/tikaurt/${it.name}").asFile, overwrite = true) }
}
val noticeFiles = listOf("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md").map { rootProject.file("../$it") }
val notices by tasks.registering(Notices::class) { from.from(noticeFiles) }
androidComponents { onVariants { it.sources.resources?.addGeneratedSourceDirectory(notices, Notices::out) } }

android {
    namespace = "dev.tikaurt"
    compileSdk = 36
    ndkVersion = "27.2.12479018"

    defaultConfig {
        minSdk = 29
        consumerProguardFiles("consumer-rules.pro")
        ndk { abiFilters += listOf("arm64-v8a") }
        externalNativeBuild {
            // Optimized in both build types: an unoptimized engine is of no use to anybody.
            cmake { arguments += listOf("-DANDROID_STL=c++_static", "-DCMAKE_BUILD_TYPE=Release") }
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
    publishing { singleVariant("release") { withSourcesJar() } }
}

kotlin {
    explicitApi()
    // Readable by apps that are still on Kotlin 2.1.
    coreLibrariesVersion = "2.1.0"
    compilerOptions {
        jvmTarget = JvmTarget.JVM_17
        languageVersion = KotlinVersion.KOTLIN_2_1
        apiVersion = KotlinVersion.KOTLIN_2_1
    }
}

dependencies {
    api("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    testImplementation("junit:junit:4.13.2")
}

tasks.withType<Jar>().matching { it.name.startsWith("source") }.configureEach { from(noticeFiles) }

// Maven Central wants this file; it does not look into it. The documentation is in the sources and in docs/LIBRARY.md.
val javadocJar by tasks.registering(Jar::class) {
    archiveClassifier = "javadoc"
    from(rootProject.file("../docs/LIBRARY.md"), noticeFiles)
}

publishing {
    // Only a folder, for scripts/release_bundle.sh. Nothing is uploaded from here.
    repositories { maven { name = "bundle"; url = uri(rootProject.file("../build/central")) } }
    publications.register<MavenPublication>("release") {
        groupId = "io.github.vedantjadhav701"
        artifactId = "tikaurt"
        version = "0.2.0"
        afterEvaluate { from(components["release"]) }
        artifact(javadocJar)
        pom {
            name = "TikauRT"
            description = "Runs small language models offline in an Android app, and does not lose the chat when Android kills it."
            url = "https://github.com/VedantJadhav701/TikauRT"
            licenses {
                license {
                    name = "Apache License, Version 2.0"
                    url = "https://www.apache.org/licenses/LICENSE-2.0.txt"
                }
            }
            developers {
                developer {
                    id = "VedantJadhav701"
                    name = "Vedant Jadhav"
                    url = "https://vedantjadhav-ai.vercel.app"
                }
            }
            scm {
                connection = "scm:git:https://github.com/VedantJadhav701/TikauRT.git"
                developerConnection = "scm:git:https://github.com/VedantJadhav701/TikauRT.git"
                url = "https://github.com/VedantJadhav701/TikauRT"
            }
        }
    }
}
