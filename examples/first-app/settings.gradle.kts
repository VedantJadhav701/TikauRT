pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
        mavenLocal { content { includeGroup("io.github.vedantjadhav701") } }  // TikauRT, until it is on Maven Central
    }
}
rootProject.name = "FirstApp"
include(":app")
