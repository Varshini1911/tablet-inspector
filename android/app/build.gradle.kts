plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.pharmavision.inspector"
    compileSdk = 37
    compileSdkMinor = 2

    defaultConfig {
        applicationId = "com.pharmavision.inspector"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"

        // The S26 Ultra is arm64; dropping x86_64 halves the native payload.
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    // The sandbox home is read-only, so use a /tmp keystore when present.
    // On a normal workstation /tmp/android-debug-keystore does not exist and
    // AGP falls back to creating ~/.android/debug.keystore as usual.
    signingConfigs {
        val sandboxKeystore = file("/tmp/android-debug-keystore/debug.keystore")
        if (sandboxKeystore.exists()) {
            getByName("debug") {
                storeFile = sandboxKeystore
                storePassword = "android"
                keyPassword = "android"
                keyAlias = "androiddebugkey"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    androidResources {
        noCompress += listOf("onnx", "pte", "model")
    }

    packaging {
        resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}")
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.19.1")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.11.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.11.1")

    val composeBom = platform("androidx.compose:compose-bom:2026.11.01")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("androidx.camera:camera-core:1.7.0")
    implementation("androidx.camera:camera-camera2:1.7.0")
    implementation("androidx.camera:camera-lifecycle:1.7.0")
    implementation("androidx.camera:camera-view:1.7.0")

    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("org.pytorch:executorch-android:1.5.1")

    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")

    debugImplementation("androidx.compose.ui:ui-tooling")
}
