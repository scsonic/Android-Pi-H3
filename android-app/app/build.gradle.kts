plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.compose.compiler)
  alias(libs.plugins.kotlin.serialization)
}

android {
  namespace = "com.example.pih3video"
  compileSdk = 36
  ndkVersion = "27.0.12077973"

  defaultConfig {
    applicationId = "com.scsonic.tela"
    minSdk = 29
    targetSdk = 36
    versionCode = System.getenv("CI_VERSION_CODE")?.toIntOrNull() ?: 7
    versionName = System.getenv("CI_VERSION_NAME")?.takeIf { it.isNotBlank() } ?: "0.4.3"

    ndk {
      abiFilters += listOf("arm64-v8a")
    }
    externalNativeBuild {
      cmake {
        cppFlags += listOf("-std=c++17", "-O3")
        arguments += listOf("-DANDROID_STL=c++_shared", "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON")
      }
    }
  }

  externalNativeBuild {
    cmake {
      path = file("src/main/cpp/CMakeLists.txt")
      version = "3.22.1"
    }
  }

  signingConfigs {
    create("releaseSign") {
      val ksPath = System.getenv("RELEASE_KEYSTORE_PATH")
      if (!ksPath.isNullOrBlank() && file(ksPath).exists()) {
        storeFile = file(ksPath)
        storePassword = System.getenv("RELEASE_KEYSTORE_PASSWORD") ?: ""
        keyAlias = System.getenv("RELEASE_KEY_ALIAS") ?: ""
        keyPassword = System.getenv("RELEASE_KEY_PASSWORD") ?: ""
      }
    }
    create("ciDebugSign") {
      val ciKs = rootProject.file("ci-debug.keystore")
      if (ciKs.exists()) {
        storeFile = ciKs
        storePassword = "android"
        keyAlias = "androidminimaxh3debug"
        keyPassword = "android"
      }
    }
  }

  buildTypes {
    release {
      isMinifyEnabled = false
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
      val ksPath = System.getenv("RELEASE_KEYSTORE_PATH")
      val ciKs = rootProject.file("ci-debug.keystore")
      signingConfig = when {
        !ksPath.isNullOrBlank() && file(ksPath).exists() -> signingConfigs.getByName("releaseSign")
        ciKs.exists() -> signingConfigs.getByName("ciDebugSign")
        else -> signingConfigs.getByName("debug")
      }
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    compose = true
    aidl = false
    buildConfig = false
    shaders = false
  }

  packaging {
    resources {
      excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
    jniLibs {
      useLegacyPackaging = false
    }
  }
}

kotlin {
  jvmToolchain(17)
}

dependencies {
  val composeBom = platform(libs.androidx.compose.bom)
  implementation(composeBom)
  androidTestImplementation(composeBom)

  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.lifecycle.runtime.ktx)
  implementation(libs.androidx.activity.compose)
  implementation(libs.androidx.lifecycle.runtime.compose)
  implementation(libs.androidx.lifecycle.viewmodel.compose)

  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.ui.tooling.preview)
  implementation(libs.androidx.compose.material3)
  implementation(libs.androidx.compose.material.icons.extended)
  implementation(libs.kotlinx.serialization.json)

  debugImplementation(libs.androidx.compose.ui.tooling)
  androidTestImplementation(libs.androidx.compose.ui.test.junit4)
  debugImplementation(libs.androidx.compose.ui.test.manifest)

  testImplementation(libs.junit)
  testImplementation(libs.kotlinx.coroutines.test)

  androidTestImplementation(libs.androidx.test.core)
  androidTestImplementation(libs.androidx.test.ext.junit)
  androidTestImplementation(libs.androidx.test.runner)
  androidTestImplementation(libs.androidx.test.espresso.core)
}
