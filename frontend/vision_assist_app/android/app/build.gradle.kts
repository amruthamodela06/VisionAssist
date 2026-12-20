plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "com.visionassist.vision_assist_app"
    compileSdk = 37
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // The app's identity on devices and Google Play. It cannot change after the
        // first Play release, so keep it in step with `namespace` until then.
        // https://developer.android.com/build/configure-app-module#set-application-id
        applicationId = "com.visionassist.vision_assist_app"
        // SDK levels are pinned here instead of following the local Flutter SDK's
        // defaults (flutter.minSdkVersion / flutter.targetSdkVersion), so every
        // machine and CI build produces the same APK.
        // minSdk 24 (Android 7.0): the highest minSdk among the app's Android
        // plugins and Flutter's own default. Raising it drops older devices.
        minSdk = 24
        // targetSdk 36 (Android 16): required by Google Play for new apps and,
        // from 31 Aug 2026, for updates. Raise it when Play's yearly requirement
        // moves, after testing the new platform's behavior changes.
        // https://developer.android.com/google/play/requirements/target-sdk
        targetSdk = 36
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}
