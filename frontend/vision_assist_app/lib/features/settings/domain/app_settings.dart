import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/config/api_config.dart';
import '../../analysis/data/speech_gateway.dart';
import '../../image_acquisition/data/camera_gateway.dart';
import '../../live_assistance/providers/live_capture_config_model.dart';

/// Immutable user-configurable settings persisted across app restarts.
class AppSettings {
  const AppSettings({
    this.themeMode = ThemeMode.system,
    this.hasCompletedOnboarding = false,
    this.speechRate = SpeechSettings.defaultSpeechRate,
    this.speechPitch = SpeechSettings.defaultPitch,
    this.speechVolume = SpeechSettings.defaultVolume,
    this.speechPreferredLocale,
    this.speechVoiceName,
    this.liveCaptureIntervalSeconds = defaultLiveCaptureIntervalSeconds,
    this.liveCameraQuality = LiveCaptureConfig.defaultCameraQuality,
    this.liveSpeechAudioFocusPolicy =
        LiveCaptureConfig.defaultSpeechAudioFocusPolicy,
    this.customApiBaseUrl,
  });

  /// Builds baseline defaults honoring compile-time `--dart-define` overrides.
  factory AppSettings.defaults({bool hasCompletedOnboarding = false}) {
    final envLive = LiveCaptureConfig.fromEnvironment();
    return AppSettings(
      themeMode: ThemeMode.system,
      hasCompletedOnboarding: hasCompletedOnboarding,
      speechRate: SpeechSettings.defaultSpeechRate,
      speechPitch: SpeechSettings.defaultPitch,
      speechVolume: SpeechSettings.defaultVolume,
      liveCaptureIntervalSeconds: envLive.captureInterval.inSeconds,
      liveCameraQuality: envLive.cameraQuality,
      liveSpeechAudioFocusPolicy: envLive.speechAudioFocusPolicy,
    );
  }

  static const double minSpeechRate = 0.1;
  static const double maxSpeechRate = 1.0;
  static const double minSpeechPitch = 0.5;
  static const double maxSpeechPitch = 2.0;
  static const double minSpeechVolume = 0.0;
  static const double maxSpeechVolume = 1.0;
  static const int defaultLiveCaptureIntervalSeconds = 15;

  final ThemeMode themeMode;
  final bool hasCompletedOnboarding;
  final double speechRate;
  final double speechPitch;
  final double speechVolume;
  final String? speechPreferredLocale;
  final String? speechVoiceName;
  final int liveCaptureIntervalSeconds;
  final CameraQuality liveCameraQuality;
  final LiveSpeechAudioFocusPolicy liveSpeechAudioFocusPolicy;
  final String? customApiBaseUrl;

  /// Clamps speech rate into the supported FlutterTts slider range.
  static double clampSpeechRate(double value) {
    if (!value.isFinite) return SpeechSettings.defaultSpeechRate;
    return value.clamp(minSpeechRate, maxSpeechRate).toDouble();
  }

  /// Clamps speech pitch into the supported FlutterTts range.
  static double clampSpeechPitch(double value) {
    if (!value.isFinite) return SpeechSettings.defaultPitch;
    return value.clamp(minSpeechPitch, maxSpeechPitch).toDouble();
  }

  /// Clamps speech volume into `[0.0, 1.0]`.
  static double clampSpeechVolume(double value) {
    if (!value.isFinite) return SpeechSettings.defaultVolume;
    return value.clamp(minSpeechVolume, maxSpeechVolume).toDouble();
  }

  /// Clamps live frame capture interval into safe bounds.
  static int clampLiveCaptureIntervalSeconds(int seconds) {
    if (seconds < LiveCaptureConfig.minCaptureIntervalSeconds) {
      return LiveCaptureConfig.minCaptureIntervalSeconds;
    }
    if (seconds > LiveCaptureConfig.maxCaptureIntervalSeconds) {
      return LiveCaptureConfig.maxCaptureIntervalSeconds;
    }
    return seconds;
  }

  /// Converts persisted speech preferences into [SpeechSettings].
  SpeechSettings toSpeechSettings() {
    final trimmedLocale = speechPreferredLocale?.trim();
    final preferredLocales = <String>[
      if (trimmedLocale != null && trimmedLocale.isNotEmpty) trimmedLocale,
      for (final locale in SpeechSettings.defaultPreferredLocales)
        if (locale.toLowerCase() != trimmedLocale?.toLowerCase()) locale,
    ];
    final trimmedVoice = speechVoiceName?.trim();
    return SpeechSettings(
      preferredLocales: List<String>.unmodifiable(preferredLocales),
      preferredVoiceName: (trimmedVoice != null && trimmedVoice.isNotEmpty)
          ? trimmedVoice
          : null,
      speechRate: clampSpeechRate(speechRate),
      pitch: clampSpeechPitch(speechPitch),
      volume: clampSpeechVolume(speechVolume),
    );
  }

  /// Converts persisted live-assistance preferences into [LiveCaptureConfig].
  LiveCaptureConfig toLiveCaptureConfig() {
    return LiveCaptureConfig(
      captureInterval: Duration(
        seconds: clampLiveCaptureIntervalSeconds(liveCaptureIntervalSeconds),
      ),
      cameraQuality: liveCameraQuality,
      speechAudioFocusPolicy: liveSpeechAudioFocusPolicy,
    );
  }

  /// Resolves effective [ApiConfig], preferring a valid [customApiBaseUrl]
  /// when present and falling back to [fallback] or `ApiConfig.fromEnvironment()`.
  ApiConfig toApiConfig({
    ApiConfig? fallback,
    bool allowHttp = !kReleaseMode,
    @visibleForTesting ApiConfig Function()? fallbackFromEnvironment,
  }) {
    final validated = ApiConfig.validateCustomBaseUrl(
      customApiBaseUrl,
      allowHttp: allowHttp,
    );
    if (validated != null) {
      if (fallback == null) {
        return ApiConfig(baseUrl: validated);
      }
      return ApiConfig(
        baseUrl: validated,
        healthEndpoint: fallback.healthEndpoint,
        analyzeEndpoint: fallback.analyzeEndpoint,
        analyzeFileField: fallback.analyzeFileField,
        maxUploadSizeBytes: fallback.maxUploadSizeBytes,
        maxImageWidth: fallback.maxImageWidth,
        maxImageHeight: fallback.maxImageHeight,
        maxImagePixels: fallback.maxImagePixels,
        allowedMimeTypes: fallback.allowedMimeTypes,
        connectTimeout: fallback.connectTimeout,
        sendTimeout: fallback.sendTimeout,
        receiveTimeout: fallback.receiveTimeout,
      );
    }
    return fallback ?? (fallbackFromEnvironment ?? ApiConfig.fromEnvironment)();
  }

  AppSettings copyWith({
    ThemeMode? themeMode,
    bool? hasCompletedOnboarding,
    double? speechRate,
    double? speechPitch,
    double? speechVolume,
    String? speechPreferredLocale,
    bool clearSpeechPreferredLocale = false,
    String? speechVoiceName,
    bool clearSpeechVoiceName = false,
    int? liveCaptureIntervalSeconds,
    CameraQuality? liveCameraQuality,
    LiveSpeechAudioFocusPolicy? liveSpeechAudioFocusPolicy,
    String? customApiBaseUrl,
    bool clearCustomApiBaseUrl = false,
  }) {
    return AppSettings(
      themeMode: themeMode ?? this.themeMode,
      hasCompletedOnboarding:
          hasCompletedOnboarding ?? this.hasCompletedOnboarding,
      speechRate: speechRate ?? this.speechRate,
      speechPitch: speechPitch ?? this.speechPitch,
      speechVolume: speechVolume ?? this.speechVolume,
      speechPreferredLocale: clearSpeechPreferredLocale
          ? null
          : (speechPreferredLocale ?? this.speechPreferredLocale),
      speechVoiceName: clearSpeechVoiceName
          ? null
          : (speechVoiceName ?? this.speechVoiceName),
      liveCaptureIntervalSeconds:
          liveCaptureIntervalSeconds ?? this.liveCaptureIntervalSeconds,
      liveCameraQuality: liveCameraQuality ?? this.liveCameraQuality,
      liveSpeechAudioFocusPolicy:
          liveSpeechAudioFocusPolicy ?? this.liveSpeechAudioFocusPolicy,
      customApiBaseUrl: clearCustomApiBaseUrl
          ? null
          : (customApiBaseUrl ?? this.customApiBaseUrl),
    );
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is AppSettings &&
            other.themeMode == themeMode &&
            other.hasCompletedOnboarding == hasCompletedOnboarding &&
            other.speechRate == speechRate &&
            other.speechPitch == speechPitch &&
            other.speechVolume == speechVolume &&
            other.speechPreferredLocale == speechPreferredLocale &&
            other.speechVoiceName == speechVoiceName &&
            other.liveCaptureIntervalSeconds == liveCaptureIntervalSeconds &&
            other.liveCameraQuality == liveCameraQuality &&
            other.liveSpeechAudioFocusPolicy == liveSpeechAudioFocusPolicy &&
            other.customApiBaseUrl == customApiBaseUrl;
  }

  @override
  int get hashCode => Object.hash(
    themeMode,
    hasCompletedOnboarding,
    speechRate,
    speechPitch,
    speechVolume,
    speechPreferredLocale,
    speechVoiceName,
    liveCaptureIntervalSeconds,
    liveCameraQuality,
    liveSpeechAudioFocusPolicy,
    customApiBaseUrl,
  );
}
