import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/config/api_config.dart';
import 'package:vision_assist_app/features/settings/domain/app_settings.dart';

void main() {
  group('AppSettings.toApiConfig', () {
    test('uses valid saved HTTPS URL without invoking release-strict environment fallback', () {
      var envFallbackCalled = false;
      const settings = AppSettings(
        customApiBaseUrl: 'https://api.visionassist.app///',
      );

      final config = settings.toApiConfig(
        allowHttp: false,
        fallbackFromEnvironment: () {
          envFallbackCalled = true;
          return ApiConfig.fromEnvironment(baseUrl: '', requireHttps: true);
        },
      );

      expect(envFallbackCalled, isFalse);
      expect(config.baseUrl, 'https://api.visionassist.app');
      expect(config.healthEndpoint, '/health');
      expect(config.analyzeEndpoint, '/analyze');
      expect(config.analyzeFileField, 'file');
      expect(config.maxUploadSizeBytes, ApiConfig.defaultMaxUploadSizeBytes);
      expect(config.connectTimeout, ApiConfig.defaultConnectTimeout);
      expect(config.sendTimeout, ApiConfig.defaultSendTimeout);
      expect(config.receiveTimeout, ApiConfig.defaultReceiveTimeout);
    });

    test(
      'overrides explicit fallback baseUrl while preserving non-URL fields',
      () {
        const customFallback = ApiConfig(
          baseUrl: 'https://fallback.visionassist.app',
          healthEndpoint: '/v2/health',
          analyzeEndpoint: '/v2/analyze',
          analyzeFileField: 'image',
          maxUploadSizeBytes: 5 * 1024 * 1024,
          maxImageWidth: 4096,
          maxImageHeight: 4096,
          maxImagePixels: 16000000,
          allowedMimeTypes: <String>{'image/jpeg', 'image/png'},
          connectTimeout: Duration(seconds: 5),
          sendTimeout: Duration(seconds: 15),
          receiveTimeout: Duration(seconds: 60),
        );
        const settings = AppSettings(
          customApiBaseUrl: 'https://override.visionassist.app/',
        );

        final config = settings.toApiConfig(
          fallback: customFallback,
          allowHttp: false,
        );

        expect(config.baseUrl, 'https://override.visionassist.app');
        expect(config.healthEndpoint, '/v2/health');
        expect(config.analyzeEndpoint, '/v2/analyze');
        expect(config.analyzeFileField, 'image');
        expect(config.maxUploadSizeBytes, 5 * 1024 * 1024);
        expect(config.maxImageWidth, 4096);
        expect(config.maxImageHeight, 4096);
        expect(config.maxImagePixels, 16000000);
        expect(config.allowedMimeTypes, <String>{'image/jpeg', 'image/png'});
        expect(config.connectTimeout, const Duration(seconds: 5));
        expect(config.sendTimeout, const Duration(seconds: 15));
        expect(config.receiveTimeout, const Duration(seconds: 60));
      },
    );

    test(
      'throws when saved URL is missing and release environment URL is missing',
      () {
        const settings = AppSettings();

        expect(
          () => settings.toApiConfig(
            allowHttp: false,
            fallbackFromEnvironment: () =>
                ApiConfig.fromEnvironment(baseUrl: '', requireHttps: true),
          ),
          throwsArgumentError,
        );
      },
    );

    for (final invalidUrl in <String>[
      '',
      '   ',
      'not-a-valid-url',
      'ftp://visionassist.app',
      'https://user:pass@visionassist.app',
      'https://visionassist.app?foo=bar',
      'https://visionassist.app#frag',
    ]) {
      test(
        'throws for invalid saved URL "$invalidUrl" when release environment URL is missing',
        () {
          final settings = AppSettings(customApiBaseUrl: invalidUrl);

          expect(
            () => settings.toApiConfig(
              allowHttp: false,
              fallbackFromEnvironment: () =>
                  ApiConfig.fromEnvironment(baseUrl: '', requireHttps: true),
            ),
            throwsArgumentError,
          );
        },
      );
    }

    test('uses valid HTTPS environment fallback when saved URL is invalid or HTTP in release', () {
      for (final rejectedSaved in <String?>[
        null,
        'not-a-valid-url',
        'http://192.168.1.50:8000',
      ]) {
        final settings = AppSettings(customApiBaseUrl: rejectedSaved);

        final config = settings.toApiConfig(
          allowHttp: false,
          fallbackFromEnvironment: () => ApiConfig.fromEnvironment(
            baseUrl: 'https://env.visionassist.app',
            requireHttps: true,
          ),
        );

        expect(config.baseUrl, 'https://env.visionassist.app');
      }
    });

    test('saved HTTPS URL takes precedence over a valid HTTPS environment fallback', () {
      var envFallbackCalled = false;
      const settings = AppSettings(
        customApiBaseUrl: 'https://saved.visionassist.app',
      );

      final config = settings.toApiConfig(
        allowHttp: false,
        fallbackFromEnvironment: () {
          envFallbackCalled = true;
          return ApiConfig.fromEnvironment(
            baseUrl: 'https://env.visionassist.app',
            requireHttps: true,
          );
        },
      );

      expect(envFallbackCalled, isFalse);
      expect(config.baseUrl, 'https://saved.visionassist.app');
    });

    test('preserves debug emulator fallback and allows HTTP overrides in debug configuration', () {
      const defaultSettings = AppSettings();
      final defaultConfig = defaultSettings.toApiConfig(
        allowHttp: true,
        fallbackFromEnvironment: () =>
            ApiConfig.fromEnvironment(baseUrl: '', requireHttps: false),
      );
      expect(defaultConfig.baseUrl, ApiConfig.defaultEmulatorBaseUrl);

      const httpSettings = AppSettings(
        customApiBaseUrl: 'http://192.168.1.25:8000/',
      );
      final httpConfig = httpSettings.toApiConfig(allowHttp: true);
      expect(httpConfig.baseUrl, 'http://192.168.1.25:8000');
    });

    test(
      'release configuration never falls back to debug emulator HTTP URL',
      () {
        for (final savedUrl in <String?>[
          null,
          ApiConfig.defaultEmulatorBaseUrl,
        ]) {
          for (final envUrl in <String>['', ApiConfig.defaultEmulatorBaseUrl]) {
            final settings = AppSettings(customApiBaseUrl: savedUrl);

            expect(
              () => settings.toApiConfig(
                allowHttp: false,
                fallbackFromEnvironment: () => ApiConfig.fromEnvironment(
                  baseUrl: envUrl,
                  requireHttps: true,
                ),
              ),
              throwsArgumentError,
            );
          }
        }
      },
    );
  });
}
