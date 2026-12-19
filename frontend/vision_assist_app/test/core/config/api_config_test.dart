import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/config/api_config.dart';

void main() {
  group('ApiConfig', () {
    test(
      'provides Android emulator default URL and expected endpoints/limits',
      () {
        final config = ApiConfig.fromEnvironment();

        expect(config.baseUrl, 'http://10.0.2.2:8000');
        expect(config.normalizedBaseUrl, 'http://10.0.2.2:8000');
        expect(config.healthEndpoint, '/health');
        expect(config.analyzeEndpoint, '/analyze');
        expect(config.analyzeFileField, 'file');
        expect(config.healthUri.toString(), 'http://10.0.2.2:8000/health');
        expect(config.analyzeUri.toString(), 'http://10.0.2.2:8000/analyze');

        expect(config.maxUploadSizeBytes, 10 * 1024 * 1024);
        expect(config.maxImageWidth, 8192);
        expect(config.maxImageHeight, 8192);
        expect(config.maxImagePixels, 25000000);
        expect(
          config.allowedMimeTypes,
          containsAll(<String>[
            'image/jpeg',
            'image/jpg',
            'image/png',
            'image/webp',
          ]),
        );

        expect(config.connectTimeout, const Duration(seconds: 10));
        expect(config.sendTimeout, const Duration(seconds: 30));
        expect(config.receiveTimeout, const Duration(seconds: 210));
      },
    );

    test('supports custom LAN base URL and normalizes trailing slashes', () {
      final lanConfig = ApiConfig.fromEnvironment(
        baseUrl: 'http://192.168.1.50:8000///',
        requireHttps: false,
      );

      expect(lanConfig.normalizedBaseUrl, 'http://192.168.1.50:8000');
      expect(lanConfig.healthUri.toString(), 'http://192.168.1.50:8000/health');
      expect(
        lanConfig.analyzeUri.toString(),
        'http://192.168.1.50:8000/analyze',
      );
    });
    test('empty debug URL uses emulator default', () {
      final config = ApiConfig.fromEnvironment(
        baseUrl: '',
        requireHttps: false,
      );

      expect(config.baseUrl, ApiConfig.defaultEmulatorBaseUrl);
    });

    for (final url in ['', '   ', 'http://10.0.2.2:8000']) {
      test('release rejects invalid URL: "$url"', () {
        expect(
          () => ApiConfig.fromEnvironment(baseUrl: url, requireHttps: true),
          throwsArgumentError,
        );
      });
    }

    test('release accepts HTTPS URL', () {
      final config = ApiConfig.fromEnvironment(
        baseUrl: 'https://example.com',
        requireHttps: true,
      );

      expect(config.baseUrl, 'https://example.com');
    });

    for (final url in ['ftp://example.com', 'https://', 'invalid']) {
      test('rejects unsupported or malformed URL: $url', () {
        expect(
          () => ApiConfig.fromEnvironment(baseUrl: url),
          throwsArgumentError,
        );
      });
    }

    test(
      'validates custom backend URLs and enforces HTTPS when disallowed',
      () {
        expect(ApiConfig.validateCustomBaseUrl(null, allowHttp: true), isNull);
        expect(ApiConfig.validateCustomBaseUrl('  ', allowHttp: true), isNull);
        expect(
          ApiConfig.validateCustomBaseUrl('ftp://host:8000', allowHttp: true),
          isNull,
        );
        expect(
          ApiConfig.validateCustomBaseUrl('http://', allowHttp: true),
          isNull,
        );
        expect(
          ApiConfig.validateCustomBaseUrl(
            'http://192.168.1.50:8000///',
            allowHttp: true,
          ),
          'http://192.168.1.50:8000',
        );
        expect(
          ApiConfig.validateCustomBaseUrl(
            'http://192.168.1.50:8000',
            allowHttp: false,
          ),
          isNull,
        );
        expect(
          ApiConfig.validateCustomBaseUrl(
            'https://vision.example.com/',
            allowHttp: false,
          ),
          'https://vision.example.com',
        );
      },
    );
  });
}
