import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/config/api_config.dart';
import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/core/network/dio_client.dart';
import 'package:vision_assist_app/features/analysis/data/analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/data/dio_analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';
import 'package:vision_assist_app/shared/models/module_status.dart';

typedef _AdapterHandler = Future<ResponseBody> Function(
  RequestOptions options,
  List<int> requestBodyBytes,
);

class _MockHttpClientAdapter implements HttpClientAdapter {
  _MockHttpClientAdapter(this._handler);

  final _AdapterHandler _handler;
  RequestOptions? lastOptions;
  List<int> lastBodyBytes = const [];

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    lastOptions = options;
    final bytes = <int>[];
    if (requestStream != null) {
      await for (final chunk in requestStream) {
        bytes.addAll(chunk);
      }
    }
    lastBodyBytes = bytes;
    return _handler(options, bytes);
  }

  @override
  void close({bool force = false}) {}
}

ResponseBody _jsonResponse(
  Object body, {
  int statusCode = 200,
  Map<String, List<String>>? headers,
}) {
  final mergedHeaders = <String, List<String>>{
    Headers.contentTypeHeader: <String>[Headers.jsonContentType],
    ...?headers,
  };
  return ResponseBody.fromString(
    jsonEncode(body),
    statusCode,
    headers: mergedHeaders,
  );
}

Map<String, dynamic> _validAnalyzePayload({String status = 'success'}) {
  return <String, dynamic>{
    'request_id': 'req-xyz',
    'status': status,
    'message': 'Completed.',
    'image': <String, dynamic>{'format': 'JPEG', 'width': 640, 'height': 480},
    'analysis': <String, dynamic>{
      'objects': <dynamic>[],
      'recognized_text': <dynamic>[],
      'depth': null,
      'context': null,
      'scene_description': status == 'success'
          ? 'A quiet street is visible.'
          : null,
    },
    'module_status': <String, dynamic>{
      'object_detection': <String, dynamic>{'status': 'success', 'error': null},
      'ocr': <String, dynamic>{'status': 'success', 'error': null},
      'depth_estimation': <String, dynamic>{'status': 'success', 'error': null},
      'context_fusion': <String, dynamic>{'status': 'success', 'error': null},
      'vlm': <String, dynamic>{
        'status': status == 'success' ? 'success' : 'error',
        'error': status == 'success' ? null : 'VLM failed.',
      },
    },
    'timings_ms': <String, dynamic>{
      'object_detection_ms': 100.0,
      'ocr_ms': 200.0,
      'depth_estimation_ms': 300.0,
      'depth_postprocess_ms': 10.0,
      'object_depth_association_ms': 1.0,
      'context_fusion_ms': 0.5,
      'vlm_ms': status == 'success' ? 400.0 : null,
      'total_analysis_ms': 1011.5,
    },
  };
}

void main() {
  late Directory tempDir;
  late File sampleImageFile;
  late ApiConfig config;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('visionassist_repo_test_');
    sampleImageFile = File('${tempDir.path}${Platform.pathSeparator}test.jpg')
      ..writeAsBytesSync(<int>[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]);
    config = const ApiConfig(
      maxUploadSizeBytes: 1024,
      maxImageWidth: 8192,
      maxImageHeight: 8192,
      maxImagePixels: 25000000,
    );
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  DioAnalysisRepository buildRepo(
    _AdapterHandler handler, {
    _MockHttpClientAdapter Function(_AdapterHandler)? wrapAdapter,
  }) {
    final adapter = wrapAdapter != null
        ? wrapAdapter(handler)
        : _MockHttpClientAdapter(handler);
    final dio = DioClientFactory.create(config, httpClientAdapter: adapter);
    return DioAnalysisRepository(dio: dio, config: config);
  }

  ImageInput validInput({String? mimeType = 'image/jpeg', int? sizeBytes}) {
    return ImageInput(
      filePath: sampleImageFile.path,
      fileName: 'test.jpg',
      mimeType: mimeType,
      sizeBytes: sizeBytes,
      source: ImageSourceType.camera,
    );
  }

  group('DioAnalysisRepository', () {
    test('1. checkHealth returns HealthResponse on 200', () async {
      final repo = buildRepo((_, _) async {
        return _jsonResponse(<String, dynamic>{
          'status': 'healthy',
          'service': 'VisionAssist Backend',
          'version': '0.1.0',
        });
      });

      final health = await repo.checkHealth();
      expect(
        health,
        const HealthResponse(
          status: 'healthy',
          service: 'VisionAssist Backend',
          version: '0.1.0',
        ),
      );
    });

    test(
      '2. analyzeImage uploads multipart field "file" and parses 200 success',
      () async {
        late _MockHttpClientAdapter adapter;
        final dio = DioClientFactory.create(
          config,
          httpClientAdapter: adapter = _MockHttpClientAdapter((_, _) async {
            return _jsonResponse(_validAnalyzePayload(status: 'success'));
          }),
        );
        final repo = DioAnalysisRepository(dio: dio, config: config);

        final result = await repo.analyzeImage(validInput());

        expect(result.status, AnalyzeOverallStatus.success);
        expect(result.analysis.sceneDescription, 'A quiet street is visible.');
        expect(adapter.lastOptions?.path, '/analyze');
        expect(adapter.lastOptions?.method, 'POST');
        final bodyText = utf8.decode(
          adapter.lastBodyBytes,
          allowMalformed: true,
        );
        expect(bodyText, contains('name="file"'));
        expect(bodyText, contains('filename="test.jpg"'));
      },
    );

    test(
      '3. analyzeImage parses 200 partial_success without throwing',
      () async {
        final repo = buildRepo((_, _) async {
          return _jsonResponse(_validAnalyzePayload(status: 'partial_success'));
        });

        final result = await repo.analyzeImage(validInput());

        expect(result.status, AnalyzeOverallStatus.partialSuccess);
        expect(result.moduleStatus.vlm.status, ModuleRunStatus.error);
        expect(result.analysis.sceneDescription, isNull);
      },
    );

    test(
      '4. analyzeImage preserves HTTP 200 when overall status is error',
      () async {
        final repo = buildRepo((_, _) async {
          return _jsonResponse(_validAnalyzePayload(status: 'error'));
        });

        final result = await repo.analyzeImage(validInput());

        expect(result.status, AnalyzeOverallStatus.error);
        expect(result.requestId, 'req-xyz');
      },
    );

    for (final errorCase
        in <
          ({
            int status,
            String code,
            String message,
            Map<String, List<String>>? headers,
            Duration? retryAfter,
          })
        >[
          (
            status: 400,
            code: 'invalid_image',
            message: 'Uploaded file is corrupted or not a valid image.',
            headers: null,
            retryAfter: null,
          ),
          (
            status: 413,
            code: 'payload_too_large',
            message:
                'Uploaded image exceeds the maximum allowed size of 10 MB.',
            headers: null,
            retryAfter: null,
          ),
          (
            status: 415,
            code: 'unsupported_media_type',
            message: 'Unsupported content type.',
            headers: null,
            retryAfter: null,
          ),
          (
            status: 500,
            code: 'internal_server_error',
            message: 'An unexpected internal error occurred.',
            headers: null,
            retryAfter: null,
          ),
          (
            status: 503,
            code: 'service_busy',
            message:
                'Analysis service is currently busy. Please retry shortly.',
            headers: <String, List<String>>{
              'retry-after': <String>['5'],
              'x-request-id': <String>['req-503'],
            },
            retryAfter: const Duration(seconds: 5),
          ),
        ]) {
      test(
        'maps HTTP ${errorCase.status} (${errorCase.code}) to HttpApiException',
        () async {
          final repo = buildRepo((_, _) async {
            return _jsonResponse(
              <String, dynamic>{
                'request_id': errorCase.status == 503
                    ? null
                    : 'req-err-${errorCase.status}',
                'status': 'error',
                'error_code': errorCase.code,
                'message': errorCase.message,
              },
              statusCode: errorCase.status,
              headers: errorCase.headers,
            );
          });

          await expectLater(
            () => repo.analyzeImage(validInput()),
            throwsA(
              isA<HttpApiException>()
                  .having((e) => e.statusCode, 'statusCode', errorCase.status)
                  .having((e) => e.errorCode, 'errorCode', errorCase.code)
                  .having((e) => e.message, 'message', errorCase.message)
                  .having(
                    (e) => e.requestId,
                    'requestId',
                    errorCase.status == 503
                        ? 'req-503'
                        : 'req-err-${errorCase.status}',
                  )
                  .having(
                    (e) => e.retryAfter,
                    'retryAfter',
                    errorCase.retryAfter,
                  ),
            ),
          );
        },
      );
    }

    test('10. throws InvalidResponseException on malformed JSON', () async {
      final repo = buildRepo((_, _) async {
        return ResponseBody.fromString(
          '{not valid json',
          200,
          headers: <String, List<String>>{
            Headers.contentTypeHeader: <String>[Headers.jsonContentType],
          },
        );
      });

      await expectLater(
        repo.checkHealth,
        throwsA(isA<InvalidResponseException>()),
      );
    });

    test(
      '11. throws InvalidResponseException on missing required response fields',
      () async {
        final repo = buildRepo((_, _) async {
          return _jsonResponse(<String, dynamic>{'status': 'healthy'});
        });

        await expectLater(
          repo.checkHealth,
          throwsA(isA<InvalidResponseException>()),
        );
      },
    );

    test(
      '12. maps network connection failure to NetworkConnectionException',
      () async {
        final repo = buildRepo((options, _) async {
          throw DioException.connectionError(
            requestOptions: options,
            reason: 'Connection refused',
          );
        });

        await expectLater(
          repo.checkHealth,
          throwsA(isA<NetworkConnectionException>()),
        );
      },
    );

    test(
      '13. maps connection timeout to RequestTimeoutException(connect)',
      () async {
        final repo = buildRepo((options, _) async {
          throw DioException.connectionTimeout(
            timeout: config.connectTimeout,
            requestOptions: options,
          );
        });

        await expectLater(
          repo.checkHealth,
          throwsA(
            isA<RequestTimeoutException>().having(
              (e) => e.timeoutType,
              'timeoutType',
              RequestTimeoutType.connect,
            ),
          ),
        );
      },
    );

    test(
      '14. maps receive timeout to RequestTimeoutException(receive)',
      () async {
        final repo = buildRepo((options, _) async {
          throw DioException.receiveTimeout(
            timeout: config.receiveTimeout,
            requestOptions: options,
          );
        });

        await expectLater(
          () => repo.analyzeImage(validInput()),
          throwsA(
            isA<RequestTimeoutException>().having(
              (e) => e.timeoutType,
              'timeoutType',
              RequestTimeoutType.receive,
            ),
          ),
        );
      },
    );

    test('15. rejects empty image file before upload', () async {
      final emptyFile = File(
        '${tempDir.path}${Platform.pathSeparator}empty.jpg',
      )..writeAsBytesSync(const <int>[]);
      final repo = buildRepo((_, _) async {
        fail('Should not hit network for empty image');
      });

      await expectLater(
        () => repo.analyzeImage(
          ImageInput(
            filePath: emptyFile.path,
            fileName: 'empty.jpg',
            mimeType: 'image/jpeg',
            source: ImageSourceType.gallery,
          ),
        ),
        throwsA(
          isA<RequestValidationException>().having(
            (e) => e.errorCode,
            'errorCode',
            'empty_file',
          ),
        ),
      );
    });

    test('16. rejects unsupported MIME type before upload', () async {
      final repo = buildRepo((_, _) async {
        fail('Should not hit network for unsupported MIME type');
      });

      await expectLater(
        () => repo.analyzeImage(validInput(mimeType: 'image/gif')),
        throwsA(
          isA<RequestValidationException>().having(
            (e) => e.errorCode,
            'errorCode',
            'unsupported_media_type',
          ),
        ),
      );
    });

    test('17. rejects oversized image before upload', () async {
      final oversizedFile = File(
        '${tempDir.path}${Platform.pathSeparator}large.jpg',
      )..writeAsBytesSync(List<int>.filled(2048, 1));
      final repo = buildRepo((_, _) async {
        fail('Should not hit network for oversized image');
      });

      await expectLater(
        () => repo.analyzeImage(
          ImageInput(
            filePath: oversizedFile.path,
            fileName: 'large.jpg',
            mimeType: 'image/jpeg',
            source: ImageSourceType.camera,
          ),
        ),
        throwsA(
          isA<RequestValidationException>().having(
            (e) => e.errorCode,
            'errorCode',
            'payload_too_large',
          ),
        ),
      );
    });

    test('18. rejects missing image file before upload', () async {
      final repo = buildRepo((_, _) async {
        fail('Should not hit network for missing image file');
      });

      await expectLater(
        () => repo.analyzeImage(
          ImageInput(
            filePath:
                '${tempDir.path}${Platform.pathSeparator}does_not_exist.jpg',
            fileName: 'does_not_exist.jpg',
            mimeType: 'image/jpeg',
            source: ImageSourceType.gallery,
          ),
        ),
        throwsA(
          isA<RequestValidationException>().having(
            (e) => e.errorCode,
            'errorCode',
            'missing_file',
          ),
        ),
      );
    });

    test('19. does not send a request when already cancelled', () async {
      var requests = 0;
      final repo = buildRepo((_, _) async {
        requests++;
        return _jsonResponse(_validAnalyzePayload());
      });
      final cancelToken = CancelToken()..cancel();

      await expectLater(
        repo.analyzeImage(validInput(), cancelToken: cancelToken),
        throwsA(isA<RequestCancelledException>()),
      );
      expect(requests, 0);
    });

    test('20. reports cancellation even if the image was deleted', () async {
      final repo = buildRepo((_, _) async {
        fail('Should not hit network after cancellation');
      });
      final input = validInput();
      final cancelToken = CancelToken()..cancel();
      sampleImageFile.deleteSync();

      await expectLater(
        repo.analyzeImage(input, cancelToken: cancelToken),
        throwsA(isA<RequestCancelledException>()),
      );
    });

    test('21. cancels an in-flight request without retrying', () async {
      var requests = 0;
      final requestStarted = Completer<void>();
      final response = Completer<ResponseBody>();
      final repo = buildRepo((_, _) {
        requests++;
        requestStarted.complete();
        return response.future;
      });
      final cancelToken = CancelToken();

      final expectation = expectLater(
        repo.analyzeImage(validInput(), cancelToken: cancelToken),
        throwsA(isA<RequestCancelledException>()),
      );
      await requestStarted.future;
      cancelToken.cancel();
      await expectation;

      // A late response must not revive or resubmit the request.
      response.complete(_jsonResponse(_validAnalyzePayload()));
      await pumpEventQueue();
      expect(requests, 1);
    });

    test('22. completes normally when the token is not cancelled', () async {
      late _MockHttpClientAdapter adapter;
      final repo = buildRepo(
        (_, _) async => _jsonResponse(_validAnalyzePayload()),
        wrapAdapter: (handler) => adapter = _MockHttpClientAdapter(handler),
      );
      final cancelToken = CancelToken();

      final result = await repo.analyzeImage(
        validInput(),
        cancelToken: cancelToken,
      );

      expect(result.status, AnalyzeOverallStatus.success);
      expect(adapter.lastOptions?.cancelToken, same(cancelToken));
    });

    test('23. wraps FileSystemException from upload stream as RequestValidationException', () async {
      final repo = buildRepo((options, _) async {
        throw DioException(
          requestOptions: options,
          type: DioExceptionType.unknown,
          error: const FileSystemException('Permission denied'),
        );
      });

      await expectLater(
        () => repo.analyzeImage(validInput()),
        throwsA(
          isA<RequestValidationException>().having(
            (e) => e.errorCode,
            'errorCode',
            'unreadable_file',
          ),
        ),
      );
    });

    test('24. treats stream FileSystemException as cancellation when token is cancelled', () async {
      final cancelToken = CancelToken();
      final repo = buildRepo((options, _) async {
        cancelToken.cancel('Stopped live session');
        throw DioException(
          requestOptions: options,
          type: DioExceptionType.unknown,
          error: const FileSystemException('File deleted during stop'),
        );
      });

      await expectLater(
        () => repo.analyzeImage(validInput(), cancelToken: cancelToken),
        throwsA(isA<RequestCancelledException>()),
      );
    });

    test(
      '25. rejects directory paths safely within ApiException hierarchy',
      () async {
        final repo = buildRepo((_, _) async {
          fail('Should not hit network for a directory path');
        });

        await expectLater(
          () => repo.analyzeImage(
            ImageInput(
              filePath: tempDir.path,
              fileName: 'dir.jpg',
              mimeType: 'image/jpeg',
              source: ImageSourceType.gallery,
            ),
          ),
          throwsA(isA<RequestValidationException>()),
        );
      },
    );
  });

  group('Riverpod analysis providers', () {
    test('provides AnalysisRepository and supports mock override', () async {
      final defaultContainer = ProviderContainer();
      addTearDown(defaultContainer.dispose);
      expect(
        defaultContainer.read(analysisRepositoryProvider),
        isA<DioAnalysisRepository>(),
      );

      final fakeRepo = _FakeAnalysisRepository();
      final overriddenContainer = ProviderContainer(
        overrides: [analysisRepositoryProvider.overrideWithValue(fakeRepo)],
      );
      addTearDown(overriddenContainer.dispose);

      final health = await overriddenContainer
          .read(analysisRepositoryProvider)
          .checkHealth();
      expect(health.status, 'healthy');
    });
  });
}

class _FakeAnalysisRepository implements AnalysisRepository {
  @override
  Future<HealthResponse> checkHealth() async {
    return const HealthResponse(
      status: 'healthy',
      service: 'VisionAssist Backend',
      version: '0.1.0',
    );
  }

  @override
  Future<AnalyzeResponse> analyzeImage(
    ImageInput input, {
    CancelToken? cancelToken,
  }) {
    throw UnimplementedError();
  }
}
