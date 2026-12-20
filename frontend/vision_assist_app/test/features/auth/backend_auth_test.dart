import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:vision_assist_app/core/config/api_config.dart';
import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/core/network/dio_client.dart';
import 'package:vision_assist_app/features/analysis/data/dio_analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/auth/data/auth_repository.dart';
import 'package:vision_assist_app/features/auth/data/secure_credential_store.dart';
import 'package:vision_assist_app/features/auth/providers/backend_auth_provider.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_capture_config.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_controller.dart';
import 'package:vision_assist_app/features/settings/providers/settings_providers.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';

import '../analysis/analysis_fixtures.dart';
import '../image_acquisition/fakes.dart';

typedef _AdapterHandler = Future<ResponseBody> Function(
  RequestOptions options,
  List<int> bodyBytes,
);

class _MockAdapter implements HttpClientAdapter {
  _MockAdapter(this._handler);

  final _AdapterHandler _handler;

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    final bytes = <int>[];
    if (requestStream != null) {
      await for (final chunk in requestStream) {
        bytes.addAll(chunk);
      }
    }
    if (options.cancelToken?.isCancelled ?? false) {
      throw DioException.requestCancelled(
        requestOptions: options,
        reason: 'cancelled',
      );
    }
    return _handler(options, bytes);
  }

  @override
  void close({bool force = false}) {}
}

ResponseBody _jsonResponse(
  int statusCode,
  Map<String, dynamic> body, {
  Map<String, List<String>> headers = const {},
}) {
  return ResponseBody.fromString(
    jsonEncode(body),
    statusCode,
    headers: <String, List<String>>{
      Headers.contentTypeHeader: <String>[Headers.jsonContentType],
      ...headers,
    },
  );
}

class _FakeAuthRepository implements AuthRepository {
  int callCount = 0;
  Future<AuthSessionToken> Function(String credential)? onCreateSession;

  @override
  Future<AuthSessionToken> createSession({
    required String pairingCredential,
    String? deviceId,
  }) async {
    callCount++;
    final handler = onCreateSession;
    if (handler != null) {
      return handler(pairingCredential);
    }
    return AuthSessionToken(
      token: 'token-$callCount',
      expiresAt: DateTime.now().toUtc().add(const Duration(minutes: 15)),
    );
  }
}

class _CountingPeriodicTimer implements Timer {
  _CountingPeriodicTimer(this.callback);
  final void Function(Timer timer) callback;
  bool _active = true;
  int _tick = 0;

  @override
  bool get isActive => _active;

  @override
  int get tick => _tick;

  void fire() {
    if (!_active) return;
    _tick++;
    callback(this);
  }

  @override
  void cancel() {
    _active = false;
  }
}

class _FakeDelayTimer implements Timer {
  _FakeDelayTimer(this.delay, this.callback);
  final Duration delay;
  final void Function() callback;
  bool _active = true;

  @override
  bool get isActive => _active;

  @override
  int get tick => 0;

  void fire() {
    if (!_active) return;
    _active = false;
    callback();
  }

  @override
  void cancel() {
    _active = false;
  }
}

class _LiveCameraStub extends FakeCameraGateway {
  _LiveCameraStub(this.paths);
  final List<String> paths;
  int _index = 0;

  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async {
    lastOpenedQuality = quality;
    return _LiveCameraSessionStub(() => paths[(_index++) % paths.length]);
  }
}

class _LiveCameraSessionStub implements CameraSession {
  _LiveCameraSessionStub(this._nextPath);
  final String Function() _nextPath;

  @override
  Widget buildPreview() => const SizedBox(key: Key('live-preview'));

  @override
  Future<String> capture() async => _nextPath();

  @override
  Future<void> dispose() async {}
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory tempDir;

  setUp(() async {
    SharedPreferences.setMockInitialValues(<String, Object>{});
    tempDir = await Directory.systemTemp.createTemp('vision_assist_auth_test_');
  });

  tearDown(() async {
    if (await tempDir.exists()) {
      await tempDir.delete(recursive: true);
    }
  });

  Future<ImageInput> writeSampleJpeg([String name = 'sample.jpg']) async {
    final file = File('${tempDir.path}/$name');
    await file.writeAsBytes(<int>[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]);
    return ImageInput(
      filePath: file.path,
      fileName: name,
      mimeType: 'image/jpeg',
      sizeBytes: 6,
      source: ImageSourceType.camera,
    );
  }

  group('DioAuthRepository', () {
    test('exchanges pairing credential for session token cleanly', () async {
      late RequestOptions captured;
      final config = ApiConfig(baseUrl: 'https://api.example.com');
      final dio = DioClientFactory.create(
        config,
        httpClientAdapter: _MockAdapter((options, _) async {
          captured = options;
          return _jsonResponse(200, <String, dynamic>{
            'access_token': 'header.payload.sig',
            'token_type': 'bearer',
            'expires_in': 900,
          });
        }),
      );
      final repo = DioAuthRepository(config: config, dio: dio);

      final session = await repo.createSession(
        pairingCredential: 'valid-secret-credential',
      );
      expect(captured.path, 'https://api.example.com/auth/session');
      expect(captured.data, <String, dynamic>{
        'pairing_credential': 'valid-secret-credential',
      });
      expect(session.token, 'header.payload.sig');
      expect(session.isExpiringSoon(), isFalse);
      expect(session.toString(), isNot(contains('header.payload.sig')));
    });

    test('maps 401 and 429 rate-limit errors cleanly', () async {
      final config = ApiConfig(baseUrl: 'https://api.example.com');
      final dio = DioClientFactory.create(
        config,
        httpClientAdapter: _MockAdapter((options, _) async {
          return _jsonResponse(
            429,
            <String, dynamic>{
              'status': 'error',
              'error_code': 'rate_limit_exceeded',
              'message': 'Too many authentication attempts.',
              'request_id': 'req-rl-1',
            },
            headers: const <String, List<String>>{
              'retry-after': <String>['30'],
              'x-request-id': <String>['req-rl-1'],
            },
          );
        }),
      );
      final repo = DioAuthRepository(config: config, dio: dio);

      await expectLater(
        () => repo.createSession(pairingCredential: 'valid-secret-credential'),
        throwsA(
          isA<HttpApiException>()
              .having((e) => e.statusCode, 'statusCode', 429)
              .having((e) => e.errorCode, 'errorCode', 'rate_limit_exceeded')
              .having(
                (e) => e.retryAfter,
                'retryAfter',
                const Duration(seconds: 30),
              ),
        ),
      );
    });
  });

  group('MethodChannelSecureCredentialStore', () {
    test('uses Android Keystore channel on Android', () async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      const channelName = 'com.visionassist.vision_assist_app/secure_storage';
      const channel = MethodChannel(channelName);
      final calls = <MethodCall>[];
      final backing = <String, String>{};

      messenger.setMockMethodCallHandler(channel, (MethodCall call) async {
        calls.add(call);
        final args = Map<String, dynamic>.from(call.arguments as Map);
        final key = args['key'] as String;
        switch (call.method) {
          case 'write':
            backing[key] = args['value'] as String;
            return null;
          case 'read':
            return backing[key];
          case 'delete':
            backing.remove(key);
            return null;
        }
        return null;
      });
      addTearDown(() {
        debugDefaultTargetPlatformOverride = null;
        messenger.setMockMethodCallHandler(channel, null);
      });

      final store = MethodChannelSecureCredentialStore(channel: channel);
      await store.writePairingCredential('  secret-pairing-value  ');
      expect(await store.readPairingCredential(), 'secret-pairing-value');
      await store.deletePairingCredential();
      expect(await store.readPairingCredential(), isNull);
      expect(calls.map((c) => c.method).toList(), [
        'write',
        'read',
        'delete',
        'read',
      ]);
    });
  });

  group('BackendAuthController', () {
    test(
      'coalesces concurrent token refreshes into one session call',
      () async {
        final prefs = await SharedPreferences.getInstance();
        final store = MemorySecureCredentialStore();
        await store.writePairingCredential('pairing-secret-12345');

        final completer = Completer<AuthSessionToken>();
        final fakeAuthRepo = _FakeAuthRepository()
          ..onCreateSession = (_) => completer.future;

        final container = ProviderContainer(
          overrides: [
            sharedPreferencesProvider.overrideWithValue(prefs),
            secureCredentialStoreProvider.overrideWithValue(store),
            authRepositoryProvider.overrideWithValue(fakeAuthRepo),
          ],
        );
        addTearDown(container.dispose);

        final controller = container.read(backendAuthProvider.notifier);
        final f1 = controller.getValidAccessToken();
        final f2 = controller.getValidAccessToken();
        await Future<void>.delayed(Duration.zero);

        expect(fakeAuthRepo.callCount, 1);
        completer.complete(
          AuthSessionToken(
            token: 'minted-jwt-1',
            expiresAt: DateTime.now().toUtc().add(const Duration(minutes: 15)),
          ),
        );

        expect(await f1, 'minted-jwt-1');
        expect(await f2, 'minted-jwt-1');
        expect(container.read(backendAuthProvider).hasActiveSession, isTrue);

        // Reuses cached token on subsequent call before expiry leeway.
        expect(await controller.getValidAccessToken(), 'minted-jwt-1');
        expect(fakeAuthRepo.callCount, 1);
      },
    );

    test('configurePairingCredential validates before saving and invalidates on URL change', () async {
      final prefs = await SharedPreferences.getInstance();
      final store = MemorySecureCredentialStore();
      final fakeAuthRepo = _FakeAuthRepository()
        ..onCreateSession = (cred) async {
          if (cred != 'good-secret') {
            throw const HttpApiException(
              statusCode: 401,
              errorCode: 'unauthorized',
              message: 'Invalid pairing credential.',
            );
          }
          return AuthSessionToken(
            token: 'token-valid',
            expiresAt: DateTime.now().toUtc().add(const Duration(minutes: 15)),
          );
        };

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          secureCredentialStoreProvider.overrideWithValue(store),
          authRepositoryProvider.overrideWithValue(fakeAuthRepo),
        ],
      );
      addTearDown(container.dispose);

      final controller = container.read(backendAuthProvider.notifier);
      await expectLater(
        () => controller.configurePairingCredential('wrong-secret'),
        throwsA(isA<HttpApiException>()),
      );
      expect(await store.readPairingCredential(), isNull);
      expect(container.read(backendAuthProvider).hasPairingCredential, isFalse);

      await controller.configurePairingCredential('good-secret');
      expect(await store.readPairingCredential(), 'good-secret');
      expect(container.read(backendAuthProvider).hasActiveSession, isTrue);
      expect(fakeAuthRepo.callCount, 2);

      // Changing backend URL clears cached session token and forces fresh mint.
      await container
          .read(appSettingsProvider.notifier)
          .setCustomApiBaseUrl('https://other-backend.example.com');
      expect(
        await container
            .read(backendAuthProvider.notifier)
            .getValidAccessToken(),
        'token-valid',
      );
      expect(fakeAuthRepo.callCount, 3);
    });

    test('proactively refreshes tokens within 30s expiry window', () {
      final now = DateTime.utc(2026, 12, 20, 12, 0, 0);
      final expiringSoon = AuthSessionToken(
        token: 't1',
        expiresAt: now.add(const Duration(seconds: 25)),
      );
      final fresh = AuthSessionToken(
        token: 't2',
        expiresAt: now.add(const Duration(seconds: 60)),
      );
      expect(expiringSoon.isExpiringSoon(now: now), isTrue);
      expect(fresh.isExpiringSoon(now: now), isFalse);
    });
  });

  group('DioAnalysisRepository bearer auth & retry bounds', () {
    test('retries once with fresh FormData on 401 and succeeds', () async {
      final image = await writeSampleJpeg();
      final sentAuthHeaders = <String?>[];
      final sentBodySizes = <int>[];
      var refreshCalls = 0;

      final config = ApiConfig(baseUrl: 'https://api.example.com');
      final dio = DioClientFactory.create(
        config,
        httpClientAdapter: _MockAdapter((options, bodyBytes) async {
          sentAuthHeaders.add(options.headers['Authorization'] as String?);
          sentBodySizes.add(bodyBytes.length);
          if (sentAuthHeaders.length == 1) {
            return _jsonResponse(401, <String, dynamic>{
              'status': 'error',
              'error_code': 'unauthorized',
              'message': 'Session expired.',
            });
          }
          return _jsonResponse(200, successJson());
        }),
      );

      final repo = DioAnalysisRepository(
        dio: dio,
        config: config,
        tokenProvider: ({bool forceRefresh = false}) async {
          if (forceRefresh) {
            refreshCalls++;
            return 'fresh-token';
          }
          return 'expired-token';
        },
      );

      final result = await repo.analyzeImage(image);
      expect(result.status, AnalyzeOverallStatus.success);
      expect(refreshCalls, 1);
      expect(sentAuthHeaders, ['Bearer expired-token', 'Bearer fresh-token']);
      // Fresh FormData rebuilt for retry (identical non-empty multipart bytes).
      expect(sentBodySizes, hasLength(2));
      expect(sentBodySizes[0], greaterThan(0));
      expect(sentBodySizes[1], sentBodySizes[0]);
    });

    test(
      'stops after single retry when 401 persists (no retry loop)',
      () async {
        final image = await writeSampleJpeg();
        var attempts = 0;
        final config = ApiConfig(baseUrl: 'https://api.example.com');
        final dio = DioClientFactory.create(
          config,
          httpClientAdapter: _MockAdapter((options, _) async {
            attempts++;
            return _jsonResponse(401, <String, dynamic>{
              'status': 'error',
              'error_code': 'unauthorized',
              'message': 'Invalid credentials.',
            });
          }),
        );

        final repo = DioAnalysisRepository(
          dio: dio,
          config: config,
          tokenProvider: ({bool forceRefresh = false}) async =>
              forceRefresh ? 'still-invalid-token' : 'old-token',
        );

        await expectLater(
          () => repo.analyzeImage(image),
          throwsA(
            isA<HttpApiException>().having(
              (e) => e.statusCode,
              'statusCode',
              401,
            ),
          ),
        );
        expect(attempts, 2);
      },
    );

    test(
      'honors CancelToken during pending token lookup before upload',
      () async {
        final image = await writeSampleJpeg();
        var networkCalls = 0;
        final tokenGate = Completer<String?>();
        final cancelToken = CancelToken();

        final config = ApiConfig(baseUrl: 'https://api.example.com');
        final dio = DioClientFactory.create(
          config,
          httpClientAdapter: _MockAdapter((options, _) async {
            networkCalls++;
            return _jsonResponse(200, successJson());
          }),
        );

        final repo = DioAnalysisRepository(
          dio: dio,
          config: config,
          tokenProvider: ({bool forceRefresh = false}) => tokenGate.future,
        );

        final future = repo.analyzeImage(image, cancelToken: cancelToken);
        await Future<void>.delayed(Duration.zero);
        cancelToken.cancel('user left');
        tokenGate.complete('token-after-cancel');

        await expectLater(future, throwsA(isA<RequestCancelledException>()));
        expect(networkCalls, 0);
      },
    );
  });

  group('LiveAssistance auth continuity & failure handling', () {
    Future<LiveAnalysisState> waitForLiveAnalysisAfter(
      ProviderContainer container,
      FutureOr<void> Function() action,
      bool Function(LiveAnalysisState state) predicate, {
      Duration timeout = const Duration(seconds: 5),
    }) async {
      final completer = Completer<LiveAnalysisState>();
      final subscription = container.listen<LiveAnalysisState>(
        liveAnalysisProvider,
        (_, next) {
          if (!completer.isCompleted && predicate(next)) {
            completer.complete(next);
          }
        },
      );
      try {
        await action();
        final current = container.read(liveAnalysisProvider);
        if (!completer.isCompleted && predicate(current)) {
          return current;
        }
        return await completer.future.timeout(timeout);
      } finally {
        subscription.close();
      }
    }

    test('survives token expiry across a 5-minute session and pauses cleanly on 401 revocation', () async {
      final f1 = await writeSampleJpeg('live1.jpg');
      final f2 = await writeSampleJpeg('live2.jpg');
      final f3 = await writeSampleJpeg('live3.jpg');
      final camera = _LiveCameraStub([f1.filePath, f2.filePath, f3.filePath]);
      final files = FakeImageFileService();
      late _CountingPeriodicTimer periodicTimer;

      var elapsedMinutes = 0;
      var revoked = false;
      var tokenMintCount = 0;
      DateTime? tokenExpiresAt;
      final sentTokens = <String?>[];

      final config = ApiConfig(baseUrl: 'https://api.example.com');
      final dio = DioClientFactory.create(
        config,
        httpClientAdapter: _MockAdapter((options, _) async {
          final authHeader = options.headers['Authorization'] as String?;
          sentTokens.add(authHeader);
          if (revoked || authHeader == null) {
            return _jsonResponse(401, <String, dynamic>{
              'status': 'error',
              'error_code': 'unauthorized',
              'message': 'Pairing credential revoked.',
            });
          }
          return _jsonResponse(200, successJson());
        }),
      );

      final repo = DioAnalysisRepository(
        dio: dio,
        config: config,
        tokenProvider: ({bool forceRefresh = false}) async {
          if (revoked) {
            throw const HttpApiException(
              statusCode: 401,
              errorCode: 'unauthorized',
              message: 'Pairing credential revoked.',
            );
          }
          final now = DateTime.utc(
            2026,
            12,
            20,
            12,
            0,
          ).add(Duration(minutes: elapsedMinutes));
          if (forceRefresh ||
              tokenExpiresAt == null ||
              !now.add(const Duration(seconds: 30)).isBefore(tokenExpiresAt!)) {
            tokenMintCount++;
            tokenExpiresAt = now.add(const Duration(minutes: 4));
          }
          return 'live-token-$tokenMintCount';
        },
      );

      final container = ProviderContainer(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repo),
          periodicTimerFactoryProvider.overrideWithValue((interval, onTick) {
            periodicTimer = _CountingPeriodicTimer(onTick);
            return periodicTimer;
          }),
          liveCaptureConfigProvider.overrideWithValue(
            const LiveCaptureConfig(captureInterval: Duration(seconds: 10)),
          ),
        ],
      );
      addTearDown(container.dispose);

      container.listen(liveCameraProvider, (_, _) {});
      container.listen(periodicFrameProvider, (_, _) {});
      container.listen(liveAnalysisProvider, (_, _) {});

      await container.read(liveCameraProvider.notifier).start();
      await waitForLiveAnalysisAfter(
        container,
        () => container.read(liveAnalysisProvider.notifier).start(),
        (state) => state.completedCount >= 1,
      );

      expect(container.read(liveAnalysisProvider).completedCount, 1);
      expect(container.read(liveAnalysisProvider).failureCount, 0);
      expect(sentTokens, ['Bearer live-token-1']);

      // Advance past the 4-minute token expiry (simulating a 5-minute session).
      elapsedMinutes = 5;
      await waitForLiveAnalysisAfter(
        container,
        () => periodicTimer.fire(),
        (state) => state.completedCount >= 2,
      );

      expect(container.read(liveAnalysisProvider).completedCount, 2);
      expect(container.read(liveAnalysisProvider).failureCount, 0);
      expect(sentTokens, ['Bearer live-token-1', 'Bearer live-token-2']);

      // Revoke credential on backend -> live analysis pauses without looping.
      revoked = true;
      await waitForLiveAnalysisAfter(
        container,
        () => periodicTimer.fire(),
        (state) => state.status == LiveAnalysisStatus.paused,
      );

      final pausedState = container.read(liveAnalysisProvider);
      expect(pausedState.status, LiveAnalysisStatus.paused);
      expect(pausedState.failureCount, 1);
      expect(pausedState.lastErrorMessage, 'Pairing credential revoked.');
      expect(periodicTimer.isActive, isFalse);
    });

    test('backs off when backend returns 429 rate_limit_exceeded', () async {
      final f1 = await writeSampleJpeg('live_rl.jpg');
      final camera = _LiveCameraStub([f1.filePath]);
      final files = FakeImageFileService();
      late _FakeDelayTimer backoffTimer;

      final config = ApiConfig(baseUrl: 'https://api.example.com');
      final dio = DioClientFactory.create(
        config,
        httpClientAdapter: _MockAdapter((options, _) async {
          return _jsonResponse(
            429,
            <String, dynamic>{
              'status': 'error',
              'error_code': 'rate_limit_exceeded',
              'message': 'Too many requests.',
            },
            headers: const <String, List<String>>{
              'retry-after': <String>['12'],
            },
          );
        }),
      );

      final container = ProviderContainer(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(
            DioAnalysisRepository(dio: dio, config: config),
          ),
          periodicTimerFactoryProvider.overrideWithValue(
            (_, onTick) => _CountingPeriodicTimer(onTick),
          ),
          liveBackoffTimerFactoryProvider.overrideWithValue((delay, cb) {
            backoffTimer = _FakeDelayTimer(delay, cb);
            return backoffTimer;
          }),
        ],
      );
      addTearDown(container.dispose);

      container.listen(liveCameraProvider, (_, _) {});
      container.listen(periodicFrameProvider, (_, _) {});
      container.listen(liveAnalysisProvider, (_, _) {});

      await container.read(liveCameraProvider.notifier).start();
      await waitForLiveAnalysisAfter(
        container,
        () => container.read(liveAnalysisProvider.notifier).start(),
        (state) => state.status == LiveAnalysisStatus.backingOff,
      );

      final backingOff = container.read(liveAnalysisProvider);
      expect(backingOff.status, LiveAnalysisStatus.backingOff);
      expect(backingOff.retryAfter, const Duration(seconds: 12));
      backoffTimer.fire();
      expect(
        container.read(liveAnalysisProvider).status,
        LiveAnalysisStatus.ready,
      );
    });
  });
}
