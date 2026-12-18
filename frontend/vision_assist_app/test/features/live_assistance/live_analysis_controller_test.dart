import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart' show CancelToken;
import 'package:flutter/widgets.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/features/analysis/data/analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_state.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';

import '../image_acquisition/fakes.dart';

/// Returns `/fake/frame_1.jpg`, `/fake/frame_2.jpg`, and so on.
class _NumberedCameraSession implements CameraSession {
  int _count = 0;

  @override
  Widget buildPreview() => const SizedBox();

  @override
  Future<String> capture() async => '/fake/frame_${++_count}.jpg';

  @override
  Future<void> dispose() async {}
}

class _NumberedCameraGateway extends FakeCameraGateway {
  @override
  Future<CameraSession> open() async => _NumberedCameraSession();
}

class _ManualTimer implements Timer {
  _ManualTimer(this.duration, this._callback);

  final Duration duration;
  final void Function() _callback;

  @override
  bool isActive = true;

  @override
  int get tick => 0;

  void fire() {
    if (!isActive) return;
    isActive = false;
    _callback();
  }

  @override
  void cancel() => isActive = false;
}

class _Request {
  _Request(this.input, this.cancelToken);

  final ImageInput input;
  final CancelToken cancelToken;
  final Completer<AnalyzeResponse> _result = Completer<AnalyzeResponse>();

  void succeed() => _result.complete(analyzeResponse());

  void fail(Object error) => _result.completeError(error);

  /// Does nothing if the request already ended, as with Dio.
  void endAsCancelled() {
    if (!_result.isCompleted) fail(const RequestCancelledException());
  }
}

/// Leaves each request pending until the test completes it.
class _ManualAnalysisRepository implements AnalysisRepository {
  final List<_Request> requests = [];
  int _active = 0;
  int maxActive = 0;

  /// Whether cancelled requests end at once, as they do with Dio.
  bool endsOnCancel = true;

  @override
  Future<AnalyzeResponse> analyzeImage(
    ImageInput input, {
    CancelToken? cancelToken,
  }) async {
    final request = _Request(input, cancelToken!);
    requests.add(request);
    if (endsOnCancel) {
      unawaited(cancelToken.whenCancel.then((_) => request.endAsCancelled()));
    }

    _active++;
    if (_active > maxActive) maxActive = _active;
    try {
      return await request._result.future;
    } finally {
      _active--;
    }
  }

  @override
  Future<HealthResponse> checkHealth() => throw UnimplementedError();
}

void main() {
  const busy = HttpApiException(
    statusCode: 503,
    errorCode: 'service_busy',
    message: 'Analysis service is busy.',
    retryAfter: Duration(seconds: 5),
  );

  late FakeImageFileService files;
  late _ManualAnalysisRepository repository;
  late List<_ManualTimer> retryTimers;
  late ProviderContainer container;
  late LiveCameraController camera;
  late PeriodicFrameController frames;
  late LiveAnalysisController controller;

  setUp(() {
    files = FakeImageFileService();
    repository = _ManualAnalysisRepository();
    retryTimers = [];
    container = ProviderContainer(
      overrides: [
        cameraGatewayProvider.overrideWithValue(_NumberedCameraGateway()),
        imageFileServiceProvider.overrideWithValue(files),
        analysisRepositoryProvider.overrideWithValue(repository),
        // Tests capture frames explicitly instead of waiting for the interval.
        periodicTimerFactoryProvider.overrideWithValue(
          (interval, _) => _ManualTimer(interval, () {}),
        ),
        retryTimerFactoryProvider.overrideWithValue((delay, callback) {
          final timer = _ManualTimer(delay, callback);
          retryTimers.add(timer);
          return timer;
        }),
      ],
    );
    addTearDown(container.dispose);
    container.listen(liveAnalysisProvider, (_, _) {});
    camera = container.read(liveCameraProvider.notifier);
    frames = container.read(periodicFrameProvider.notifier);
    controller = container.read(liveAnalysisProvider.notifier);
  });

  LiveAnalysisState state() => container.read(liveAnalysisProvider);

  List<String> submittedPaths() => [
    for (final request in repository.requests) request.input.filePath,
  ];

  /// Starts a session, which submits `/fake/frame_1.jpg`.
  Future<void> startSession() async {
    await camera.start();
    await controller.start();
    await pumpEventQueue();
  }

  Future<void> captureFrame() async {
    await frames.captureNow();
    await pumpEventQueue();
  }

  Future<void> failRequest(Object error) async {
    repository.requests.last.fail(error);
    await pumpEventQueue();
  }

  Future<void> completeRequest() async {
    repository.requests.last.succeed();
    await pumpEventQueue();
  }

  test('does not start until the camera is ready', () async {
    await controller.start();
    await pumpEventQueue();

    expect(state().status, LiveAnalysisStatus.idle);
    expect(repository.requests, isEmpty);
  });

  test('runs one request at a time and skips to the newest frame', () async {
    await startSession();
    expect(state().status, LiveAnalysisStatus.analyzing);

    await captureFrame();
    await captureFrame();
    expect(submittedPaths(), ['/fake/frame_1.jpg']);
    expect(files.deletedPaths, ['/fake/frame_2.jpg']);

    await completeRequest();
    expect(submittedPaths(), ['/fake/frame_1.jpg', '/fake/frame_3.jpg']);
    expect(files.deletedPaths, ['/fake/frame_2.jpg', '/fake/frame_1.jpg']);
    expect(state().latestResult!.sequence, 1);

    await completeRequest();
    expect(state().status, LiveAnalysisStatus.idle);
    expect(state().latestResult!.sequence, 3);
    expect(repository.maxActive, 1);
  });

  test('waits for Retry-After, then analyzes the newest frame', () async {
    await startSession();
    await failRequest(busy);

    expect(state().status, LiveAnalysisStatus.waitingRetry);
    expect(state().retryDelay, const Duration(seconds: 5));
    expect(state().errorMessage, busy.message);
    expect(files.deletedPaths, ['/fake/frame_1.jpg']);

    await captureFrame();
    expect(repository.requests, hasLength(1));

    retryTimers.single.fire();
    await pumpEventQueue();
    expect(submittedPaths(), ['/fake/frame_1.jpg', '/fake/frame_2.jpg']);

    await completeRequest();
    expect(state().status, LiveAnalysisStatus.idle);
    expect(state().errorMessage, isNull);
  });

  test('recovers from network errors and timeouts with backoff', () async {
    const errors = <ApiException>[
      NetworkConnectionException(),
      RequestTimeoutException(),
    ];
    await startSession();

    for (var i = 0; i < 6; i++) {
      await failRequest(errors[i % errors.length]);
      expect(state().status, LiveAnalysisStatus.waitingRetry);
      await captureFrame();
      retryTimers.last.fire();
      await pumpEventQueue();
    }
    expect(
      [for (final timer in retryTimers) timer.duration.inSeconds],
      [2, 4, 8, 16, 30, 30],
    );

    // A success resets the backoff.
    await completeRequest();
    await captureFrame();
    await failRequest(const NetworkConnectionException());
    expect(retryTimers.last.duration, const Duration(seconds: 2));
  });

  test('waits for the next frame if none arrived during a retry', () async {
    await startSession();
    await failRequest(const NetworkConnectionException());

    retryTimers.single.fire();
    await pumpEventQueue();
    expect(state().status, LiveAnalysisStatus.idle);
    expect(repository.requests, hasLength(1));

    await captureFrame();
    expect(repository.requests, hasLength(2));
  });

  test('treats unexpected file errors as recoverable', () async {
    await startSession();
    await failRequest(const FileSystemException('Frame was deleted'));

    expect(state().status, LiveAnalysisStatus.waitingRetry);
    expect(state().errorMessage, 'Could not analyze the live camera view.');
  });

  test('ends the session when the server rejects the request', () async {
    await startSession();
    await failRequest(
      const HttpApiException(statusCode: 404, message: 'Not found.'),
    );

    expect(state().status, LiveAnalysisStatus.error);
    expect(state().errorMessage, 'Not found.');
    expect(retryTimers, isEmpty);
    expect(
      container.read(periodicFrameProvider).status,
      FrameSchedulerStatus.stopped,
    );

    await controller.start();
    await pumpEventQueue();
    expect(state().status, LiveAnalysisStatus.analyzing);
    expect(state().errorMessage, isNull);
  });

  test('stop cancels work, deletes frames, and ignores late results', () async {
    repository.endsOnCancel = false;
    await startSession();
    await captureFrame();

    await controller.stop();
    expect(state().status, LiveAnalysisStatus.stopped);
    expect(repository.requests.single.cancelToken.isCancelled, isTrue);
    expect(files.deletedPaths, ['/fake/frame_2.jpg']);

    await completeRequest();
    expect(state().status, LiveAnalysisStatus.stopped);
    expect(state().latestResult, isNull);
    expect(files.deletedPaths, ['/fake/frame_2.jpg', '/fake/frame_1.jpg']);
    expect(repository.requests, hasLength(1));
  });

  test('stop cancels a waiting retry', () async {
    await startSession();
    await failRequest(busy);
    await controller.stop();

    expect(retryTimers.single.isActive, isFalse);
    expect(state().status, LiveAnalysisStatus.stopped);
  });

  test('a quick restart waits for the cancelled request to end', () async {
    repository.endsOnCancel = false;
    await startSession();
    await controller.stop();
    await controller.start();
    await pumpEventQueue();
    expect(repository.requests, hasLength(1));

    await completeRequest();
    expect(repository.requests, hasLength(2));
    expect(repository.maxActive, 1);
    expect(state().status, LiveAnalysisStatus.analyzing);
    expect(state().latestResult, isNull);
  });

  test('pause cancels analysis and resume continues with a new frame', () async {
    await startSession();
    await captureFrame();

    await controller.pause();
    await pumpEventQueue();
    expect(repository.requests.single.cancelToken.isCancelled, isTrue);
    expect(state().status, LiveAnalysisStatus.idle);
    expect(
      files.deletedPaths,
      unorderedEquals(['/fake/frame_1.jpg', '/fake/frame_2.jpg']),
    );

    await controller.resume();
    await captureFrame();
    expect(submittedPaths(), ['/fake/frame_1.jpg', '/fake/frame_3.jpg']);
  });

  test('cancels analysis when the camera goes to the background', () async {
    await startSession();
    await camera.suspend();
    await pumpEventQueue();

    expect(repository.requests.single.cancelToken.isCancelled, isTrue);
    expect(state().status, LiveAnalysisStatus.idle);
  });

  test('dispose cancels the request and deletes its frame', () async {
    await startSession();
    container.dispose();
    await pumpEventQueue();

    expect(repository.requests.single.cancelToken.isCancelled, isTrue);
    expect(files.deletedPaths, ['/fake/frame_1.jpg']);
  });
}
