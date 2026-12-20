import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/features/analysis/data/analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_assistance_session_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_assistance_session_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_capture_config.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_state.dart';
import 'package:vision_assist_app/shared/models/analysis_result.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';
import 'package:vision_assist_app/shared/models/image_metadata.dart';
import 'package:vision_assist_app/shared/models/module_status.dart';
import 'package:vision_assist_app/shared/models/timings_metadata.dart';

import '../analysis/analysis_fixtures.dart';
import '../image_acquisition/fakes.dart';

class _SessionCamera extends FakeCameraGateway {
  int _captureId = 0;

  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async {
    lastOpenedQuality = quality;
    await openGate?.future;
    final error = openError;
    if (error != null) throw error;
    final session = _CapturingFakeSession(() {
      _captureId++;
      return '/fake/session_$_captureId.jpg';
    });
    sessions.add(session);
    return session;
  }
}

class _CapturingFakeSession extends FakeCameraSession {
  _CapturingFakeSession(this._nextPath);

  final String Function() _nextPath;

  @override
  Future<String> capture() async => _nextPath();
}

class _FakeTimer implements Timer {
  _FakeTimer(this.callback);

  final void Function(Timer timer) callback;
  bool _active = true;

  @override
  bool get isActive => _active;

  @override
  int get tick => 0;

  void fire() {
    if (_active) callback(this);
  }

  @override
  void cancel() {
    _active = false;
  }
}

class _ControllableAnalysisRepository implements AnalysisRepository {
  Completer<AnalyzeResponse>? gate;
  Object? nextError;
  final List<CancelToken?> tokens = [];
  int calls = 0;

  @override
  Future<HealthResponse> checkHealth() async => const HealthResponse(
    status: 'healthy',
    service: 'VisionAssist Backend',
    version: '0.1.0',
  );

  @override
  Future<AnalyzeResponse> analyzeImage(
    ImageInput input, {
    CancelToken? cancelToken,
  }) async {
    calls++;
    tokens.add(cancelToken);
    final error = nextError;
    if (error != null) {
      throw error;
    }
    final pending = gate;
    if (pending != null) {
      cancelToken?.whenCancel.then((_) {
        if (!pending.isCompleted) {
          pending.completeError(const RequestCancelledException());
        }
      });
      return await pending.future;
    }
    return AnalyzeResponse(
      requestId: 'req-$calls',
      status: AnalyzeOverallStatus.success,
      message: 'Analysis completed.',
      image: const ImageMetadata(format: 'JPEG', width: 640, height: 480),
      analysis: AnalysisResult(sceneDescription: 'Scene update $calls.'),
      moduleStatus: const ModuleStatusSummary(
        objectDetection: ModuleExecutionStatus(status: ModuleRunStatus.success),
        ocr: ModuleExecutionStatus(status: ModuleRunStatus.success),
        depthEstimation: ModuleExecutionStatus(status: ModuleRunStatus.success),
        contextFusion: ModuleExecutionStatus(status: ModuleRunStatus.success),
        vlm: ModuleExecutionStatus(status: ModuleRunStatus.success),
      ),
      timingsMs: const TimingsMetadata(
        objectDetectionMs: 10,
        ocrMs: 10,
        depthEstimationMs: 10,
        objectDepthAssociationMs: 1,
        contextFusionMs: 1,
        vlmMs: 20,
        totalAnalysisMs: 52,
      ),
    );
  }
}

void main() {
  late _SessionCamera camera;
  late FakeImageFileService files;
  late _ControllableAnalysisRepository repository;
  late FakeSpeechGateway speechGateway;
  late List<_FakeTimer> timers;
  late ProviderContainer container;
  late LiveAssistanceSessionController sessionController;

  setUp(() {
    camera = _SessionCamera();
    files = FakeImageFileService();
    repository = _ControllableAnalysisRepository();
    speechGateway = FakeSpeechGateway();
    timers = [];

    container = ProviderContainer(
      overrides: [
        cameraGatewayProvider.overrideWithValue(camera),
        imageFileServiceProvider.overrideWithValue(files),
        analysisRepositoryProvider.overrideWithValue(repository),
        speechGatewayProvider.overrideWithValue(speechGateway),
        liveCaptureConfigProvider.overrideWithValue(
          const LiveCaptureConfig(captureInterval: Duration(seconds: 8)),
        ),
        periodicTimerFactoryProvider.overrideWithValue((_, callback) {
          final timer = _FakeTimer(callback);
          timers.add(timer);
          return timer;
        }),
      ],
    );
    addTearDown(container.dispose);

    container.listen(liveSessionProvider, (_, _) {});
    sessionController = container.read(liveSessionProvider.notifier);
  });

  LiveAssistanceSessionState state() => container.read(liveSessionProvider);

  Future<void> flush() async {
    await Future<void>.delayed(Duration.zero);
    await Future<void>.delayed(Duration.zero);
  }

  test('coordinates start, pause, resume, stop, and restart without duplicate loops', () async {
    expect(state().phase, LiveSessionPhase.initializingCamera);

    await container.read(liveCameraProvider.notifier).start();
    expect(state().phase, LiveSessionPhase.ready);
    expect(state().canStart, isTrue);

    await sessionController.start();
    await flush();

    expect(state().phase, LiveSessionPhase.running);
    expect(state().canPause, isTrue);
    expect(timers.where((t) => t.isActive), hasLength(1));
    expect(speechGateway.calls, contains('speak: Scene update 1.'));

    // Pause stops capture timer, cancels in-flight HTTP, and silences speech.
    repository.gate = Completer<AnalyzeResponse>();
    timers.last.fire();
    await flush();
    expect(state().phase, LiveSessionPhase.analyzing);

    await sessionController.pause();
    await flush();

    expect(state().phase, LiveSessionPhase.paused);
    expect(state().canResume, isTrue);
    expect(timers.where((t) => t.isActive), isEmpty);
    expect(repository.tokens.last!.isCancelled, isTrue);
    expect(speechGateway.calls.last, 'stop');

    // Resume restarts cleanly with exactly one active timer (no duplicate loops).
    repository.gate = null;
    await sessionController.resume();
    await flush();

    expect(state().phase, LiveSessionPhase.running);
    expect(timers.where((t) => t.isActive), hasLength(1));
    final callsAfterResume = repository.calls;
    timers.last.fire();
    await flush();
    expect(repository.calls, callsAfterResume + 1);

    // Stop cancels everything, deletes retained files, and releases camera.
    await sessionController.stop();
    await flush();

    expect(state().phase, LiveSessionPhase.stopped);
    expect(container.read(liveCameraProvider), isA<LiveCameraStopped>());
    expect(
      container.read(periodicFrameProvider).status,
      FrameSchedulerStatus.stopped,
    );
    expect(
      container.read(liveAnalysisProvider).status,
      LiveAnalysisStatus.stopped,
    );
    expect(timers.where((t) => t.isActive), isEmpty);
    expect(camera.sessions.single.disposeCount, 1);

    // Restart reopens a fresh camera session cleanly.
    await sessionController.restart();
    await flush();

    expect(state().phase, LiveSessionPhase.ready);
    expect(camera.sessions, hasLength(2));
    expect(camera.sessions.last.disposeCount, 0);
  });

  test('clears latestResponse on stop, restart, and start without emitting stale speech', () async {
    await container.read(liveCameraProvider.notifier).start();
    await sessionController.start();
    await flush();

    expect(container.read(liveAnalysisProvider).latestResponse, isNotNull);
    expect(container.read(liveAnalysisProvider).latestFrameSequence, isNotNull);
    expect(speechGateway.calls, contains('speak: Scene update 1.'));

    // Stopping must clear prior latestResponse and latestFrameSequence.
    await sessionController.stop();
    await flush();
    expect(container.read(liveAnalysisProvider).latestResponse, isNull);
    expect(container.read(liveAnalysisProvider).latestFrameSequence, isNull);

    // Restarting resets analysis orchestration with empty latestResponse.
    await sessionController.restart();
    await flush();
    expect(container.read(liveAnalysisProvider).latestResponse, isNull);
    expect(container.read(liveAnalysisProvider).latestFrameSequence, isNull);

    // Start a new session while the first upload is still pending.
    final gate = Completer<AnalyzeResponse>();
    repository.gate = gate;
    final callsBeforeRestartStart = speechGateway.calls.length;

    unawaited(sessionController.start());
    await flush();

    expect(state().phase, LiveSessionPhase.analyzing);
    // Zero stale descriptions spoken before the fresh upload finishes.
    expect(
      speechGateway.calls
          .sublist(callsBeforeRestartStart)
          .where((call) => call.startsWith('speak:')),
      isEmpty,
    );

    // A new frame with the same wording as the stopped session speaks normally.
    gate.complete(
      AnalyzeResponse(
        requestId: 'req-fresh',
        status: AnalyzeOverallStatus.success,
        message: 'Analysis completed.',
        image: const ImageMetadata(format: 'JPEG', width: 640, height: 480),
        analysis: const AnalysisResult(sceneDescription: 'Scene update 1.'),
        moduleStatus: const ModuleStatusSummary(
          objectDetection: ModuleExecutionStatus(
            status: ModuleRunStatus.success,
          ),
          ocr: ModuleExecutionStatus(status: ModuleRunStatus.success),
          depthEstimation: ModuleExecutionStatus(
            status: ModuleRunStatus.success,
          ),
          contextFusion: ModuleExecutionStatus(status: ModuleRunStatus.success),
          vlm: ModuleExecutionStatus(status: ModuleRunStatus.success),
        ),
        timingsMs: const TimingsMetadata(
          objectDetectionMs: 10,
          ocrMs: 10,
          depthEstimationMs: 10,
          objectDepthAssociationMs: 1,
          contextFusionMs: 1,
          vlmMs: 20,
          totalAnalysisMs: 52,
        ),
      ),
    );
    await flush();

    expect(
      speechGateway.calls.sublist(callsBeforeRestartStart),
      contains('speak: Scene update 1.'),
    );
  });

  test('preserves 401/403 authentication error notice when LiveAnalysisController pauses', () async {
    await container.read(liveCameraProvider.notifier).start();
    repository.nextError = const HttpApiException(
      statusCode: 401,
      errorCode: 'unauthorized',
      message: 'Backend authentication failed. Check your pairing credential in Settings.',
    );

    await sessionController.start();
    await flush();

    expect(state().phase, LiveSessionPhase.paused);
    expect(
      state().noticeMessage,
      'Backend authentication failed. Check your pairing credential in Settings.',
    );

    // Explicit resume clears prior auth error and resumes cleanly when backend succeeds.
    repository.nextError = null;
    await sessionController.resume();
    await flush();

    expect(state().phase, LiveSessionPhase.running);
    expect(state().noticeMessage, isNull);
  });
}
