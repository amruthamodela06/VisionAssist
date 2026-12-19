import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/features/analysis/data/analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/data/speech_gateway.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_capture_config.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_speech_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_speech_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_controller.dart';
import 'package:vision_assist_app/shared/models/analysis_result.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/bounding_box.dart';
import 'package:vision_assist_app/shared/models/depth_analysis.dart';
import 'package:vision_assist_app/shared/models/detected_object.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';
import 'package:vision_assist_app/shared/models/image_metadata.dart';
import 'package:vision_assist_app/shared/models/module_status.dart';
import 'package:vision_assist_app/shared/models/recognized_text.dart';
import 'package:vision_assist_app/shared/models/relative_depth_estimate.dart';
import 'package:vision_assist_app/shared/models/timings_metadata.dart';

import '../analysis/analysis_fixtures.dart';
import '../image_acquisition/fakes.dart';

class _StubCameraSession implements CameraSession {
  int _counter = 0;

  @override
  Widget buildPreview() => const SizedBox();

  @override
  Future<String> capture() async {
    _counter++;
    return '/fake/live_speech_$_counter.jpg';
  }

  @override
  Future<void> dispose() async {}
}

class _StubCameraGateway extends FakeCameraGateway {
  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async {
    lastOpenedQuality = quality;
    return _StubCameraSession();
  }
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

class _QueuedAnalysisRepository implements AnalysisRepository {
  final List<AnalyzeResponse> queuedResponses = [];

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
    if (queuedResponses.isNotEmpty) {
      return queuedResponses.removeAt(0);
    }
    return _buildResponse(sceneDescription: 'A quiet room.');
  }
}

AnalyzeResponse _buildResponse({
  String? sceneDescription,
  List<DetectedObject> objects = const [],
  List<RecognizedText> recognizedText = const [],
  DepthAnalysis? depth,
  ModuleRunStatus vlmStatus = ModuleRunStatus.success,
}) {
  return AnalyzeResponse(
    requestId: 'req-live',
    status: AnalyzeOverallStatus.success,
    message: 'Analysis completed.',
    image: const ImageMetadata(format: 'JPEG', width: 640, height: 480),
    analysis: AnalysisResult(
      objects: objects,
      recognizedText: recognizedText,
      depth: depth,
      sceneDescription: sceneDescription,
    ),
    moduleStatus: ModuleStatusSummary(
      objectDetection: const ModuleExecutionStatus(
        status: ModuleRunStatus.success,
      ),
      ocr: const ModuleExecutionStatus(status: ModuleRunStatus.success),
      depthEstimation: const ModuleExecutionStatus(
        status: ModuleRunStatus.success,
      ),
      contextFusion: const ModuleExecutionStatus(
        status: ModuleRunStatus.success,
      ),
      vlm: ModuleExecutionStatus(status: vlmStatus),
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

void main() {
  late _StubCameraGateway camera;
  late FakeImageFileService files;
  late _QueuedAnalysisRepository repository;
  late FakeSpeechGateway speechGateway;
  late List<_FakeTimer> timers;
  late ProviderContainer container;
  late LiveCameraController cameraController;
  late LiveAnalysisController analysisController;
  late LiveSpeechController speechController;

  setUp(() {
    camera = _StubCameraGateway();
    files = FakeImageFileService();
    repository = _QueuedAnalysisRepository();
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

    container.listen(liveCameraProvider, (_, _) {});
    container.listen(periodicFrameProvider, (_, _) {});
    container.listen(liveAnalysisProvider, (_, _) {});
    container.listen(speechProvider, (_, _) {});
    container.listen(liveSpeechProvider, (_, _) {});

    cameraController = container.read(liveCameraProvider.notifier);
    analysisController = container.read(liveAnalysisProvider.notifier);
    speechController = container.read(liveSpeechProvider.notifier);
  });

  LiveSpeechState liveSpeechState() => container.read(liveSpeechProvider);

  Future<void> flush() async {
    await Future<void>.delayed(Duration.zero);
    await Future<void>.delayed(Duration.zero);
  }

  group('LiveSceneFormatter', () {
    test('condenses long VLM descriptions to concise sentences', () {
      final response = _buildResponse(
        sceneDescription:
            'A city bus is stopped near the curb. '
            'Two pedestrians are standing on the sidewalk. '
            'Several distant buildings and trees line the street behind them '
            'with bright afternoon sunlight casting shadows across the road.',
      );

      final text = LiveSceneFormatter.buildConciseNarration(
        response,
        maxLength: 100,
      );

      expect(
        text,
        'A city bus is stopped near the curb. Two pedestrians are standing on the sidewalk.',
      );
    });

    test('never leaks confidence percentages, depth metrics, or raw OCR text when VLM fails', () {
      final response = _buildResponse(
        sceneDescription: null,
        vlmStatus: ModuleRunStatus.error,
        objects: const [
          DetectedObject(
            label: 'person',
            confidence: 0.94,
            boundingBox: BoundingBox(x1: 10, y1: 10, x2: 100, y2: 200),
            relativeDepth: RelativeDepthEstimate(
              value: 0.25,
              category: RelativeDepthCategory.near,
            ),
          ),
        ],
        recognizedText: const [
          RecognizedText(
            text: 'SECRET_OCR_SIGN_42',
            confidence: 0.99,
            boundingBox: BoundingBox(x1: 5, y1: 5, x2: 50, y2: 30),
          ),
        ],
      );

      final narration = LiveSceneFormatter.buildConciseNarration(response);
      expect(narration, isNotNull);
      expect(narration, 'There is a person relatively close.');
      expect(narration, isNot(contains('SECRET_OCR_SIGN_42')));
      expect(narration, isNot(contains('94%')));
      expect(narration, isNot(contains('0.25')));
    });

    test(
      'suppresses empty uninformative scenes and sanitizes text-only fallback',
      () {
        final empty = _buildResponse(
          sceneDescription: null,
          vlmStatus: ModuleRunStatus.disabled,
        );
        expect(LiveSceneFormatter.buildConciseNarration(empty), isNull);

        final textOnly = _buildResponse(
          sceneDescription: null,
          vlmStatus: ModuleRunStatus.error,
          recognizedText: const [
            RecognizedText(
              text: 'EXIT',
              confidence: 0.95,
              boundingBox: BoundingBox(x1: 1, y1: 1, x2: 10, y2: 10),
            ),
          ],
        );
        expect(
          LiveSceneFormatter.buildConciseNarration(textOnly),
          'Readable text is visible.',
        );
      },
    );
  });

  group('LiveSpeechController', () {
    test(
      'discards pending update when scene reverts to last spoken description',
      () async {
        await cameraController.start();

        repository.queuedResponses.addAll([
          _buildResponse(sceneDescription: 'A chair is visible.'),
          _buildResponse(sceneDescription: 'A wooden chair sits quietly.'),
          _buildResponse(sceneDescription: 'A chair is visible.'),
        ]);

        await analysisController.start();
        await flush();

        expect(liveSpeechState().status, LiveSpeechStatus.speaking);
        expect(speechGateway.calls, ['stop', 'speak: A chair is visible.']);

        // Queue a normal update while the first utterance is speaking.
        timers.single.fire();
        await flush();

        expect(liveSpeechState().pendingText, 'A wooden chair sits quietly.');

        // Reverting to the original scene must discard the queued update.
        timers.single.fire();
        await flush();

        expect(liveSpeechState().pendingText, isNull);
        expect(liveSpeechState().suppressedCount, 1);
        expect(liveSpeechState().status, LiveSpeechStatus.speaking);

        // Completing the original utterance must not play the stale update.
        speechGateway.complete!();
        await flush();

        expect(speechGateway.calls, ['stop', 'speak: A chair is visible.']);
        expect(liveSpeechState().spokenCount, 1);
        expect(liveSpeechState().status, LiveSpeechStatus.idle);
        expect(liveSpeechState().pendingText, isNull);
      },
    );
    test(
      'speaks scene updates and suppresses repeated identical descriptions',
      () async {
        await cameraController.start();
        repository.queuedResponses.addAll([
          _buildResponse(sceneDescription: 'A wooden desk is in front of you.'),
          _buildResponse(
            sceneDescription: '  a wooden desk is in front of you! ',
          ),
          _buildResponse(
            sceneDescription: null,
            vlmStatus: ModuleRunStatus.error,
          ),
        ]);

        await analysisController.start();
        await flush();

        expect(speechGateway.calls, [
          'stop',
          'speak: A wooden desk is in front of you.',
        ]);
        expect(liveSpeechState().status, LiveSpeechStatus.speaking);

        speechGateway.complete!();
        await flush();
        expect(liveSpeechState().spokenCount, 1);

        // Identical normalized wording is suppressed.
        timers.single.fire();
        await flush();
        expect(liveSpeechState().suppressedCount, 1);
        expect(speechGateway.calls, hasLength(2));

        // Unavailable VLM with empty scene is suppressed gracefully.
        timers.single.fire();
        await flush();
        expect(liveSpeechState().suppressedCount, 2);
        expect(speechGateway.calls, hasLength(2));
      },
    );

    test('queues normal updates without overlapping, and pre-empts on high-priority changes', () async {
      await cameraController.start();
      repository.queuedResponses.addAll([
        _buildResponse(
          sceneDescription: 'A chair is visible.',
          objects: const [
            DetectedObject(
              label: 'chair',
              confidence: 0.9,
              boundingBox: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10),
            ),
          ],
        ),
        _buildResponse(
          sceneDescription: 'A wooden chair sits quietly.',
          objects: const [
            DetectedObject(
              label: 'chair',
              confidence: 0.9,
              boundingBox: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10),
            ),
          ],
        ),
        _buildResponse(
          sceneDescription: 'A person walks close by.',
          objects: const [
            DetectedObject(
              label: 'person',
              confidence: 0.92,
              boundingBox: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10),
              relativeDepth: RelativeDepthEstimate(
                value: 0.15,
                category: RelativeDepthCategory.near,
              ),
            ),
          ],
        ),
      ]);

      await analysisController.start();
      await flush();
      expect(speechGateway.calls, ['stop', 'speak: A chair is visible.']);

      // Normal wording update while speaking queues cleanly without interrupting.
      timers.single.fire();
      await flush();
      expect(liveSpeechState().pendingText, 'A wooden chair sits quietly.');
      expect(speechGateway.calls, ['stop', 'speak: A chair is visible.']);

      // Completing active utterance speaks the queued pending update.
      speechGateway.complete!();
      await flush();
      expect(speechGateway.calls, [
        'stop',
        'speak: A chair is visible.',
        'stop',
        'speak: A wooden chair sits quietly.',
      ]);

      // High-priority scene change (new near person) stops and pre-empts cleanly.
      timers.single.fire();
      await flush();
      expect(speechGateway.calls.last, 'speak: A person walks close by.');
    });

    test(
      'respects pause and stop controls and ignores updates while paused',
      () async {
        await cameraController.start();
        repository.queuedResponses.addAll([
          _buildResponse(sceneDescription: 'A hallway is ahead.'),
          _buildResponse(sceneDescription: 'A door is open on the left.'),
        ]);

        await analysisController.start();
        await flush();
        expect(liveSpeechState().status, LiveSpeechStatus.speaking);

        await analysisController.pause();
        await flush();
        expect(liveSpeechState().status, LiveSpeechStatus.paused);
        expect(speechGateway.calls.last, 'stop');

        // Direct updates arriving while paused do not play.
        speechController.onAnalysisResult(
          _buildResponse(sceneDescription: 'Should stay silent.'),
          frameSequence: 99,
        );
        expect(
          speechGateway.calls.where((c) => c.contains('Should stay silent')),
          isEmpty,
        );

        await analysisController.stop();
        await flush();
        expect(liveSpeechState().status, LiveSpeechStatus.stopped);
      },
    );

    test(
      'isolates TTS errors without stopping camera preview or live analysis',
      () async {
        await cameraController.start();
        speechGateway.error = const SpeechException('TTS engine unavailable.');
        repository.queuedResponses.addAll([
          _buildResponse(sceneDescription: 'A bench is nearby.'),
          _buildResponse(sceneDescription: 'A tree is visible.'),
        ]);

        await analysisController.start();
        await flush();

        expect(liveSpeechState().status, LiveSpeechStatus.failed);
        expect(liveSpeechState().failureCount, 1);
        expect(liveSpeechState().lastErrorMessage, 'TTS engine unavailable.');
        // Camera and live analysis remain active despite TTS error.
        expect(container.read(liveAnalysisProvider).isActive, isTrue);

        // Recovery works seamlessly on next frame once TTS recovers.
        speechGateway.error = null;
        timers.single.fire();
        await flush();
        expect(liveSpeechState().status, LiveSpeechStatus.speaking);
        expect(liveSpeechState().lastErrorMessage, isNull);
        expect(speechGateway.calls.last, 'speak: A tree is visible.');
      },
    );
  });
}
