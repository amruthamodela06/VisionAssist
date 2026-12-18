import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/features/analysis/data/speech_gateway.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_analysis_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_narration_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/periodic_frame_state.dart';

import '../analysis/analysis_fixtures.dart';
import 'live_scene_fixtures.dart';

class _FakeAnalysisController extends LiveAnalysisController {
  int _sequence = 0;

  @override
  LiveAnalysisState build() => const LiveAnalysisState();

  void complete({
    String? description,
    List<String> objects = const [],
  }) {
    state = LiveAnalysisState(
      latestResult: LiveAnalysisResult(
        response: sceneResponse(description: description, objects: objects),
        sequence: ++_sequence,
        capturedAt: DateTime(2026, 12, 18),
      ),
    );
  }

  void restart() => state = const LiveAnalysisState();
}

class _FakeFrameController extends PeriodicFrameController {
  @override
  PeriodicFrameState build() =>
      const PeriodicFrameState(status: FrameSchedulerStatus.running);

  void moveTo(FrameSchedulerStatus status) =>
      state = PeriodicFrameState(status: status);
}

void main() {
  late FakeSpeechGateway gateway;
  late ProviderContainer container;
  late _FakeAnalysisController analysis;
  late _FakeFrameController frames;
  late SpeechController speech;

  setUp(() {
    gateway = FakeSpeechGateway();
    container = ProviderContainer(
      overrides: [
        speechGatewayProvider.overrideWithValue(gateway),
        liveAnalysisProvider.overrideWith(_FakeAnalysisController.new),
        periodicFrameProvider.overrideWith(_FakeFrameController.new),
      ],
    );
    addTearDown(container.dispose);
    container.listen(liveNarrationProvider, (_, _) {});
    analysis =
        container.read(liveAnalysisProvider.notifier)
            as _FakeAnalysisController;
    frames =
        container.read(periodicFrameProvider.notifier) as _FakeFrameController;
    speech = container.read(speechProvider.notifier);
  });

  List<String> spoken() => [
    for (final call in gateway.calls)
      if (call.startsWith('speak: ')) call.substring('speak: '.length),
  ];

  SpeechStatus speechStatus() => container.read(speechProvider).status;

  Future<void> analyze({
    String? description,
    List<String> objects = const [],
  }) async {
    analysis.complete(description: description, objects: objects);
    await pumpEventQueue();
  }

  Future<void> finishSpeaking() async {
    gateway.complete!();
    await pumpEventQueue();
  }

  test('speaks new information once', () async {
    await analyze(description: 'A bus is parked.', objects: ['bus']);
    await finishSpeaking();
    expect(spoken(), ['A bus is parked.']);
    expect(container.read(liveNarrationProvider), 'A bus is parked.');

    await analyze(description: 'A parked bus is seen.', objects: ['bus']);
    expect(spoken(), hasLength(1));

    await analyze(objects: ['bus', 'dog']);
    expect(spoken().last, 'A dog is now visible.');
  });

  test('waits for speech to finish, then speaks the latest update', () async {
    await analyze(objects: ['bus']);
    await analyze(objects: ['bus', 'dog']);
    await analyze(objects: ['bus', 'cat']);
    expect(spoken(), hasLength(1));
    expect(speechStatus(), SpeechStatus.speaking);

    await finishSpeaking();
    expect(spoken(), hasLength(2));
    expect(spoken().last, 'A cat is now visible.');
  });

  test('drops a waiting update when the scene changes back', () async {
    await analyze(objects: ['bus']);
    await analyze(objects: ['bus', 'dog']);
    await analyze(objects: ['bus']);

    await finishSpeaking();
    expect(spoken(), hasLength(1));
  });

  test('pause silences speech and resume describes the scene again', () async {
    await analyze(description: 'A bus is parked.', objects: ['bus']);
    await analyze(objects: ['bus', 'dog']);

    frames.moveTo(FrameSchedulerStatus.paused);
    await pumpEventQueue();
    expect(gateway.calls.last, 'stop');
    expect(speechStatus(), SpeechStatus.idle);

    await analyze(objects: ['cat']);
    expect(spoken(), hasLength(1));

    frames.moveTo(FrameSchedulerStatus.running);
    await analyze(description: 'A bus is parked.', objects: ['bus']);
    expect(spoken(), ['A bus is parked.', 'A bus is parked.']);
  });

  test('stop silences speech and ignores late completion', () async {
    await analyze(objects: ['bus']);
    await analyze(objects: ['bus', 'dog']);
    frames.moveTo(FrameSchedulerStatus.stopped);
    await pumpEventQueue();

    await finishSpeaking();
    expect(spoken(), hasLength(1));
    expect(speechStatus(), SpeechStatus.idle);
  });

  test('does not talk over speech that the user paused', () async {
    await analyze(objects: ['bus']);
    await speech.pause();
    await analyze(objects: ['bus', 'dog']);

    expect(spoken(), hasLength(1));
    expect(speechStatus(), SpeechStatus.paused);
  });

  test('does not restart speech that the user stopped', () async {
    await analyze(objects: ['bus']);
    await analyze(objects: ['bus', 'dog']);
    await speech.stop();
    await pumpEventQueue();
    expect(spoken(), hasLength(1));

    await analyze(objects: ['bus', 'dog']);
    expect(spoken().last, 'A dog is now visible.');
  });

  test('keeps the session running when speech fails, then recovers', () async {
    gateway.error = const SpeechException('No voice installed.');
    await analyze(description: 'A bus is parked.', objects: ['bus']);
    expect(speechStatus(), SpeechStatus.failed);
    expect(container.read(periodicFrameProvider).isRunning, isTrue);

    gateway.error = null;
    await analyze(description: 'A bus is parked.', objects: ['bus']);
    expect(spoken(), ['A bus is parked.']);
  });

  test('stays silent when there is nothing to describe', () async {
    await analyze();
    expect(gateway.calls, isEmpty);
    expect(container.read(liveNarrationProvider), isNull);
  });

  test('describes the scene again in a new session', () async {
    await analyze(objects: ['bus']);
    await finishSpeaking();
    analysis.restart();
    expect(container.read(liveNarrationProvider), isNull);

    await analyze(objects: ['bus']);
    expect(spoken(), hasLength(2));
  });
}
