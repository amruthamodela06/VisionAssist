import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'live_analysis_controller.dart';
import 'live_analysis_state.dart';
import 'live_assistance_session_state.dart';
import 'live_camera_controller.dart';
import 'live_camera_state.dart';
import 'live_speech_controller.dart';
import 'live_speech_state.dart';
import 'periodic_frame_controller.dart';

/// Coordinates user Start / Pause / Resume / Stop actions across camera,
/// periodic capture, live analysis, and continuous speech providers.
final liveSessionProvider =
    NotifierProvider.autoDispose<
      LiveAssistanceSessionController,
      LiveAssistanceSessionState
    >(LiveAssistanceSessionController.new);

class LiveAssistanceSessionController
    extends Notifier<LiveAssistanceSessionState> {
  bool _isTransitioning = false;

  @override
  LiveAssistanceSessionState build() {
    final camera = ref.watch(liveCameraProvider);
    ref.watch(periodicFrameProvider);
    final analysis = ref.watch(liveAnalysisProvider);
    final speech = ref.watch(liveSpeechProvider);

    return _deriveState(camera: camera, analysis: analysis, speech: speech);
  }

  /// Starts periodic frame capture, analysis orchestration, and spoken updates.
  Future<void> start() async {
    if (_isTransitioning || state.phase != LiveSessionPhase.ready) {
      return;
    }
    await _runTransition(() async {
      ref.read(liveSpeechProvider.notifier).resume();
      await ref.read(liveAnalysisProvider.notifier).start();
    });
  }

  /// Pauses frame capture, cancels in-flight HTTP analysis, and silences speech.
  Future<void> pause() async {
    if (_isTransitioning || !state.canPause) {
      return;
    }
    await _runTransition(() async {
      await ref.read(liveSpeechProvider.notifier).pause();
      await ref.read(liveAnalysisProvider.notifier).pause();
    });
  }

  /// Resumes periodic frame capture and analysis without creating duplicate loops.
  Future<void> resume() async {
    if (_isTransitioning || !state.canResume) {
      return;
    }
    await _runTransition(() async {
      ref.read(liveSpeechProvider.notifier).resume();
      await ref.read(liveAnalysisProvider.notifier).resume();
    });
  }

  /// Stops speech, analysis, frame scheduling, and releases the camera session.
  Future<void> stop() async {
    if (_isTransitioning || state.phase == LiveSessionPhase.stopped) {
      return;
    }
    await _runTransition(() async {
      await ref.read(liveSpeechProvider.notifier).stop();
      await ref.read(liveAnalysisProvider.notifier).stop();
      await ref.read(liveCameraProvider.notifier).stop();
    });
  }

  /// Reinitializes the camera preview after [stop].
  Future<void> restart() async {
    if (_isTransitioning || state.phase != LiveSessionPhase.stopped) {
      return;
    }
    await _runTransition(() async {
      ref.read(liveAnalysisProvider.notifier).reset();
      await ref.read(liveCameraProvider.notifier).start();
    });
  }

  Future<void> _runTransition(Future<void> Function() action) async {
    _isTransitioning = true;
    _refresh();
    try {
      await action();
    } finally {
      _isTransitioning = false;
      _refresh();
    }
  }

  void _refresh() {
    if (!ref.mounted) return;
    state = _deriveState(
      camera: ref.read(liveCameraProvider),
      analysis: ref.read(liveAnalysisProvider),
      speech: ref.read(liveSpeechProvider),
    );
  }

  LiveAssistanceSessionState _deriveState({
    required LiveCameraState camera,
    required LiveAnalysisState analysis,
    required LiveSpeechState speech,
  }) {
    final spoken = speech.lastSpokenText;
    final notice = speech.lastErrorMessage ?? analysis.lastErrorMessage;

    if (camera is LiveCameraStopped ||
        analysis.status == LiveAnalysisStatus.stopped) {
      return LiveAssistanceSessionState(
        phase: LiveSessionPhase.stopped,
        statusLabel: 'Live assistance stopped',
        statusDetail:
            'Camera and analysis resources have been released. You can start '
            'again or return home.',
        latestSpokenText: spoken,
        isTransitioning: _isTransitioning,
      );
    }

    if (camera is LiveCameraError) {
      return LiveAssistanceSessionState(
        phase: LiveSessionPhase.cameraUnavailable,
        statusLabel: 'Camera unavailable',
        statusDetail: camera.message,
        latestSpokenText: spoken,
        isTransitioning: _isTransitioning,
      );
    }

    if (camera is LiveCameraLoading) {
      return LiveAssistanceSessionState(
        phase: LiveSessionPhase.initializingCamera,
        statusLabel: camera.message,
        latestSpokenText: spoken,
        isTransitioning: _isTransitioning,
      );
    }

    return switch (analysis.status) {
      LiveAnalysisStatus.idle => LiveAssistanceSessionState(
        phase: LiveSessionPhase.ready,
        statusLabel: 'Camera preview ready',
        statusDetail:
            'Start live assistance to sample your surroundings periodically.',
        latestSpokenText: spoken,
        isTransitioning: _isTransitioning,
      ),
      LiveAnalysisStatus.ready => LiveAssistanceSessionState(
        phase: LiveSessionPhase.running,
        statusLabel: speech.status == LiveSpeechStatus.speaking
            ? 'Speaking scene update'
            : 'Live assistance active',
        statusDetail:
            spoken ?? 'Sampling camera frames at controlled intervals.',
        latestSpokenText: spoken,
        noticeMessage: notice,
        isTransitioning: _isTransitioning,
      ),
      LiveAnalysisStatus.analyzing => LiveAssistanceSessionState(
        phase: LiveSessionPhase.analyzing,
        statusLabel: 'Analyzing scene...',
        statusDetail: spoken ?? 'Checking your surroundings on the server.',
        latestSpokenText: spoken,
        noticeMessage: notice,
        isTransitioning: _isTransitioning,
      ),
      LiveAnalysisStatus.backingOff => LiveAssistanceSessionState(
        phase: LiveSessionPhase.backingOff,
        statusLabel: 'Server busy — waiting to retry',
        statusDetail: analysis.retryAfter != null
            ? 'Waiting ${analysis.retryAfter!.inSeconds}s before checking the next frame.'
            : 'Waiting briefly before checking the next frame.',
        latestSpokenText: spoken,
        noticeMessage: notice,
        isTransitioning: _isTransitioning,
      ),
      LiveAnalysisStatus.paused => LiveAssistanceSessionState(
        phase: LiveSessionPhase.paused,
        statusLabel: 'Live assistance paused',
        statusDetail:
            'Frame capture and scene analysis are paused. Resume whenever you '
            'are ready.',
        latestSpokenText: spoken,
        noticeMessage: notice,
        isTransitioning: _isTransitioning,
      ),
      LiveAnalysisStatus.stopped => LiveAssistanceSessionState(
        phase: LiveSessionPhase.stopped,
        statusLabel: 'Live assistance stopped',
        statusDetail:
            'Camera and analysis resources have been released. You can start '
            'again or return home.',
        latestSpokenText: spoken,
        isTransitioning: _isTransitioning,
      ),
    };
  }
}
