import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../analysis/providers/speech_controller.dart';
import '../live_scene_update.dart';
import 'live_analysis_controller.dart';
import 'live_analysis_state.dart';
import 'periodic_frame_controller.dart';
import 'periodic_frame_state.dart';

/// Speaks live scene updates while it is watched, and exposes the last one.
final liveNarrationProvider =
    NotifierProvider.autoDispose<LiveNarrationController, String?>(
      LiveNarrationController.new,
    );

/// Announces new information from [liveAnalysisProvider] with [speechProvider].
///
/// Speech is never interrupted by a newer update. Only the latest one waits,
/// so announcements neither overlap nor fall behind the camera.
class LiveNarrationController extends Notifier<String?> {
  static const int _recentLimit = 2;

  /// The update the user heard last, or `null` to announce the next one fully.
  LiveSceneUpdate? _spoken;
  final List<LiveSceneUpdate> _recent = [];
  ({LiveSceneUpdate update, String text})? _pending;

  @override
  String? build() {
    ref.listen(liveAnalysisProvider, _onAnalysisChanged);
    ref.listen(periodicFrameProvider, _onFramesChanged);
    ref.listen(speechProvider, _onSpeechChanged);
    return null;
  }

  bool get _isSessionRunning => ref.read(periodicFrameProvider).isRunning;

  void _onAnalysisChanged(LiveAnalysisState? previous, LiveAnalysisState next) {
    final result = next.latestResult;
    if (result == null) {
      if (previous?.latestResult != null) _startOver();
      return;
    }
    if (identical(previous?.latestResult, result) || !_isSessionRunning) {
      return;
    }

    final update = LiveSceneUpdate.fromResponse(result.response);
    final text = update.announcementSince(_spoken, recent: _recent);
    if (update.hasDetections) {
      _recent.add(update);
      if (_recent.length > _recentLimit) _recent.removeAt(0);
    }
    // A waiting update is dropped if the scene has changed back since.
    _pending = text == null ? null : (update: update, text: text);
    _speakPending();
  }

  /// Goes quiet when the session pauses, stops, or loses the camera.
  void _onFramesChanged(PeriodicFrameState? previous, PeriodicFrameState next) {
    if ((previous?.isRunning ?? false) && !next.isRunning) {
      _silence();
    }
  }

  void _onSpeechChanged(SpeechState? previous, SpeechState next) {
    switch (next.status) {
      case SpeechStatus.finished:
        // Deferred because speaking updates the provider that is currently
        // notifying this listener.
        scheduleMicrotask(_speakPending);
      case SpeechStatus.idle:
        // Speech was stopped, so do not start again with an old update.
        _pending = null;
      case SpeechStatus.failed:
        // The user did not hear it, so announce the next update fully.
        _pending = null;
        _spoken = null;
      case SpeechStatus.starting:
      case SpeechStatus.speaking:
      case SpeechStatus.paused:
        break;
    }
  }

  void _speakPending() {
    if (!ref.mounted ||
        !_isSessionRunning ||
        ref.read(speechProvider).isActive) {
      return;
    }
    final pending = _pending;
    if (pending == null) return;

    _pending = null;
    _spoken = pending.update;
    state = pending.text;
    unawaited(ref.read(speechProvider.notifier).play(pending.text));
  }

  void _silence() {
    _pending = null;
    if (ref.read(speechProvider).isActive) {
      // Cut off before the end, so describe the scene again after resuming.
      _spoken = null;
      unawaited(ref.read(speechProvider.notifier).stop());
    }
  }

  /// Forgets the previous session, so the new one begins with a description.
  void _startOver() {
    _silence();
    _spoken = null;
    _recent.clear();
    state = null;
  }
}
