import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../shared/models/analyze_response.dart';
import '../../analysis/providers/speech_controller.dart';
import '../../analysis/scene_summary.dart';
import 'live_analysis_controller.dart';
import 'live_analysis_state.dart';
import 'live_speech_state.dart';

/// Coordinates continuous spoken scene descriptions during live assistance.
final liveSpeechProvider =
    NotifierProvider.autoDispose<LiveSpeechController, LiveSpeechState>(
      LiveSpeechController.new,
    );

/// Formats [AnalyzeResponse] outputs into concise, accessible spoken scene
/// updates while stripping technical metadata and raw OCR text.
abstract final class LiveSceneFormatter {
  static const int defaultMaxSpokenLength = 240;

  /// Builds concise natural-language narration text from [response], or `null`
  /// when nothing useful can be announced.
  static String? buildConciseNarration(
    AnalyzeResponse response, {
    int maxLength = defaultMaxSpokenLength,
  }) {
    final generated = response.analysis.sceneDescription?.trim() ?? '';
    final summary = SceneSummary.fromResponse(response);

    if (generated.isNotEmpty) {
      return _condenseSentences(generated, maxLength: maxLength);
    }

    // When VLM output is unavailable and no objects were detected, avoid
    // repeating empty/static-button prompts continuously.
    if (summary.objects.isEmpty) {
      return summary.texts.isNotEmpty ? 'Readable text is visible.' : null;
    }

    return _condenseSentences(summary.description, maxLength: maxLength);
  }

  /// Extracts lowercase label counts for scene-change comparison.
  static Map<String, int> extractObjectCounts(AnalyzeResponse response) {
    final counts = <String, int>{};
    final summary = SceneSummary.fromResponse(response);
    for (final obj in summary.objects) {
      final key = obj.label.trim().toLowerCase();
      if (key.isEmpty) continue;
      counts.update(key, (value) => value + 1, ifAbsent: () => 1);
    }
    return counts;
  }

  /// Extracts labels of objects classified as relatively near.
  static Set<String> extractNearLabels(AnalyzeResponse response) {
    final summary = SceneSummary.fromResponse(response);
    return <String>{
      for (final obj in summary.objects)
        if (obj.isNear && obj.label.trim().isNotEmpty)
          obj.label.trim().toLowerCase(),
    };
  }

  /// Normalizes whitespace, casing, and trailing punctuation for deduplication.
  static String normalizeForComparison(String text) {
    final collapsed = text.toLowerCase().replaceAll(RegExp(r'\s+'), ' ').trim();
    return collapsed.replaceAll(RegExp(r'[.!?,;:\s]+$'), '');
  }

  static String _condenseSentences(String text, {required int maxLength}) {
    final collapsed = text.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (collapsed.length <= maxLength) {
      return collapsed;
    }

    // Prefer keeping 1-2 complete sentences within maxLength.
    final sentenceMatches = RegExp(r'[^.!?]+[.!?]?').allMatches(collapsed);
    final buffer = StringBuffer();
    for (final match in sentenceMatches) {
      final sentence = match.group(0)?.trim() ?? '';
      if (sentence.isEmpty) continue;
      final candidate = buffer.isEmpty
          ? sentence
          : '${buffer.toString()} $sentence';
      if (candidate.length <= maxLength) {
        buffer
          ..clear()
          ..write(candidate);
      } else {
        break;
      }
    }

    if (buffer.isNotEmpty) {
      return buffer.toString();
    }

    // Fall back to word-boundary truncation when the first sentence alone
    // exceeds maxLength.
    final slice = collapsed.substring(0, maxLength);
    final lastSpace = slice.lastIndexOf(' ');
    final head = lastSpace > 0 ? slice.substring(0, lastSpace) : slice;
    return '${head.replaceAll(RegExp(r'[,;:\s]+$'), '')}...';
  }
}

/// Speaks live scene changes via [speechProvider] without overlap, repeated
/// identical announcements, or blocking live camera/analysis on TTS errors.
class LiveSpeechController extends Notifier<LiveSpeechState> {
  int? _lastProcessedSequence;
  String? _lastSpokenNormalized;
  Map<String, int> _lastObjectCounts = const <String, int>{};
  Set<String> _lastNearLabels = const <String>{};
  LiveSpokenUpdate? _pendingUpdate;
  LiveSpokenUpdate? _inFlightUpdate;
  bool _isPausedByUserOrSession = false;
  bool _isStopped = false;

  @override
  LiveSpeechState build() {
    ref.listen<LiveAnalysisState>(liveAnalysisProvider, (previous, next) {
      if (next.status == LiveAnalysisStatus.paused) {
        unawaited(pause());
        return;
      }
      if (next.status == LiveAnalysisStatus.stopped) {
        unawaited(stop());
        return;
      }
      if (_isPausedByUserOrSession && next.isActive) {
        resume();
      }

      final response = next.latestResponse;
      final sequence = next.latestFrameSequence;
      if (response != null &&
          sequence != null &&
          sequence != _lastProcessedSequence &&
          next.isActive &&
          !_isPausedByUserOrSession &&
          !_isStopped) {
        _handleNewAnalysis(response, sequence);
      }
    });

    ref.listen<SpeechState>(speechProvider, (previous, next) {
      _handleSpeechTransition(previous, next);
    });

    ref.onDispose(() {
      _pendingUpdate = null;
      _inFlightUpdate = null;
    });

    return const LiveSpeechState();
  }

  /// Pauses continuous narration and stops any currently playing utterance.
  Future<void> pause() async {
    if (_isPausedByUserOrSession && state.status == LiveSpeechStatus.paused) {
      return;
    }
    _isPausedByUserOrSession = true;
    _pendingUpdate = null;
    _inFlightUpdate = null;
    state = state.copyWith(status: LiveSpeechStatus.paused, clearPending: true);
    await ref.read(speechProvider.notifier).stop();
  }

  /// Re-enables live narration after [pause].
  void resume() {
    _isStopped = false;
    _isPausedByUserOrSession = false;
    if (state.status == LiveSpeechStatus.paused ||
        state.status == LiveSpeechStatus.stopped) {
      state = state.copyWith(status: LiveSpeechStatus.idle, clearError: true);
    }
  }

  /// Stops live narration, clears queued updates, and resets deduplication history.
  Future<void> stop() async {
    if (_isStopped && state.status == LiveSpeechStatus.stopped) {
      return;
    }
    _isStopped = true;
    _isPausedByUserOrSession = false;
    _pendingUpdate = null;
    _inFlightUpdate = null;
    _lastSpokenNormalized = null;
    _lastObjectCounts = const <String, int>{};
    _lastNearLabels = const <String>{};
    _lastProcessedSequence = null;

    state = state.copyWith(
      status: LiveSpeechStatus.stopped,
      clearPending: true,
      clearError: true,
    );
    await ref.read(speechProvider.notifier).stop();
  }

  /// Processes a single [AnalyzeResponse] directly (useful when driven outside
  /// listener timing or re-enabling after idle).
  void onAnalysisResult(
    AnalyzeResponse response, {
    required int frameSequence,
  }) {
    if (_isPausedByUserOrSession || _isStopped) {
      return;
    }
    _handleNewAnalysis(response, frameSequence);
  }

  void _handleNewAnalysis(AnalyzeResponse response, int sequence) {
    _lastProcessedSequence = sequence;
    _isStopped = false;

    final text = LiveSceneFormatter.buildConciseNarration(response);
    if (text == null) {
      state = state.copyWith(suppressedCount: state.suppressedCount + 1);
      return;
    }

    final normalized = LiveSceneFormatter.normalizeForComparison(text);
    if (normalized.isEmpty || normalized == _lastSpokenNormalized) {
      final isDuplicate = normalized == _lastSpokenNormalized;

      if (isDuplicate) {
        _pendingUpdate = null;
      }

      state = state.copyWith(
        suppressedCount: state.suppressedCount + 1,
        clearPending: isDuplicate,
      );
      return;
    }

    final objectCounts = LiveSceneFormatter.extractObjectCounts(response);
    final nearLabels = LiveSceneFormatter.extractNearLabels(response);
    final priority = _classifyPriority(objectCounts, nearLabels);

    final update = LiveSpokenUpdate(
      text: text,
      normalizedText: normalized,
      frameSequence: sequence,
      priority: priority,
      objectCounts: objectCounts,
      nearLabels: nearLabels,
    );

    final speechState = ref.read(speechProvider);
    if (speechState.isActive) {
      if (priority == SceneChangePriority.high) {
        // Pre-empt ongoing narration cleanly when new near objects or object
        // composition changes appear; SpeechController stops prior playback
        // before starting so utterances never overlap.
        _pendingUpdate = null;
        _speakNow(update);
      } else {
        // Queue at most one pending wording update so ongoing narration can
        // finish without jarring mid-sentence cuts.
        final replacedPending = _pendingUpdate != null;
        _pendingUpdate = update;
        state = state.copyWith(
          pendingText: update.text,
          suppressedCount: state.suppressedCount + (replacedPending ? 1 : 0),
        );
      }
      return;
    }

    _speakNow(update);
  }

  void _speakNow(LiveSpokenUpdate update) {
    if (_isPausedByUserOrSession || _isStopped || !ref.mounted) {
      return;
    }
    _inFlightUpdate = update;
    _lastSpokenNormalized = update.normalizedText;
    _lastObjectCounts = update.objectCounts;
    _lastNearLabels = update.nearLabels;

    state = state.copyWith(
      status: LiveSpeechStatus.speaking,
      lastSpokenText: update.text,
      lastSpokenFrameSequence: update.frameSequence,
      clearPending: true,
      clearError: true,
    );

    unawaited(
      ref
          .read(speechProvider.notifier)
          .play(update.text, target: SpeechTarget.description),
    );
  }

  void _handleSpeechTransition(SpeechState? previous, SpeechState next) {
    if (!ref.mounted) return;

    switch (next.status) {
      case SpeechStatus.starting:
      case SpeechStatus.speaking:
        if (!_isPausedByUserOrSession && !_isStopped) {
          state = state.copyWith(
            status: LiveSpeechStatus.speaking,
            clearError: true,
          );
        }
      case SpeechStatus.paused:
        if (!_isStopped) {
          state = state.copyWith(status: LiveSpeechStatus.paused);
        }
      case SpeechStatus.finished:
        final completed = _inFlightUpdate;
        _inFlightUpdate = null;
        if (completed != null) {
          state = state.copyWith(
            status: _isPausedByUserOrSession
                ? LiveSpeechStatus.paused
                : (_isStopped
                      ? LiveSpeechStatus.stopped
                      : LiveSpeechStatus.idle),
            spokenCount: state.spokenCount + 1,
            clearError: true,
          );
        }
        final queued = _pendingUpdate;
        _pendingUpdate = null;
        if (queued != null && !_isPausedByUserOrSession && !_isStopped) {
          _speakNow(queued);
        } else if (queued == null && state.pendingText != null) {
          state = state.copyWith(clearPending: true);
        }
      case SpeechStatus.failed:
        _inFlightUpdate = null;
        _pendingUpdate = null;
        _lastSpokenNormalized = null;
        // Do not propagate TTS failure back to camera or analysis controllers.
        state = state.copyWith(
          status: LiveSpeechStatus.failed,
          clearPending: true,
          failureCount: state.failureCount + 1,
          lastErrorMessage:
              next.errorMessage ?? 'Live voice output encountered a problem.',
        );
      case SpeechStatus.idle:
        _inFlightUpdate = null;
        if (!_isPausedByUserOrSession &&
            !_isStopped &&
            state.status == LiveSpeechStatus.speaking) {
          state = state.copyWith(status: LiveSpeechStatus.idle);
        }
    }
  }

  SceneChangePriority _classifyPriority(
    Map<String, int> nextCounts,
    Set<String> nextNear,
  ) {
    final newNearObjects = nextNear.difference(_lastNearLabels);
    if (newNearObjects.isNotEmpty) {
      return SceneChangePriority.high;
    }
    if (!_mapsEqual(_lastObjectCounts, nextCounts)) {
      return SceneChangePriority.high;
    }
    return SceneChangePriority.normal;
  }

  static bool _mapsEqual(Map<String, int> a, Map<String, int> b) {
    if (a.length != b.length) return false;
    for (final entry in a.entries) {
      if (b[entry.key] != entry.value) return false;
    }
    return true;
  }
}
