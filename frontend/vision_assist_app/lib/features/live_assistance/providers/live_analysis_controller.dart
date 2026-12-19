import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/errors/api_exceptions.dart';
import '../../../shared/models/analyze_response.dart';
import '../../analysis/providers/analysis_providers.dart';
import '../../image_acquisition/providers/image_acquisition_providers.dart';
import 'live_analysis_state.dart';
import 'live_camera_controller.dart';
import 'live_camera_state.dart';
import 'periodic_frame_controller.dart';
import 'periodic_frame_state.dart';

/// Factory used to schedule one-shot retry backoff timers (overridable in tests).
typedef LiveDelayTimerFactory = Timer Function(
  Duration delay,
  void Function() callback,
);

/// Provides the one-shot backoff timer factory for [LiveAnalysisController].
final liveBackoffTimerFactoryProvider = Provider<LiveDelayTimerFactory>(
  (ref) => Timer.new,
);

/// Orchestrates single-flight live frame analysis with throttling and cancellation.
final liveAnalysisProvider =
    NotifierProvider.autoDispose<LiveAnalysisController, LiveAnalysisState>(
      LiveAnalysisController.new,
    );

/// Coordinates sampled frames from [periodicFrameProvider] and `POST /analyze`
/// requests through [analysisRepositoryProvider].
///
/// Guarantees at most one active `/analyze` request at any time, drops stale
/// frames via latest-frame handoff, handles `503 service_busy` backoff and
/// network/timeout failures gracefully, and cancels in-flight work on pause/stop.
class LiveAnalysisController extends Notifier<LiveAnalysisState> {
  static const Duration defaultBusyBackoff = Duration(seconds: 5);

  int _generation = 0;
  bool _isInFlight = false;
  CancelToken? _activeCancelToken;
  Timer? _backoffTimer;

  @override
  LiveAnalysisState build() {
    // React to newly sampled frames without building an unbounded queue.
    ref.listen<PeriodicFrameState>(periodicFrameProvider, (previous, next) {
      if (next.latestFrame != null &&
          state.status == LiveAnalysisStatus.ready &&
          !_isInFlight) {
        unawaited(_processNextAvailableFrame());
      }
    });

    // Pause orchestration and cancel active uploads if the camera suspends or fails.
    ref.listen<LiveCameraState>(liveCameraProvider, (previous, next) {
      if (next is! LiveCameraReady && state.isActive) {
        unawaited(pause());
      }
    });

    ref.onDispose(() {
      _generation++;
      _cancelBackoffTimer();
      _cancelInFlightRequest('Live analysis disposed.');
    });

    return const LiveAnalysisState();
  }

  /// Starts live frame analysis orchestration if [liveCameraProvider] is ready.
  Future<void> start() async {
    if (ref.read(liveCameraProvider) is! LiveCameraReady) {
      return;
    }

    _generation++;
    _cancelBackoffTimer();
    _cancelInFlightRequest('Live analysis restarted.');
    _isInFlight = false;

    state = state.copyWith(
      status: LiveAnalysisStatus.ready,
      clearLatestResponse: true,
      clearActiveFrame: true,
      clearRetryAfter: true,
      clearError: true,
    );

    final frameController = ref.read(periodicFrameProvider.notifier);
    await frameController.start();
    if (!ref.mounted || state.status != LiveAnalysisStatus.ready) {
      return;
    }

    await _processNextAvailableFrame();
  }

  /// Pauses orchestration, cancels any in-flight `/analyze` request, and pauses
  /// periodic frame capture.
  Future<void> pause() async {
    if (!state.isActive) {
      return;
    }

    _generation++;
    _cancelBackoffTimer();
    final cancelled = _cancelInFlightRequest('Live analysis paused.');
    _isInFlight = false;

    state = state.copyWith(
      status: LiveAnalysisStatus.paused,
      clearActiveFrame: true,
      clearRetryAfter: true,
      cancelledCount: state.cancelledCount + (cancelled ? 1 : 0),
    );

    await ref.read(periodicFrameProvider.notifier).pause();
  }

  /// Resumes orchestration and periodic capture after [pause].
  Future<void> resume() async {
    if (state.status != LiveAnalysisStatus.paused) {
      return;
    }
    if (ref.read(liveCameraProvider) is! LiveCameraReady) {
      return;
    }

    _cancelBackoffTimer();
    _isInFlight = false;
    state = state.copyWith(
      status: LiveAnalysisStatus.ready,
      clearActiveFrame: true,
      clearRetryAfter: true,
      clearError: true,
    );

    final frameController = ref.read(periodicFrameProvider.notifier);
    await frameController.resume();
    if (!ref.mounted || state.status != LiveAnalysisStatus.ready) {
      return;
    }

    await _processNextAvailableFrame();
  }

  /// Stops live analysis, cancels any active HTTP request, and cleans up
  /// frame scheduler state and temporary files.
  Future<void> stop() async {
    _generation++;
    _cancelBackoffTimer();
    final cancelled = _cancelInFlightRequest('Live analysis stopped.');
    _isInFlight = false;

    state = state.copyWith(
      status: LiveAnalysisStatus.stopped,
      clearLatestResponse: true,
      clearActiveFrame: true,
      clearRetryAfter: true,
      clearError: true,
      cancelledCount: state.cancelledCount + (cancelled ? 1 : 0),
    );

    await ref.read(periodicFrameProvider.notifier).stop();
  }

  /// Resets orchestration back to [LiveAnalysisStatus.idle] before restarting
  /// the live preview session.
  void reset() {
    _generation++;
    _cancelBackoffTimer();
    _cancelInFlightRequest('Live analysis reset.');
    _isInFlight = false;

    state = state.copyWith(
      status: LiveAnalysisStatus.idle,
      clearLatestResponse: true,
      clearActiveFrame: true,
      clearRetryAfter: true,
      clearError: true,
    );
  }

  Future<void> _processNextAvailableFrame() async {
    while (ref.mounted &&
        state.status == LiveAnalysisStatus.ready &&
        !_isInFlight) {
      final frameController = ref.read(periodicFrameProvider.notifier);
      final frame = frameController.takeLatestFrame();
      if (frame == null) {
        return;
      }

      final files = ref.read(imageFileServiceProvider);
      final generation = _generation;
      final token = CancelToken();
      _isInFlight = true;
      _activeCancelToken = token;

      state = state.copyWith(
        status: LiveAnalysisStatus.analyzing,
        activeFrameSequence: frame.sequence,
        clearRetryAfter: true,
      );

      try {
        final response = await ref
            .read(analysisRepositoryProvider)
            .analyzeImage(frame.image, cancelToken: token);

        if (!_isCurrentGeneration(generation)) {
          return;
        }

        if (response.status == AnalyzeOverallStatus.error) {
          state = state.copyWith(
            status: LiveAnalysisStatus.ready,
            clearActiveFrame: true,
            failureCount: state.failureCount + 1,
            clearRetryAfter: true,
            lastErrorMessage:
                'Live scene analysis failed. Trying again shortly.',
          );
        } else {
          final isNewerFrame =
              frame.sequence > (state.latestFrameSequence ?? 0);
          state = state.copyWith(
            status: LiveAnalysisStatus.ready,
            latestResponse: isNewerFrame ? response : null,
            latestFrameSequence: isNewerFrame ? frame.sequence : null,
            clearActiveFrame: true,
            completedCount: state.completedCount + 1,
            clearRetryAfter: true,
            clearError: true,
          );
        }
      } on RequestCancelledException {
        if (!_isCurrentGeneration(generation)) {
          return;
        }
        state = state.copyWith(
          status: LiveAnalysisStatus.ready,
          clearActiveFrame: true,
          cancelledCount: state.cancelledCount + 1,
        );
      } on HttpApiException catch (exc) {
        if (!_isCurrentGeneration(generation)) {
          return;
        }
        if (exc.statusCode == 401 || exc.statusCode == 403) {
          _cancelBackoffTimer();
          state = state.copyWith(
            status: LiveAnalysisStatus.paused,
            clearActiveFrame: true,
            clearRetryAfter: true,
            failureCount: state.failureCount + 1,
            lastErrorMessage: exc.message,
          );
          unawaited(ref.read(periodicFrameProvider.notifier).pause());
          return;
        }
        if (_shouldBackoff(exc)) {
          final delay = _resolveBackoff(exc.retryAfter);
          state = state.copyWith(
            status: LiveAnalysisStatus.backingOff,
            clearActiveFrame: true,
            retryAfter: delay,
            lastErrorMessage: exc.message,
          );
          _scheduleBackoffRecovery(delay, generation);
          return;
        }
        state = state.copyWith(
          status: LiveAnalysisStatus.ready,
          clearActiveFrame: true,
          failureCount: state.failureCount + 1,
          lastErrorMessage: exc.message,
        );
      } on ApiException catch (exc) {
        if (!_isCurrentGeneration(generation)) {
          return;
        }
        state = state.copyWith(
          status: LiveAnalysisStatus.ready,
          clearActiveFrame: true,
          failureCount: state.failureCount + 1,
          lastErrorMessage: exc.message,
        );
      } catch (_) {
        if (!_isCurrentGeneration(generation)) {
          return;
        }
        state = state.copyWith(
          status: LiveAnalysisStatus.ready,
          clearActiveFrame: true,
          failureCount: state.failureCount + 1,
          lastErrorMessage: 'Live scene analysis failed. Trying again shortly.',
        );
      } finally {
        if (identical(_activeCancelToken, token)) {
          _activeCancelToken = null;
        }
        if (generation == _generation) {
          _isInFlight = false;
        }
        await files.deleteCapture(frame.image);
      }
    }
  }

  bool _isCurrentGeneration(int generation) =>
      ref.mounted && generation == _generation;

  bool _cancelInFlightRequest(String reason) {
    final token = _activeCancelToken;
    _activeCancelToken = null;
    if (token != null && !token.isCancelled) {
      token.cancel(reason);
      return true;
    }
    return false;
  }

  void _cancelBackoffTimer() {
    _backoffTimer?.cancel();
    _backoffTimer = null;
  }

  void _scheduleBackoffRecovery(Duration delay, int generation) {
    _cancelBackoffTimer();
    final createTimer = ref.read(liveBackoffTimerFactoryProvider);
    _backoffTimer = createTimer(delay, () {
      _backoffTimer = null;
      if (!_isCurrentGeneration(generation) ||
          state.status != LiveAnalysisStatus.backingOff) {
        return;
      }
      state = state.copyWith(
        status: LiveAnalysisStatus.ready,
        clearRetryAfter: true,
      );
      unawaited(_processNextAvailableFrame());
    });
  }

  static bool _shouldBackoff(HttpApiException exc) =>
      exc.statusCode == 503 ||
      exc.errorCode == 'service_busy' ||
      exc.statusCode == 429 ||
      exc.errorCode == 'rate_limit_exceeded';

  static Duration _resolveBackoff(Duration? retryAfter) {
    if (retryAfter != null && retryAfter > Duration.zero) {
      return retryAfter;
    }
    return defaultBusyBackoff;
  }
}
