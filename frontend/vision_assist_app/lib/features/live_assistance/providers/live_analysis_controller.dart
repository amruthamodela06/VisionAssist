import 'dart:async';

import 'package:dio/dio.dart' show CancelToken;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/errors/api_exceptions.dart';
import '../../analysis/providers/analysis_providers.dart';
import '../../image_acquisition/providers/image_acquisition_providers.dart';
import 'live_analysis_state.dart';
import 'live_camera_controller.dart';
import 'live_camera_state.dart';
import 'periodic_frame_controller.dart';
import 'periodic_frame_state.dart';

/// Factory used to create one-shot retry timers (overridable in tests).
typedef RetryTimerFactory = Timer Function(
  Duration delay,
  void Function() callback,
);

/// Provides the timer factory for delayed analysis retries.
final retryTimerFactoryProvider = Provider<RetryTimerFactory>(
  (ref) => Timer.new,
);

/// Analyzes sampled live frames from [periodicFrameProvider].
final liveAnalysisProvider =
    NotifierProvider.autoDispose<LiveAnalysisController, LiveAnalysisState>(
      LiveAnalysisController.new,
    );

/// Sends live frames to `/analyze` one at a time.
///
/// While a request or retry delay is pending, [PeriodicFrameController] keeps
/// only the newest frame, so a slow backend never builds up a queue.
class LiveAnalysisController extends Notifier<LiveAnalysisState> {
  static const Duration _minRetryDelay = Duration(seconds: 2);
  static const Duration _maxRetryDelay = Duration(seconds: 30);

  bool _isSessionActive = false;

  /// Stays true until the request has really ended, even after cancellation,
  /// so that a quick restart cannot run two requests at once.
  bool _isRequestInFlight = false;

  /// Identifies the current work so that stale results are discarded.
  int _operation = 0;
  int _failureCount = 0;
  CancelToken? _cancelToken;
  Timer? _retryTimer;

  @override
  LiveAnalysisState build() {
    ref.listen(periodicFrameProvider, _onFramesChanged);
    ref.onDispose(() {
      _isSessionActive = false;
      _cancelWork();
    });
    return const LiveAnalysisState();
  }

  /// Starts a new session if the live camera is ready.
  Future<void> start() async {
    if (ref.read(liveCameraProvider) is! LiveCameraReady) return;

    _cancelWork();
    _failureCount = 0;
    _isSessionActive = true;
    state = const LiveAnalysisState();
    await _frames.start();
  }

  /// Pauses frame capture, which also cancels any analysis in progress.
  Future<void> pause() => _frames.pause();

  /// Resumes frame capture after [pause].
  Future<void> resume() => _frames.resume();

  /// Ends the session, cancels pending work, and deletes any waiting frame.
  Future<void> stop() async {
    _isSessionActive = false;
    _cancelWork();
    _emit(LiveAnalysisStatus.stopped);
    await _frames.stop();
  }

  PeriodicFrameController get _frames =>
      ref.read(periodicFrameProvider.notifier);

  /// Follows the frame scheduler, which also pauses when the camera closes.
  void _onFramesChanged(PeriodicFrameState? previous, PeriodicFrameState next) {
    if (!_isSessionActive) return;

    switch (next.status) {
      case FrameSchedulerStatus.idle:
        break;
      case FrameSchedulerStatus.running:
        if (next.latestFrame != null) {
          // Deferred because taking a frame updates the provider that is
          // currently notifying this listener.
          scheduleMicrotask(_analyzeNextFrame);
        }
      case FrameSchedulerStatus.paused:
        if (previous?.status == FrameSchedulerStatus.paused) return;
        _cancelWork();
        _emit(LiveAnalysisStatus.idle);
        scheduleMicrotask(_discardPausedFrame);
      case FrameSchedulerStatus.stopped:
        _isSessionActive = false;
        _cancelWork();
        _emit(LiveAnalysisStatus.stopped);
    }
  }

  void _analyzeNextFrame() {
    if (!ref.mounted ||
        !_isSessionActive ||
        _isRequestInFlight ||
        _retryTimer != null ||
        !ref.read(periodicFrameProvider).isRunning) {
      return;
    }
    final frame = _frames.takeLatestFrame();
    if (frame != null) {
      unawaited(_analyze(frame));
    }
  }

  Future<void> _analyze(CapturedFrame frame) async {
    // Read before awaiting, because the provider may be disposed meanwhile.
    final repository = ref.read(analysisRepositoryProvider);
    final files = ref.read(imageFileServiceProvider);
    final operation = ++_operation;
    final cancelToken = _cancelToken = CancelToken();
    _isRequestInFlight = true;
    _emit(LiveAnalysisStatus.analyzing, errorMessage: state.errorMessage);

    try {
      final response = await repository.analyzeImage(
        frame.image,
        cancelToken: cancelToken,
      );
      if (_isCurrent(operation)) {
        _failureCount = 0;
        state = LiveAnalysisState(
          latestResult: LiveAnalysisResult(
            response: response,
            sequence: frame.sequence,
            capturedAt: frame.capturedAt,
          ),
        );
      }
    } catch (error) {
      if (_isCurrent(operation)) {
        _handleFailure(error);
      }
    } finally {
      _isRequestInFlight = false;
      unawaited(files.deleteCapture(frame.image));
      _analyzeNextFrame();
    }
  }

  void _handleFailure(Object error) {
    final message = error is ApiException
        ? error.message
        : 'Could not analyze the live camera view.';

    if (!_canRetry(error)) {
      _isSessionActive = false;
      _cancelWork();
      _emit(LiveAnalysisStatus.error, errorMessage: message);
      unawaited(_frames.stop());
      return;
    }

    final delay = _nextRetryDelay(
      error is ApiException ? error.retryAfter : null,
    );
    _retryTimer = ref.read(retryTimerFactoryProvider)(delay, _onRetryElapsed);
    _emit(
      LiveAnalysisStatus.waitingRetry,
      errorMessage: message,
      retryDelay: delay,
    );
  }

  /// Continues with the newest frame. The failed frame is already out of date.
  void _onRetryElapsed() {
    _retryTimer = null;
    _emit(LiveAnalysisStatus.idle, errorMessage: state.errorMessage);
    _analyzeNextFrame();
  }

  /// Doubles the delay after each failure, but never retries before the
  /// server's `Retry-After`.
  Duration _nextRetryDelay(Duration? retryAfter) {
    var delay = _minRetryDelay;
    for (var i = 0; i < _failureCount && delay < _maxRetryDelay; i++) {
      delay *= 2;
    }
    _failureCount++;
    if (delay > _maxRetryDelay) delay = _maxRetryDelay;
    return retryAfter != null && retryAfter > delay ? retryAfter : delay;
  }

  /// Most `4xx` responses would repeat for every frame, so they end the session.
  static bool _canRetry(Object error) {
    if (error is! HttpApiException) return true;
    final statusCode = error.statusCode ?? 500;
    return statusCode >= 500 || statusCode == 408 || statusCode == 429;
  }

  Future<void> _discardPausedFrame() async {
    if (!ref.mounted || !ref.read(periodicFrameProvider).isPaused) return;
    final frame = _frames.takeLatestFrame();
    if (frame != null) {
      await _frames.releaseFrame(frame);
    }
  }

  bool _isCurrent(int operation) => ref.mounted && operation == _operation;

  void _cancelWork() {
    _operation++;
    _cancelToken?.cancel();
    _cancelToken = null;
    _retryTimer?.cancel();
    _retryTimer = null;
  }

  void _emit(
    LiveAnalysisStatus status, {
    String? errorMessage,
    Duration? retryDelay,
  }) {
    state = LiveAnalysisState(
      status: status,
      latestResult: state.latestResult,
      errorMessage: errorMessage,
      retryDelay: retryDelay,
    );
  }
}
