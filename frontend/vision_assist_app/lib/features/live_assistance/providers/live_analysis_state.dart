import '../../../shared/models/analyze_response.dart';

/// Processing status of live scene analysis.
enum LiveAnalysisStatus {
  /// Not started, paused, or waiting for the next captured frame.
  idle,

  /// One `/analyze` request is in progress.
  analyzing,

  /// The last request failed and the next attempt is delayed.
  waitingRetry,

  /// The session was stopped.
  stopped,

  /// The server rejected the request in a way that retrying cannot fix.
  error,
}

/// A completed analysis and the frame it describes.
class LiveAnalysisResult {
  const LiveAnalysisResult({
    required this.response,
    required this.sequence,
    required this.capturedAt,
  });

  final AnalyzeResponse response;

  /// Sequence number of the analyzed frame. Higher numbers are newer.
  final int sequence;

  /// When the analyzed frame was captured, so consumers can judge its age.
  final DateTime capturedAt;
}

/// Observable state of live scene analysis.
class LiveAnalysisState {
  const LiveAnalysisState({
    this.status = LiveAnalysisStatus.idle,
    this.latestResult,
    this.errorMessage,
    this.retryDelay,
  });

  final LiveAnalysisStatus status;

  /// Most recent successful analysis in this session, if any.
  final LiveAnalysisResult? latestResult;

  /// Message from the last failure, kept until an analysis succeeds.
  final String? errorMessage;

  /// Delay before the next attempt while [status] is
  /// [LiveAnalysisStatus.waitingRetry].
  final Duration? retryDelay;
}
