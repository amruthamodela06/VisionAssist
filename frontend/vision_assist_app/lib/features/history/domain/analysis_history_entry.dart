import '../../../shared/models/analyze_response.dart';
import '../../../shared/models/image_input.dart';
import '../../analysis/scene_summary.dart';

/// Persisted snapshot of a single-shot camera or gallery scene analysis.
class AnalysisHistoryEntry {
  const AnalysisHistoryEntry({
    required this.id,
    required this.createdAt,
    required this.source,
    this.imagePath,
    required this.response,
  });

  factory AnalysisHistoryEntry.fromJson(Map<String, dynamic> json) {
    final id = json['id'];
    if (id is! String || id.trim().isEmpty) {
      throw const FormatException('Missing history entry id.');
    }

    final createdAtRaw = json['created_at'];
    if (createdAtRaw is! String) {
      throw const FormatException('Missing history entry created_at.');
    }
    final createdAt = DateTime.tryParse(createdAtRaw)?.toUtc();
    if (createdAt == null) {
      throw const FormatException(
        'Invalid history entry created_at timestamp.',
      );
    }

    final sourceRaw = json['source'];
    final source = switch (sourceRaw) {
      'camera' => ImageSourceType.camera,
      'gallery' => ImageSourceType.gallery,
      _ => throw const FormatException('Invalid history entry source.'),
    };

    final rawImagePath = json['image_path'];
    final imagePath = rawImagePath is String && rawImagePath.trim().isNotEmpty
        ? rawImagePath.trim()
        : null;

    final rawResponse = json['response'];
    if (rawResponse is! Map<String, dynamic>) {
      throw const FormatException('Missing history entry response.');
    }

    return AnalysisHistoryEntry(
      id: id.trim(),
      createdAt: createdAt,
      source: source,
      imagePath: imagePath,
      response: AnalyzeResponse.fromJson(rawResponse),
    );
  }

  final String id;
  final DateTime createdAt;
  final ImageSourceType source;
  final String? imagePath;
  final AnalyzeResponse response;

  String get sourceLabel => switch (source) {
    ImageSourceType.camera => 'Camera',
    ImageSourceType.gallery => 'Gallery',
  };

  /// Concise spoken/summary preview derived deterministically from [response].
  String get previewDescription =>
      SceneSummary.fromResponse(response).description;

  AnalysisHistoryEntry copyWith({
    String? id,
    DateTime? createdAt,
    ImageSourceType? source,
    String? imagePath,
    bool clearImagePath = false,
    AnalyzeResponse? response,
  }) {
    return AnalysisHistoryEntry(
      id: id ?? this.id,
      createdAt: createdAt ?? this.createdAt,
      source: source ?? this.source,
      imagePath: clearImagePath ? null : (imagePath ?? this.imagePath),
      response: response ?? this.response,
    );
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'id': id,
      'created_at': createdAt.toUtc().toIso8601String(),
      'source': source.name,
      if (imagePath != null) 'image_path': imagePath,
      'response': response.toJson(),
    };
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is AnalysisHistoryEntry &&
            runtimeType == other.runtimeType &&
            id == other.id &&
            createdAt.toUtc() == other.createdAt.toUtc() &&
            source == other.source &&
            imagePath == other.imagePath &&
            response == other.response;
  }

  @override
  int get hashCode =>
      Object.hash(id, createdAt.toUtc(), source, imagePath, response);
}
