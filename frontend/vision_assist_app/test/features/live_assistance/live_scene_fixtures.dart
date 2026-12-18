import 'package:vision_assist_app/shared/models/analysis_result.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/bounding_box.dart';
import 'package:vision_assist_app/shared/models/detected_object.dart';
import 'package:vision_assist_app/shared/models/image_metadata.dart';
import 'package:vision_assist_app/shared/models/module_status.dart';
import 'package:vision_assist_app/shared/models/recognized_text.dart';
import 'package:vision_assist_app/shared/models/relative_depth_estimate.dart';
import 'package:vision_assist_app/shared/models/timings_metadata.dart';

const _box = BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10);

/// Builds a live analysis result with [objects] far away and [near] close by.
AnalyzeResponse sceneResponse({
  String? description,
  List<String> objects = const [],
  List<String> near = const [],
  List<String> texts = const [],
  bool detectionFailed = false,
}) {
  DetectedObject object(String label, RelativeDepthCategory category) {
    return DetectedObject(
      label: label,
      confidence: 0.87,
      boundingBox: _box,
      relativeDepth: RelativeDepthEstimate(value: 0.5, category: category),
    );
  }

  const success = ModuleExecutionStatus(status: ModuleRunStatus.success);
  return AnalyzeResponse(
    requestId: 'req-1',
    status: AnalyzeOverallStatus.success,
    message: 'Completed.',
    image: const ImageMetadata(format: 'JPEG', width: 640, height: 480),
    analysis: AnalysisResult(
      objects: [
        for (final label in objects) object(label, RelativeDepthCategory.far),
        for (final label in near) object(label, RelativeDepthCategory.near),
      ],
      recognizedText: [
        for (final text in texts)
          RecognizedText(text: text, confidence: 0.91, boundingBox: _box),
      ],
      sceneDescription: description,
    ),
    moduleStatus: ModuleStatusSummary(
      objectDetection: detectionFailed
          ? const ModuleExecutionStatus(status: ModuleRunStatus.error)
          : success,
      ocr: success,
      depthEstimation: success,
      contextFusion: success,
      vlm: success,
    ),
    timingsMs: const TimingsMetadata(totalAnalysisMs: 100),
  );
}
