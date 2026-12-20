import '../../shared/models/analyze_response.dart';
import '../../shared/models/context_fusion_result.dart';
import '../../shared/models/detected_object.dart';
import '../../shared/models/module_status.dart';

/// User-facing details of one detected object.
class SceneObject {
  const SceneObject({
    required this.label,
    required this.details,
    required this.isNear,
    this.locationPhrase,
  });

  final String label;

  /// Confidence, relative depth, position, and nearby text, when available.
  final String details;
  final bool isNear;

  /// Human-readable frame location (e.g. "in the center of the image").
  final String? locationPhrase;
}

/// Readable summary of an [AnalyzeResponse], shared by the screen and speech.
///
/// Relative depth is described only in words, because the backend does not
/// measure physical distance.
class SceneSummary {
  const SceneSummary._({
    required this.description,
    required this.readableText,
    required this.objects,
    required this.texts,
    required this.depth,
    required this.notices,
    required this.isEmpty,
  });

  factory SceneSummary.fromResponse(AnalyzeResponse response) {
    final analysis = response.analysis;
    final modules = response.moduleStatus;
    final objects = _objects(response);
    final texts = [
      for (final item in analysis.recognizedText)
        if (isReadableText(item.text)) item.text.trim(),
    ];
    final generated = analysis.sceneDescription?.trim() ?? '';
    final searchedEverything =
        modules.objectDetection.status == ModuleRunStatus.success &&
        modules.ocr.status == ModuleRunStatus.success;
    final hasNoFindings = objects.isEmpty && texts.isEmpty && generated.isEmpty;

    return SceneSummary._(
      description: _limit(
        generated.isNotEmpty
            ? generated
            : _fallbackDescription(objects, texts, searchedEverything),
      ),
      readableText: _joinReadableText(texts),
      objects: objects,
      texts: texts,
      depth: _depth(response),
      notices: _notices(modules),
      isEmpty: hasNoFindings && searchedEverything,
    );
  }

  /// Whether recognized [text] has a letter or digit worth showing or reading
  /// aloud. Symbol-only strings such as `|`, `--` or `::` are OCR noise from
  /// edges and textures. The backend drops them too, and also drops text
  /// below its confidence threshold (`OCR_MIN_CONFIDENCE`).
  static bool isReadableText(String text) => _letterOrDigit.hasMatch(text);

  static final RegExp _letterOrDigit = RegExp(r'[\p{L}\p{N}]', unicode: true);

  /// Android speech engines reject text longer than 4000 characters.
  static const int maxDescriptionLength = 3500;

  /// Natural-language description shown on screen and read by Play Description.
  final String description;

  /// Combined recognized text for explicit Read Text playback, or `null`.
  final String? readableText;
  final List<SceneObject> objects;
  final List<String> texts;

  /// Relative depth of the whole image, or `null` when unavailable.
  final String? depth;

  /// Explanations for analysis modules that did not produce results.
  final List<String> notices;

  /// Whether the analysis ran but found nothing to describe.
  final bool isEmpty;

  static List<SceneObject> _objects(AnalyzeResponse response) {
    final detected = response.analysis.objects;
    final fused = response.analysis.context?.objects ?? const <FusedObject>[];
    // Fused objects add position and text, but fusion can drop some objects.
    if (fused.isNotEmpty && fused.length >= detected.length) {
      return [
        for (final item in fused)
          _object(
            label: item.label,
            confidence: item.confidence,
            category: item.relativeDepth?.category,
            position: item.imagePosition,
            texts: [
              for (final text in item.associatedText)
                if (isReadableText(text.text)) text.text.trim(),
            ],
          ),
      ];
    }
    return [
      for (final DetectedObject item in detected)
        _object(
          label: item.label,
          confidence: item.confidence,
          category: item.relativeDepth?.category,
        ),
    ];
  }

  static SceneObject _object({
    required String label,
    required double confidence,
    RelativeDepthCategory? category,
    ImagePosition? position,
    List<String> texts = const [],
  }) {
    final locationPhrase = _position(position);
    final details = <String>[
      ?_proximity(category),
      ?locationPhrase,
      '${(confidence * 100).round()}% confidence',
      if (texts.isNotEmpty) 'text: ${texts.join(', ')}',
    ];
    return SceneObject(
      label: _capitalize(label),
      details: _capitalize(details.join(', ')),
      isNear: category == RelativeDepthCategory.near,
      locationPhrase: locationPhrase,
    );
  }

  static String? _proximity(RelativeDepthCategory? category) {
    return switch (category) {
      RelativeDepthCategory.near => 'relatively near',
      RelativeDepthCategory.middle => 'at middle depth',
      RelativeDepthCategory.far => 'relatively far',
      RelativeDepthCategory.unknown || null => null,
    };
  }

  static String? _position(ImagePosition? position) {
    if (position == null ||
        position.horizontal.isUnknown ||
        position.vertical.isUnknown) {
      return null;
    }
    final words = [
      if (position.vertical != VerticalPosition.middle)
        position.vertical.jsonValue,
      if (position.horizontal != HorizontalPosition.center)
        position.horizontal.jsonValue,
    ];
    if (words.isEmpty) {
      return 'in the center of the image';
    }
    final preposition = position.vertical == VerticalPosition.middle
        ? 'on'
        : 'at';
    return '$preposition the ${words.join(' ')} of the image';
  }

  static String? _depth(AnalyzeResponse response) {
    final depth = response.analysis.depth;
    if (depth == null || depth.status != ModuleRunStatus.success) {
      return null;
    }
    String percent(double ratio) => '${(ratio * 100).round()}%';
    final summary = depth.summary;
    return 'Near areas: ${percent(summary.nearRegionRatio)}. '
        'Middle areas: ${percent(summary.middleRegionRatio)}. '
        'Far areas: ${percent(summary.farRegionRatio)}.';
  }

  static List<String> _notices(ModuleStatusSummary modules) {
    return [
      ?_notice('Object detection', modules.objectDetection),
      ?_notice('Text reading', modules.ocr),
      ?_notice('Relative depth', modules.depthEstimation),
      ?_notice('Object position', modules.contextFusion),
      ?_notice('The AI scene description', modules.vlm),
    ];
  }

  static String? _notice(String name, ModuleExecutionStatus module) {
    return switch (module.status) {
      ModuleRunStatus.success => null,
      ModuleRunStatus.disabled => '$name is turned off on the server.',
      ModuleRunStatus.error ||
      ModuleRunStatus.unknown => '$name was not available for this image.',
    };
  }

  static const Map<String, String> _irregularPlurals = <String, String>{
    'person': 'people',
    'mouse': 'mice',
    'knife': 'knives',
    'sheep': 'sheep',
    'wine glass': 'wine glasses',
    'sports ball': 'sports balls',
    'baseball bat': 'baseball bats',
    'baseball glove': 'baseball gloves',
    'tennis racket': 'tennis rackets',
    'traffic light': 'traffic lights',
    'fire hydrant': 'fire hydrants',
    'stop sign': 'stop signs',
    'parking meter': 'parking meters',
    'potted plant': 'potted plants',
    'dining table': 'dining tables',
    'cell phone': 'cell phones',
    'hair drier': 'hair driers',
  };

  static String? _joinReadableText(List<String> texts) {
    if (texts.isEmpty) return null;
    final parts = <String>[];
    for (final raw in texts) {
      final text = raw.trim();
      if (text.isEmpty) continue;
      final endsWithPunctuation =
          text.endsWith('.') || text.endsWith('!') || text.endsWith('?');
      parts.add(endsWithPunctuation ? text : '$text.');
    }
    if (parts.isEmpty) return null;
    return _limit(parts.join(' '));
  }

  static String _fallbackDescription(
    List<SceneObject> objects,
    List<String> texts,
    bool searchedEverything,
  ) {
    if (objects.isEmpty && texts.isEmpty) {
      return searchedEverything
          ? 'No objects or text were found in this image.'
          : 'There is not enough information to describe this image.';
    }
    if (objects.isEmpty) {
      return 'Readable text is visible in this image. Use Read Text to hear it.';
    }

    final groups = <_ObjectGroup>[];
    final byLabel = <String, int>{};
    for (final item in objects) {
      final key = item.label.toLowerCase();
      final existingIndex = byLabel[key];
      if (existingIndex == null) {
        byLabel[key] = groups.length;
        groups.add(
          _ObjectGroup(
            label: key,
            count: 1,
            firstLocation: item.locationPhrase,
            nearCount: item.isNear ? 1 : 0,
            nearLocation: item.isNear ? item.locationPhrase : null,
          ),
        );
      } else {
        groups[existingIndex] = groups[existingIndex].add(item);
      }
    }

    final sentences = <String>[];
    final primary = groups.first;
    final onlySingleObject = groups.length == 1 && primary.count == 1;

    if (primary.count == 1) {
      final nearClause = onlySingleObject && primary.nearCount > 0
          ? ' relatively close'
          : '';
      final locationClause = primary.firstLocation != null
          ? ' ${primary.firstLocation}'
          : '';
      sentences.add(
        'There is ${_singularPhrase(primary.label)}$nearClause$locationClause.',
      );
    } else {
      sentences.add(
        'There are ${primary.count} ${_pluralize(primary.label)} in the image.',
      );
    }

    if (groups.length > 1) {
      final extras = groups.skip(1).take(2).map((group) {
        if (group.count == 1) {
          return _capitalize(_singularPhrase(group.label));
        }
        return '${group.count} ${_pluralize(group.label)}';
      }).toList();
      final joined = extras.length == 1
          ? extras.first
          : '${extras.first} and ${extras.last.toLowerCase()}';
      final verb = (groups[1].count > 1 || extras.length > 1) ? 'are' : 'is';
      sentences.add('$joined $verb also visible.');
    }

    if (!onlySingleObject) {
      final nearGroup = groups
          .where((group) => group.nearCount > 0)
          .cast<_ObjectGroup?>()
          .firstOrNull;
      if (nearGroup != null) {
        final subject = nearGroup.nearCount == 1
            ? _capitalize(_singularPhrase(nearGroup.label))
            : '${nearGroup.nearCount} ${_pluralize(nearGroup.label)}';
        final verb = nearGroup.nearCount == 1 ? 'appears' : 'appear';
        final location = nearGroup.nearLocation != null
            ? ' ${nearGroup.nearLocation}'
            : '';
        sentences.add('$subject $verb relatively close$location.');
      }
    }

    return sentences.join(' ');
  }

  static String _singularPhrase(String label) {
    final trimmed = label.trim().toLowerCase();
    if (trimmed.isEmpty) return 'an object';
    const vowels = <String>{'a', 'e', 'i', 'o', 'u'};
    final article = vowels.contains(trimmed[0]) ? 'an' : 'a';
    return '$article $trimmed';
  }

  static String _pluralize(String label) {
    final trimmed = label.trim().toLowerCase();
    final irregular = _irregularPlurals[trimmed];
    if (irregular != null) return irregular;
    if (trimmed.endsWith('s') ||
        trimmed.endsWith('x') ||
        trimmed.endsWith('z') ||
        trimmed.endsWith('ch') ||
        trimmed.endsWith('sh')) {
      return '${trimmed}es';
    }
    if (trimmed.length > 1 &&
        trimmed.endsWith('y') &&
        !'aeiou'.contains(trimmed[trimmed.length - 2])) {
      return '${trimmed.substring(0, trimmed.length - 1)}ies';
    }
    return '${trimmed}s';
  }

  static String _limit(String text) {
    return text.length <= maxDescriptionLength
        ? text
        : '${text.substring(0, maxDescriptionLength)}...';
  }

  static String _capitalize(String text) {
    return text.isEmpty ? text : text[0].toUpperCase() + text.substring(1);
  }
}

class _ObjectGroup {
  const _ObjectGroup({
    required this.label,
    required this.count,
    required this.firstLocation,
    required this.nearCount,
    required this.nearLocation,
  });

  final String label;
  final int count;
  final String? firstLocation;
  final int nearCount;
  final String? nearLocation;

  _ObjectGroup add(SceneObject item) {
    return _ObjectGroup(
      label: label,
      count: count + 1,
      firstLocation: firstLocation ?? item.locationPhrase,
      nearCount: nearCount + (item.isNear ? 1 : 0),
      nearLocation: nearLocation ?? (item.isNear ? item.locationPhrase : null),
    );
  }
}
