import 'dart:math' as math;

import '../../shared/models/analysis_result.dart';
import '../../shared/models/analyze_response.dart';
import '../../shared/models/module_status.dart';
import '../analysis/scene_summary.dart';

/// Something worth announcing about an object type, most important first.
enum _FindingKind { near, several, visible }

typedef _Finding = ({String label, _FindingKind kind});

/// Speakable content of one live analysis, and what is new in it.
///
/// The AI model words the same scene differently each time, so detected objects
/// decide what is new. Wording matters only when it changes almost completely.
class LiveSceneUpdate {
  LiveSceneUpdate._({
    required this._findings,
    required this._sentences,
    required this._words,
    required this.hasDetections,
  });

  factory LiveSceneUpdate.fromResponse(AnalyzeResponse response) {
    final counts = <String, int>{};
    final near = <String>{};
    for (final object in SceneSummary.fromResponse(response).objects) {
      final label = object.label.toLowerCase();
      counts[label] = (counts[label] ?? 0) + 1;
      if (object.isNear) near.add(label);
    }

    final described = _describedSentences(response);
    return LiveSceneUpdate._(
      findings: {
        for (final MapEntry(key: label, value: count) in counts.entries) ...{
          (label: label, kind: _FindingKind.visible),
          if (count >= _severalCount)
            (label: label, kind: _FindingKind.several),
          if (near.contains(label)) (label: label, kind: _FindingKind.near),
        },
      },
      sentences: [
        if (described.isNotEmpty)
          ...described.take(_maxSentences)
        else if (counts.isNotEmpty)
          _objectSummary(response),
      ],
      words: _significantWords(described),
      hasDetections:
          response.moduleStatus.objectDetection.status ==
          ModuleRunStatus.success,
    );
  }

  static const int _maxSentences = 2;
  static const int _severalCount = 3;

  /// Descriptions of one scene shared at least 14% of their main words when
  /// measured with Moondream, so anything below this is a different scene.
  static const double _minWordOverlap = 0.14;

  final Set<_Finding> _findings;
  final List<String> _sentences;

  /// Main words of the AI description, or empty when there is none.
  final Set<String> _words;

  /// Whether object detection ran, so a missing object is really absent.
  final bool hasDetections;

  /// Returns what to say after [spoken], or `null` when nothing is new.
  ///
  /// An object is also new when it was missing from all [recent] updates, so
  /// that someone who leaves and returns is announced again. One missed
  /// detection is not enough.
  String? announcementSince(
    LiveSceneUpdate? spoken, {
    List<LiveSceneUpdate> recent = const [],
  }) {
    if (spoken == null) return _join(_sentences);

    final wasAbsent = recent.length >= 2;
    final changes = _changes({
      for (final finding in _findings)
        if (!spoken._findings.contains(finding) ||
            (wasAbsent &&
                recent.every((item) => !item._findings.contains(finding))))
          finding,
    });
    if (changes.isNotEmpty) {
      return _join([
        ...changes.take(_maxSentences),
        // The object summary would only repeat the changes.
        if (_words.isNotEmpty) _sentences.first,
      ]);
    }
    final isNewScene =
        _words.isNotEmpty && _overlap(_words, spoken._words) < _minWordOverlap;
    return isNewScene ? _join(_sentences) : null;
  }

  static String? _join(List<String> sentences) =>
      sentences.isEmpty ? null : sentences.join(' ');

  /// Describes each changed label once, using its most important finding.
  static List<String> _changes(Set<_Finding> findings) {
    final labels = <String>{};
    return [
      for (final kind in _FindingKind.values)
        for (final finding in findings)
          if (finding.kind == kind && labels.add(finding.label))
            _capitalize(switch (kind) {
              _FindingKind.near =>
                '${SceneSummary.singularPhrase(finding.label)} now appears '
                    'relatively close.',
              _FindingKind.several =>
                'several ${SceneSummary.pluralize(finding.label)} are now '
                    'visible.',
              _FindingKind.visible =>
                '${SceneSummary.singularPhrase(finding.label)} is now visible.',
            }),
    ];
  }

  static String _capitalize(String text) =>
      text[0].toUpperCase() + text.substring(1);

  /// Reuses [SceneSummary]'s wording for detected objects only.
  static String _objectSummary(AnalyzeResponse response) {
    final analysis = response.analysis;
    return SceneSummary.fromResponse(
      AnalyzeResponse(
        requestId: response.requestId,
        status: response.status,
        message: response.message,
        image: response.image,
        analysis: AnalysisResult(
          objects: analysis.objects,
          context: analysis.context,
        ),
        moduleStatus: response.moduleStatus,
        timingsMs: response.timingsMs,
      ),
    ).description;
  }

  /// Sentences of the AI description that are suitable for automatic speech.
  static List<String> _describedSentences(AnalyzeResponse response) {
    final description = response.analysis.sceneDescription?.trim() ?? '';
    if (description.isEmpty) return const [];

    final sentences = description.split(_sentenceBreak);
    // The model can stop mid-sentence when it reaches its length limit.
    if (sentences.length > 1 && !_sentenceEnd.hasMatch(sentences.last)) {
      sentences.removeLast();
    }
    final recognizedText = [
      for (final item in response.analysis.recognizedText)
        if (item.text.trim().length >= 3) _textPattern(item.text.trim()),
    ];
    return [
      for (final sentence in sentences)
        if (!_unsuitable.any(sentence.contains) &&
            !recognizedText.any(sentence.contains))
          sentence,
    ];
  }

  /// Matches recognized [text]. Single words must match exactly, so a sign
  /// reading `STOP` does not remove every mention of a stop sign.
  static RegExp _textPattern(String text) => RegExp(
    '(?<![A-Za-z0-9])${RegExp.escape(text)}(?![A-Za-z0-9])',
    caseSensitive: !text.contains(' '),
  );

  static final RegExp _sentenceBreak = RegExp(r'(?<=[.!?]["”]?)\s+');
  static final RegExp _sentenceEnd = RegExp(r'[.!?]["”]?$');

  static const String _unit =
      r'(?:m|cm|km|ft|met(?:er|re)s?|centimet(?:er|re)s?|kilomet(?:er|re)s?|'
      r'feet|foot|inch(?:es)?|yards?|miles?|steps?|paces?)';

  /// Content that must never be spoken automatically.
  static final List<RegExp> _unsuitable = [
    // Physical distances, which the backend cannot measure.
    RegExp(
      r'\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|'
      r'twenty|thirty|fifty|hundred|few|several|couple of|dozen)[\s-]*'
      '$_unit'
      r'\b',
      caseSensitive: false,
    ),
    RegExp(
      '\\b$_unit (?:away|ahead|apart|distant)\\b',
      caseSensitive: false,
    ),
    // Safety claims.
    RegExp(
      r'\b(?:un)?safe(?:ly|ty)?\b|\bobstacles?\b|\bcollisions?\b|'
      r'\bclear (?:path|way|route)\b|'
      r'\b(?:path|way|route|road|street|sidewalk) (?:ahead )?is clear\b|'
      r'\b(?:can|free to) (?:walk|cross|proceed|continue)\b',
      caseSensitive: false,
    ),
    // Technical details.
    RegExp(
      r'%|\bpercent\b|\bconfidence\b|\bscores?\b|\bbounding\b|'
      r'\bcoordinates?\b|\bpixels?\b|\bOCR\b|\b\d*\.\d+\b|\[[^\]]*\d',
      caseSensitive: false,
    ),
    // Text read from the scene, which the user can request separately.
    RegExp(r'["“”]|\b(?:reads|says|written)\b', caseSensitive: false),
  ];

  static const Set<String> _commonWords = {
    'along', 'another', 'appears', 'been', 'being', 'depicts', 'from', 'have',
    'having', 'image', 'into', 'near', 'next', 'other', 'over', 'scene',
    'shows', 'side', 'some', 'that', 'their', 'them', 'there', 'they', 'this',
    'visible', 'which', 'while', 'with',
  };

  static Set<String> _significantWords(List<String> sentences) => {
    for (final match in RegExp('[a-z]+').allMatches(
      sentences.join(' ').toLowerCase(),
    ))
      if (match[0]!.length > 3 && !_commonWords.contains(match[0])) match[0]!,
  };

  /// Share of the shorter description's words that also occur in the other.
  static double _overlap(Set<String> a, Set<String> b) {
    final shorter = math.min(a.length, b.length);
    return shorter == 0 ? 0 : a.intersection(b).length / shorter;
  }
}
