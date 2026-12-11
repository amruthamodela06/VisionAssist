/// Relative depth category assigned to a detected object.
enum RelativeDepthCategory {
  near('near'),
  middle('middle'),
  far('far');

  const RelativeDepthCategory(this.jsonValue);

  factory RelativeDepthCategory.fromJson(String value) {
    return RelativeDepthCategory.values.firstWhere(
      (category) => category.jsonValue == value,
      orElse: () =>
          throw FormatException('Unknown RelativeDepthCategory value: $value'),
    );
  }

  final String jsonValue;

  String toJson() => jsonValue;
}

/// Normalized relative depth estimate for a detected object (not physical metres).
class RelativeDepthEstimate {
  const RelativeDepthEstimate({required this.value, required this.category});

  factory RelativeDepthEstimate.fromJson(Map<String, dynamic> json) {
    return RelativeDepthEstimate(
      value: (json['value'] as num).toDouble(),
      category: RelativeDepthCategory.fromJson(json['category'] as String),
    );
  }

  final double value;
  final RelativeDepthCategory category;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{'value': value, 'category': category.toJson()};
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is RelativeDepthEstimate &&
            runtimeType == other.runtimeType &&
            value == other.value &&
            category == other.category;
  }

  @override
  int get hashCode => Object.hash(value, category);

  @override
  String toString() {
    return 'RelativeDepthEstimate(value: $value, category: ${category.jsonValue})';
  }
}
