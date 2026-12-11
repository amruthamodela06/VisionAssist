/// Axis-aligned pixel bounding box relative to the original uploaded image.
class BoundingBox {
  const BoundingBox({
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
  });

  factory BoundingBox.fromJson(Map<String, dynamic> json) {
    return BoundingBox(
      x1: (json['x1'] as num).toInt(),
      y1: (json['y1'] as num).toInt(),
      x2: (json['x2'] as num).toInt(),
      y2: (json['y2'] as num).toInt(),
    );
  }

  final int x1;
  final int y1;
  final int x2;
  final int y2;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2};
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is BoundingBox &&
            runtimeType == other.runtimeType &&
            x1 == other.x1 &&
            y1 == other.y1 &&
            x2 == other.x2 &&
            y2 == other.y2;
  }

  @override
  int get hashCode => Object.hash(x1, y1, x2, y2);

  @override
  String toString() {
    return 'BoundingBox(x1: $x1, y1: $y1, x2: $x2, y2: $y2)';
  }
}
