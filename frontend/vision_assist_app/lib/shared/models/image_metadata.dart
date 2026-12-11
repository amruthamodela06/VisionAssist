/// Validated metadata extracted from the decoded image.
class ImageMetadata {
  const ImageMetadata({
    required this.format,
    required this.width,
    required this.height,
  });

  factory ImageMetadata.fromJson(Map<String, dynamic> json) {
    return ImageMetadata(
      format: json['format'] as String,
      width: (json['width'] as num).toInt(),
      height: (json['height'] as num).toInt(),
    );
  }

  final String format;
  final int width;
  final int height;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'format': format,
      'width': width,
      'height': height,
    };
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is ImageMetadata &&
            runtimeType == other.runtimeType &&
            format == other.format &&
            width == other.width &&
            height == other.height;
  }

  @override
  int get hashCode => Object.hash(format, width, height);

  @override
  String toString() {
    return 'ImageMetadata(format: $format, width: $width, height: $height)';
  }
}
