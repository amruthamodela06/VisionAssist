import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/shared/models/bounding_box.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_metadata.dart';
import 'package:vision_assist_app/shared/models/relative_depth_estimate.dart';

void main() {
  group('HealthResponse', () {
    test('deserializes valid JSON and round-trips via toJson', () {
      final json = <String, dynamic>{
        'status': 'healthy',
        'service': 'VisionAssist Backend',
        'version': '0.1.0',
      };

      final model = HealthResponse.fromJson(json);

      expect(model.status, 'healthy');
      expect(model.service, 'VisionAssist Backend');
      expect(model.version, '0.1.0');
      expect(model.toJson(), equals(json));
      expect(HealthResponse.fromJson(model.toJson()), equals(model));
    });
  });

  group('ImageMetadata', () {
    test('deserializes valid JSON and round-trips via toJson', () {
      final json = <String, dynamic>{
        'format': 'JPEG',
        'width': 810,
        'height': 1080,
      };

      final model = ImageMetadata.fromJson(json);

      expect(model.format, 'JPEG');
      expect(model.width, 810);
      expect(model.height, 1080);
      expect(model.toJson(), equals(json));
      expect(ImageMetadata.fromJson(model.toJson()), equals(model));
    });
  });

  group('BoundingBox', () {
    test('deserializes valid JSON and round-trips via toJson', () {
      final json = <String, dynamic>{'x1': 0, 'y1': 556, 'x2': 69, 'y2': 872};

      final model = BoundingBox.fromJson(json);

      expect(model.x1, 0);
      expect(model.y1, 556);
      expect(model.x2, 69);
      expect(model.y2, 872);
      expect(model.toJson(), equals(json));
      expect(BoundingBox.fromJson(model.toJson()), equals(model));
    });
  });

  group('RelativeDepthEstimate', () {
    test('deserializes valid JSON for all categories and round-trips', () {
      for (final entry in <String, RelativeDepthCategory>{
        'near': RelativeDepthCategory.near,
        'middle': RelativeDepthCategory.middle,
        'far': RelativeDepthCategory.far,
      }.entries) {
        final json = <String, dynamic>{'value': 0.6765, 'category': entry.key};

        final model = RelativeDepthEstimate.fromJson(json);

        expect(model.value, 0.6765);
        expect(model.category, entry.value);
        expect(model.toJson(), equals(json));
        expect(RelativeDepthEstimate.fromJson(model.toJson()), equals(model));
      }
    });

    test('coerces integer JSON value to double', () {
      final model = RelativeDepthEstimate.fromJson(<String, dynamic>{
        'value': 1,
        'category': 'near',
      });

      expect(model.value, 1.0);
      expect(model.value, isA<double>());
    });

    test('throws FormatException for unknown category', () {
      expect(
        () => RelativeDepthEstimate.fromJson(<String, dynamic>{
          'value': 0.5,
          'category': 'unknown',
        }),
        throwsFormatException,
      );
    });
  });
}
