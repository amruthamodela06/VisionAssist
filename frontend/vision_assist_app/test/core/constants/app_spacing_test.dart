import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/constants/app_spacing.dart';

void main() {
  const spacingScale = <double>[
    AppSpacing.xs,
    AppSpacing.sm,
    AppSpacing.md,
    AppSpacing.lg,
    AppSpacing.xl,
  ];

  group('AppSpacing', () {
    test('spacing scale is positive and strictly increasing', () {
      expect(spacingScale.first, greaterThan(0));
      for (var i = 1; i < spacingScale.length; i++) {
        expect(spacingScale[i], greaterThan(spacingScale[i - 1]));
      }
    });

    test('spacing values sit on the 4 dp grid', () {
      for (final value in spacingScale) {
        expect(value % 4, 0);
      }
    });

    test('screen padding presets match the spacing tokens', () {
      expect(AppSpacing.screenPadding.left, AppSpacing.screenHorizontal);
      expect(AppSpacing.screenPadding.right, AppSpacing.screenHorizontal);
      expect(AppSpacing.screenPadding.top, AppSpacing.screenVertical);
      expect(AppSpacing.screenPadding.bottom, AppSpacing.screenVertical);
      expect(AppSpacing.cardPadding.horizontal / 2, AppSpacing.md);
      expect(AppSpacing.cardPadding.vertical / 2, AppSpacing.md);
    });
  });

  group('AppRadius', () {
    test('radii are positive and non-decreasing', () {
      expect(AppRadius.sm, greaterThan(0));
      expect(AppRadius.md, greaterThanOrEqualTo(AppRadius.sm));
      expect(AppRadius.card, greaterThanOrEqualTo(AppRadius.md));
    });
  });

  group('AppSizing', () {
    test('minimum touch target is at least 48.0', () {
      expect(AppSizing.minTouchTargetSize, greaterThanOrEqualTo(48.0));
    });

    test('touch target constraints enforce the minimum size', () {
      expect(
        AppSizing.minTouchTargetConstraints.minWidth,
        AppSizing.minTouchTargetSize,
      );
      expect(
        AppSizing.minTouchTargetConstraints.minHeight,
        AppSizing.minTouchTargetSize,
      );
    });

    test('max content width is larger than the touch target', () {
      expect(
        AppSizing.maxContentWidth,
        greaterThan(AppSizing.minTouchTargetSize),
      );
    });
  });
}
