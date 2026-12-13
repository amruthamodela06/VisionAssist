import 'package:material_ui/material_ui.dart';

/// Spacing scale and layout padding presets.
///
/// All values follow a 4 dp base grid. Pure constants: no logic or state.
abstract final class AppSpacing {
  /// 4 dp: tight gaps, e.g. between an icon and its label.
  static const double xs = 4.0;

  /// 8 dp: small gaps between related elements.
  static const double sm = 8.0;

  /// 16 dp: default gap and standard content padding.
  static const double md = 16.0;

  /// 24 dp: separation between groups or sections.
  static const double lg = 24.0;

  /// 32 dp: large section separation.
  static const double xl = 32.0;

  /// Standard horizontal padding for screen content.
  static const double screenHorizontal = md;

  /// Standard vertical padding for screen content.
  static const double screenVertical = lg;

  /// Standard padding around screen content.
  static const EdgeInsets screenPadding = EdgeInsets.symmetric(
    horizontal: screenHorizontal,
    vertical: screenVertical,
  );

  /// Standard padding inside cards and grouped containers.
  static const EdgeInsets cardPadding = EdgeInsets.all(md);
}

/// Corner radius values.
abstract final class AppRadius {
  /// 8 dp: small elements such as chips and tags.
  static const double sm = 8.0;

  /// 12 dp: buttons and inputs.
  static const double md = 12.0;

  /// 16 dp: cards and containers.
  static const double card = 16.0;
}

/// Sizing and accessibility constraints.
abstract final class AppSizing {
  /// Minimum touch-target size for interactive elements.
  ///
  /// Matches the Android / Material accessibility guideline of 48 x 48 dp.
  static const double minTouchTargetSize = 48.0;

  /// Maximum width of content on wide screens (tablets, landscape).
  static const double maxContentWidth = 600.0;

  /// Constraint that guarantees a minimum accessible touch target.
  static const BoxConstraints minTouchTargetConstraints = BoxConstraints(
    minWidth: minTouchTargetSize,
    minHeight: minTouchTargetSize,
  );
}
