import 'package:material_ui/material_ui.dart';

/// Centralized, high-contrast Material 3 color palettes for VisionAssist.
abstract final class AppColors {
  static const Color primaryTeal = Color(0xFF0F6B74);
  static const Color primaryTealLight = Color(0xFF4FD1DF);

  static const Color lightBackground = Color(0xFFF8FAFC);
  static const Color lightSurfaceContainer = Color(0xFFFFFFFF);
  static const Color lightOnSurface = Color(0xFF0F172A);
  static const Color lightOnSurfaceVariant = Color(0xFF475569);
  static const Color lightOutline = Color(0xFFCBD5E1);

  static const Color darkBackground = Color(0xFF0B1220);
  static const Color darkSurfaceContainer = Color(0xFF162032);
  static const Color darkOnSurface = Color(0xFFF1F5F9);
  static const Color darkOnSurfaceVariant = Color(0xFFCBD5E1);
  static const Color darkOutline = Color(0xFF334155);

  static final ColorScheme lightColorScheme =
      ColorScheme.fromSeed(
        seedColor: primaryTeal,
        brightness: Brightness.light,
      ).copyWith(
        primary: primaryTeal,
        onPrimary: Colors.white,
        surface: lightBackground,
        surfaceContainer: lightSurfaceContainer,
        onSurface: lightOnSurface,
        onSurfaceVariant: lightOnSurfaceVariant,
        outline: lightOutline,
      );

  static final ColorScheme darkColorScheme =
      ColorScheme.fromSeed(
        seedColor: primaryTealLight,
        brightness: Brightness.dark,
      ).copyWith(
        primary: primaryTealLight,
        onPrimary: const Color(0xFF042F35),
        surface: darkBackground,
        surfaceContainer: darkSurfaceContainer,
        onSurface: darkOnSurface,
        onSurfaceVariant: darkOnSurfaceVariant,
        outline: darkOutline,
      );
}
