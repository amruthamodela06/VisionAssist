import 'package:go_router/go_router.dart';

import '../features/home/home_screen.dart';

/// Centralized route path constants for VisionAssist.
///
/// Extensible for future onboarding, camera, gallery, analysis, voice,
/// and settings routes.
abstract final class AppRoutes {
  static const String home = '/';
}

/// Builds the application's GoRouter configuration.
GoRouter createAppRouter() {
  return GoRouter(
    initialLocation: AppRoutes.home,
    routes: [
      GoRoute(
        path: AppRoutes.home,
        name: 'home',
        builder: (context, state) => const HomeScreen(),
      ),
    ],
  );
}
