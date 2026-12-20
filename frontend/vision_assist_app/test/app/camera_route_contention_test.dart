// Regression tests for RISK-006 (#91): the camera routes must never hold the
// device camera at the same time.
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:go_router/go_router.dart';
import 'package:material_ui/material_ui.dart';

import 'package:vision_assist_app/app/router.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/image_acquisition_screen.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/live_camera_screen.dart';

import '../features/image_acquisition/fakes.dart';

/// Closes like real camera hardware: asynchronously, after [closeDelay].
class _HardwareSession implements CameraSession {
  _HardwareSession(this._gateway, this.quality);

  final _HardwareCameraGateway _gateway;
  final CameraQuality quality;
  bool isOpen = true;

  @override
  Widget buildPreview() => SizedBox(key: Key('preview-${quality.name}'));

  @override
  Future<String> capture() async => '/fake/photo.jpg';

  @override
  Future<void> dispose() async {
    await Future<void>.delayed(_gateway.closeDelay);
    if (isOpen) {
      isOpen = false;
      _gateway.openCount--;
    }
  }
}

/// Records how many sessions are open at once.
class _HardwareCameraGateway implements CameraGateway {
  /// How long a session takes to close, like real camera hardware.
  final Duration closeDelay = const Duration(milliseconds: 100);
  final List<_HardwareSession> sessions = <_HardwareSession>[];
  int openCount = 0;
  int maxOpenCount = 0;

  Iterable<CameraQuality> get openQualities => [
    for (final session in sessions)
      if (session.isOpen) session.quality,
  ];

  @override
  Future<bool> hasAccess() async => true;

  @override
  Future<CameraAccess> requestAccess() async => CameraAccess.granted;

  @override
  Future<void> openSettings() async {}

  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async {
    openCount++;
    if (openCount > maxOpenCount) maxOpenCount = openCount;
    final session = _HardwareSession(this, quality);
    sessions.add(session);
    return session;
  }
}

const _single = CameraQuality.high;
const _live = CameraQuality.liveBalanced;

void main() {
  late _HardwareCameraGateway camera;

  Future<GoRouter> pumpApp(WidgetTester tester) async {
    camera = _HardwareCameraGateway();
    final router = createAppRouter();
    addTearDown(router.dispose);
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(FakeImageFileService()),
        ],
        child: MaterialApp.router(routerConfig: router),
      ),
    );
    await tester.pumpAndSettle();
    return router;
  }

  /// Returns home and lets every camera close before the test ends.
  Future<void> leave(WidgetTester tester, GoRouter router) async {
    router.go(AppRoutes.home);
    await tester.pumpAndSettle();
    await tester.pump(const Duration(seconds: 1));
    expect(camera.openCount, 0);
  }

  /// Renders frames like a device for [duration].
  Future<void> pumpFrames(WidgetTester tester, Duration duration) async {
    for (var elapsed = Duration.zero; elapsed < duration;) {
      await tester.pump(const Duration(milliseconds: 16));
      elapsed += const Duration(milliseconds: 16);
    }
  }

  for (final delay in [100, 200, 300, 400]) {
    testWidgets(
      'Back from live assistance then Start Camera Analysis after ${delay}ms '
      'never opens two cameras',
      (tester) async {
        final router = await pumpApp(tester);
        await tester.tap(find.text('Start Live Assistance'));
        await tester.pumpAndSettle();
        expect(camera.openQualities, [_live]);

        await tester.pageBack();
        await pumpFrames(tester, Duration(milliseconds: delay));
        // Home is already tappable while the live route animates away.
        await tester.tap(find.text('Start Camera Analysis'));
        await tester.pumpAndSettle();
        await tester.pump(const Duration(seconds: 1));

        expect(camera.maxOpenCount, 1);
        expect(camera.openQualities, [_single]);
        expect(find.byKey(const Key('preview-high')), findsOneWidget);
        await leave(tester, router);
      },
    );
  }

  testWidgets(
    'pushing live assistance over /camera releases the covered camera and '
    'restores it on return',
    (tester) async {
      final router = await pumpApp(tester);
      router.push(AppRoutes.camera);
      await tester.pumpAndSettle();
      expect(camera.openQualities, [_single]);

      router.push(AppRoutes.liveAssistance);
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));
      expect(camera.openQualities, [_live]);

      router.pop();
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));

      expect(camera.maxOpenCount, 1);
      expect(camera.openQualities, [_single]);
      expect(find.byType(ImageAcquisitionScreen), findsOneWidget);
      expect(find.byKey(const Key('preview-high')), findsOneWidget);
      await leave(tester, router);
    },
  );

  testWidgets(
    'pushing /camera over live assistance releases the live camera and '
    'restores it on return',
    (tester) async {
      final router = await pumpApp(tester);
      router.push(AppRoutes.liveAssistance);
      await tester.pumpAndSettle();
      expect(camera.openQualities, [_live]);

      router.push(AppRoutes.camera);
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));
      expect(camera.openQualities, [_single]);

      router.pop();
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));

      expect(camera.maxOpenCount, 1);
      expect(camera.openQualities, [_live]);
      expect(find.byType(LiveCameraScreen), findsOneWidget);
      expect(find.byKey(const Key('preview-liveBalanced')), findsOneWidget);
      await leave(tester, router);
    },
  );

  for (final (from, to) in [
    (AppRoutes.camera, AppRoutes.liveAssistance),
    (AppRoutes.liveAssistance, AppRoutes.camera),
  ]) {
    testWidgets('replacing $from with $to closes the first camera first', (
      tester,
    ) async {
      final router = await pumpApp(tester);
      router.go(from);
      await tester.pumpAndSettle();

      router.go(to);
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));

      expect(camera.maxOpenCount, 1);
      expect(camera.openQualities, [to == AppRoutes.camera ? _single : _live]);
      await leave(tester, router);
    });
  }

  testWidgets(
    'returning from the background does not reopen a covered camera',
    (tester) async {
      final router = await pumpApp(tester);
      router.push(AppRoutes.camera);
      await tester.pumpAndSettle();
      router.push(AppRoutes.liveAssistance);
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));

      for (final state in [
        AppLifecycleState.inactive,
        AppLifecycleState.hidden,
        AppLifecycleState.paused,
      ]) {
        tester.binding.handleAppLifecycleStateChanged(state);
      }
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));
      expect(camera.openCount, 0);

      for (final state in [
        AppLifecycleState.hidden,
        AppLifecycleState.inactive,
        AppLifecycleState.resumed,
      ]) {
        tester.binding.handleAppLifecycleStateChanged(state);
      }
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 1));

      // Only the visible live assistance screen takes the camera back.
      expect(camera.maxOpenCount, 1);
      expect(camera.openQualities, [_live]);
      await leave(tester, router);
    },
  );
}
