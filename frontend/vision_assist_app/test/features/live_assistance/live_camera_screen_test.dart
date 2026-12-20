import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:vision_assist_app/app/router.dart';
import 'package:vision_assist_app/core/constants/app_spacing.dart';
import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/core/theme/app_theme.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/home/home_screen.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/live_camera_screen.dart';
import 'package:vision_assist_app/shared/widgets/error_state_view.dart';
import 'package:vision_assist_app/shared/widgets/primary_action_button.dart';
import 'package:vision_assist_app/shared/widgets/secondary_action_button.dart';

import '../analysis/analysis_fixtures.dart';
import '../image_acquisition/fakes.dart';

void main() {
  late FakeCameraGateway camera;
  late FakeImageFileService files;
  late FakeAnalysisRepository repository;
  late FakeSpeechGateway speechGateway;

  setUp(() {
    camera = FakeCameraGateway();
    files = FakeImageFileService();
    repository = FakeAnalysisRepository();
    speechGateway = FakeSpeechGateway();
  });

  Future<void> pumpLiveScreen(
    WidgetTester tester, {
    VoidCallback? onExit,
    bool? canPop,
    ThemeData? theme,
    double textScale = 1,
  }) async {
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repository),
          speechGatewayProvider.overrideWithValue(speechGateway),
        ],
        child: MaterialApp(
          theme: theme ?? AppTheme.lightTheme,
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context)
                .copyWith(textScaler: TextScaler.linear(textScale)),
            child: child!,
          ),
          home: LiveCameraScreen(onExit: onExit ?? () {}, canPop: canPop),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  testWidgets('renders live camera preview and accessible disclaimer', (
    tester,
  ) async {
    final handle = tester.ensureSemantics();
    try {
      await pumpLiveScreen(tester);

      expect(find.text('Live Assistance'), findsOneWidget);
      expect(find.byKey(const Key('camera-preview')), findsOneWidget);
      expect(find.text('Camera preview ready'), findsOneWidget);
      expect(find.text('Start Live Assistance'), findsOneWidget);
      expect(find.textContaining('obstacle avoidance'), findsOneWidget);
      expect(find.text('Close Live Preview'), findsOneWidget);
      expect(
        find.bySemanticsLabel(RegExp('Live camera preview active')),
        findsOneWidget,
      );
      final startSize = tester.getSize(find.byType(PrimaryActionButton));
      final closeSize = tester.getSize(find.byType(SecondaryActionButton));
      expect(
        startSize.height,
        greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
      );
      expect(
        closeSize.height,
        greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
      );
    } finally {
      handle.dispose();
    }
  });
  testWidgets(
    'announces live assistance error notices through live region semantics',
    (tester) async {
      final handle = tester.ensureSemantics();
      try {
        await pumpLiveScreen(tester);

        await tester.tap(find.text('Start Live Assistance'));
        await tester.pumpAndSettle();

        expect(speechGateway.fail, isNotNull);
        speechGateway.fail!();
        await tester.pumpAndSettle();

        final notice = find.byWidgetPredicate(
          (widget) =>
              widget is Semantics &&
              widget.properties.liveRegion == true &&
              widget.child is Text,
        );

        expect(notice, findsOneWidget);
        expect(
          tester.getSemantics(notice).flagsCollection.isLiveRegion,
          isTrue,
        );

        final preview = find.bySemanticsLabel(
          RegExp('Live camera preview active'),
        );

        expect(
          tester.getSemantics(preview).flagsCollection.isLiveRegion,
          isFalse,
        );
      } finally {
        handle.dispose();
      }
    },
  );

  testWidgets('shows recoverable error when camera permission is denied', (
    tester,
  ) async {
    camera.access = CameraAccess.denied;
    await pumpLiveScreen(tester);

    expect(find.byType(ErrorStateView), findsOneWidget);
    expect(find.text('Camera access needed'), findsOneWidget);
    expect(find.text('Try Again'), findsOneWidget);

    camera.access = CameraAccess.granted;
    await tester.tap(find.text('Try Again'));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('camera-preview')), findsOneWidget);
  });

  testWidgets('offers Open Settings when camera permission is blocked', (
    tester,
  ) async {
    camera.access = CameraAccess.blocked;
    await pumpLiveScreen(tester);

    expect(find.text('Open Settings'), findsOneWidget);
    await tester.tap(find.text('Open Settings'));
    await tester.pumpAndSettle();

    expect(camera.settingsOpened, 1);
  });

  testWidgets('handles background pause and foreground resume', (tester) async {
    await pumpLiveScreen(tester);
    expect(camera.sessions, hasLength(1));
    expect(camera.sessions.single.disposeCount, 0);

    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.hidden);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
    await tester.pump();
    expect(camera.sessions.single.disposeCount, 1);

    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.hidden);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    await tester.pumpAndSettle();
    expect(camera.sessions, hasLength(2));
    expect(find.byKey(const Key('camera-preview')), findsOneWidget);
  });

  testWidgets(
    'starts, pauses, resumes, and stops live assistance from controls',
    (tester) async {
      await pumpLiveScreen(tester);
      expect(find.text('Start Live Assistance'), findsOneWidget);

      await tester.tap(find.text('Start Live Assistance'));
      await tester.pumpAndSettle();

      expect(find.text('Pause Assistance'), findsOneWidget);
      expect(find.text('Stop Assistance'), findsOneWidget);
      expect(
        speechGateway.calls,
        contains('speak: A quiet street is visible.'),
      );

      await tester.tap(find.text('Pause Assistance'));
      await tester.pumpAndSettle();

      expect(find.text('Live assistance paused'), findsOneWidget);
      expect(find.text('Resume Assistance'), findsOneWidget);
      expect(find.text('Stop Assistance'), findsOneWidget);

      await tester.tap(find.text('Resume Assistance'));
      await tester.pumpAndSettle();
      expect(find.text('Pause Assistance'), findsOneWidget);

      await tester.tap(find.text('Stop Assistance'));
      await tester.pumpAndSettle();

      expect(find.text('Live assistance stopped'), findsOneWidget);
      expect(find.text('Restart Live Preview'), findsOneWidget);
      expect(find.text('Go Home'), findsOneWidget);
      expect(camera.sessions.single.disposeCount, 1);

      await tester.tap(find.text('Restart Live Preview'));
      await tester.pumpAndSettle();
      expect(find.text('Start Live Assistance'), findsOneWidget);
      expect(camera.sessions, hasLength(2));
    },
  );

  testWidgets('opens Live Assistance from HomeScreen via GoRouter', (
    tester,
  ) async {
    final router = createAppRouter();
    addTearDown(router.dispose);

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repository),
          speechGatewayProvider.overrideWithValue(speechGateway),
        ],
        child: MaterialApp.router(
          theme: AppTheme.lightTheme,
          routerConfig: router,
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.text('Start Live Assistance'));
    await tester.pumpAndSettle();
    expect(find.byType(LiveCameraScreen), findsOneWidget);
    expect(find.text('Start Live Assistance'), findsOneWidget);
  });

  testWidgets(
    'releases camera on exit and reinitializes on reopen via router',
    (tester) async {
      final router = createAppRouter();
      addTearDown(router.dispose);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [cameraGatewayProvider.overrideWithValue(camera)],
          child: MaterialApp.router(
            theme: AppTheme.lightTheme,
            routerConfig: router,
          ),
        ),
      );
      await tester.pumpAndSettle();

      router.push(AppRoutes.liveAssistance);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('camera-preview')), findsOneWidget);
      expect(camera.sessions, hasLength(1));

      await tester.tap(find.text('Close Live Preview'));
      await tester.pumpAndSettle();
      expect(find.byType(HomeScreen), findsOneWidget);
      expect(camera.sessions.single.disposeCount, 1);

      router.push(AppRoutes.liveAssistance);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('camera-preview')), findsOneWidget);
      expect(camera.sessions, hasLength(2));
      expect(camera.sessions.last.disposeCount, 0);
    },
  );

  testWidgets(
    'renders cleanly at 2.5x text scale and dark theme on small phone',
    (tester) async {
      tester.view.physicalSize = const Size(360, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);

      await pumpLiveScreen(tester, theme: AppTheme.darkTheme, textScale: 2.5);
      expect(tester.takeException(), isNull);

      camera.openError = const CameraGatewayException('Camera disconnected.');
      await pumpLiveScreen(tester, theme: AppTheme.darkTheme, textScale: 2.5);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'displays and announces 401/403 error notice in paused UI when authentication fails',
    (tester) async {
      final handle = tester.ensureSemantics();
      try {
        await pumpLiveScreen(tester);
        repository.error = const HttpApiException(
          statusCode: 403,
          errorCode: 'forbidden',
          message: 'Pairing credential rejected.',
        );

        await tester.tap(find.text('Start Live Assistance'));
        await tester.pumpAndSettle();

        expect(find.text('Live assistance paused'), findsOneWidget);
        expect(find.text('Resume Assistance'), findsOneWidget);
        expect(find.text('Pairing credential rejected.'), findsOneWidget);
        final noticeSemantics = tester
            .getSemantics(find.text('Pairing credential rejected.'))
            .getSemanticsData();
        expect(noticeSemantics.flagsCollection.isLiveRegion, isTrue);
      } finally {
        handle.dispose();
      }
    },
  );

  testWidgets(
    'exposes accessible BackButton and root-aware PopScope wired to onExit',
    (tester) async {
      final handle = tester.ensureSemantics();
      try {
        var exitCount = 0;
        await pumpLiveScreen(tester, canPop: false, onExit: () => exitCount++);

        final backButton = find.byType(BackButton);
        expect(backButton, findsOneWidget);
        final size = tester.getSize(backButton);
        expect(size.width, greaterThanOrEqualTo(AppSpacing.minTouchTargetSize));
        expect(
          size.height,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );
        expect(tester.getSemantics(backButton).label, contains('Back'));

        await tester.tap(backButton);
        await tester.pumpAndSettle();
        expect(exitCount, 1);

        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
        expect(exitCount, 2);
      } finally {
        handle.dispose();
      }
    },
  );
}
