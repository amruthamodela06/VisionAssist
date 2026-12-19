import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:vision_assist_app/app/router.dart';
import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/core/theme/app_theme.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/home/home_screen.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/shared/widgets/empty_state_view.dart';
import 'package:vision_assist_app/shared/widgets/error_state_view.dart';
import 'package:vision_assist_app/shared/widgets/image_preview_container.dart';
import 'package:vision_assist_app/shared/widgets/loading_state_view.dart';

import 'fakes.dart';

void main() {
  late FakeCameraGateway camera;
  late FakeGalleryGateway gallery;
  late FakeImageFileService files;
  late FakeAnalysisRepository repository;

  setUp(() {
    camera = FakeCameraGateway();
    gallery = FakeGalleryGateway();
    files = FakeImageFileService();
    repository = FakeAnalysisRepository();
  });

  /// Starts the app's real router, so navigation is covered as well.
  Future<void> openFromHome(
    WidgetTester tester,
    String action, {
    double textScale = 1,
  }) async {
    final router = createAppRouter();
    addTearDown(router.dispose);
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          galleryGatewayProvider.overrideWithValue(gallery),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repository),
        ],
        child: MaterialApp.router(
          theme: AppTheme.lightTheme,
          routerConfig: router,
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context)
                .copyWith(textScaler: TextScaler.linear(textScale)),
            child: child!,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tapButton(tester, action);
    await tester.pumpAndSettle();
  }

  testWidgets('captures, analyzes, and shows the scene description', (
    tester,
  ) async {
    await openFromHome(tester, 'Start Camera Analysis');
    expect(find.byKey(const Key('camera-preview')), findsOneWidget);

    await tapButton(tester, 'Take Photo');
    await tester.pumpAndSettle();
    expect(find.byType(ImagePreviewContainer), findsOneWidget);
    expect(find.text('Photo ready to analyze.'), findsOneWidget);

    repository.gate = Completer<void>();
    await tapButton(tester, 'Analyze Image');
    await tester.pump();
    expect(find.byType(LoadingStateView), findsOneWidget);

    repository.gate!.complete();
    await tester.pumpAndSettle();
    expect(find.text('A quiet street is visible.'), findsOneWidget);
  });

  testWidgets('discarding a selected image returns home', (tester) async {
    await openFromHome(tester, 'Choose from Gallery');
    expect(find.text('Image ready to analyze.'), findsOneWidget);

    await tapButton(tester, 'Discard Image');
    await tester.pumpAndSettle();
    expect(find.byType(HomeScreen), findsOneWidget);
  });

  testWidgets('shows the empty state when the gallery is cancelled', (
    tester,
  ) async {
    gallery.path = null;
    await openFromHome(tester, 'Choose from Gallery');
    expect(find.byType(EmptyStateView), findsOneWidget);
  });

  testWidgets('offers settings and the gallery when the camera is blocked', (
    tester,
  ) async {
    camera.access = CameraAccess.blocked;
    await openFromHome(tester, 'Start Camera Analysis');
    expect(find.byType(ErrorStateView), findsOneWidget);

    await tapButton(tester, 'Open Settings');
    await tester.pumpAndSettle();
    expect(camera.settingsOpened, 1);

    await tapButton(tester, 'Choose from Gallery');
    await tester.pumpAndSettle();
    expect(find.text('Image ready to analyze.'), findsOneWidget);
  });

  testWidgets('shows upload failures and retries the same image', (
    tester,
  ) async {
    repository.error = const NetworkConnectionException();
    await openFromHome(tester, 'Choose from Gallery');
    await tapButton(tester, 'Analyze Image');
    await tester.pumpAndSettle();
    expect(find.byType(ErrorStateView), findsOneWidget);

    repository.error = null;
    await tapButton(tester, 'Try Again');
    await tester.pumpAndSettle();
    expect(repository.submitted, hasLength(2));
    expect(find.text('A quiet street is visible.'), findsOneWidget);
  });

  testWidgets('releases the camera when leaving the screen', (tester) async {
    await openFromHome(tester, 'Start Camera Analysis');
    await tester.pageBack();
    await tester.pumpAndSettle();

    expect(find.byType(HomeScreen), findsOneWidget);
    expect(camera.sessions.single.disposeCount, 1);
  });

  testWidgets(
    'pageBack during upload cancels active CancelToken and deletes captured photo',
    (tester) async {
      await openFromHome(tester, 'Start Camera Analysis');
      await tapButton(tester, 'Take Photo');
      await tester.pumpAndSettle();
      expect(files.deletedPaths, isEmpty);

      repository.throwOnCancel = true;
      repository.gate = Completer<void>();
      await tapButton(tester, 'Analyze Image');
      await tester.pump();
      expect(find.byType(LoadingStateView), findsOneWidget);
      final token = repository.cancelTokens.single!;
      expect(token.isCancelled, isFalse);

      await tester.pageBack();
      await tester.pumpAndSettle();

      expect(find.byType(HomeScreen), findsOneWidget);
      expect(token.isCancelled, isTrue);
      expect(files.deletedPaths, ['/fake/photo.jpg']);
    },
  );

  testWidgets(
    'Cancel Analysis button cancels active token, fits 2.5x text, and allows retry',
    (tester) async {
      final semanticsHandle = tester.ensureSemantics();

      tester.view.physicalSize = const Size(360, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);

      repository.throwOnCancel = true;
      repository.gate = Completer<void>();

      await openFromHome(tester, 'Start Camera Analysis', textScale: 2.5);
      await tapButton(tester, 'Take Photo');
      await tester.pumpAndSettle();

      await tapButton(tester, 'Analyze Image');
      await tester.pump();

      expect(find.text('Analyzing image...'), findsOneWidget);
      final cancelTextFinder = find.text('Cancel Analysis');
      expect(cancelTextFinder, findsOneWidget);
      expect(tester.takeException(), isNull);

      final semantics = tester.getSemantics(cancelTextFinder);
      expect(semantics.flagsCollection.isButton, isTrue);
      expect(
        semantics.hint,
        'Cancels the active image analysis and returns to image review',
      );
      semanticsHandle.dispose();
      final buttonSize = tester.getSize(
        find.ancestor(
          of: cancelTextFinder,
          matching: find.byWidgetPredicate(
            (widget) =>
                widget.runtimeType.toString() == 'SecondaryActionButton',
          ),
        ),
      );
      expect(buttonSize.height, greaterThanOrEqualTo(48));

      final firstToken = repository.cancelTokens.single!;
      await tester.ensureVisible(cancelTextFinder);
      await tester.pump();
      await tester.tap(cancelTextFinder);
      await tester.pumpAndSettle();

      expect(firstToken.isCancelled, isTrue);
      expect(find.text('Photo ready to analyze.'), findsOneWidget);
      expect(find.text('Analysis was cancelled.'), findsNothing);
      expect(files.deletedPaths, isEmpty);

      // Re-submitting uses a fresh token and succeeds.
      repository.throwOnCancel = false;
      repository.gate = null;
      await tapButton(tester, 'Analyze Image');
      await tester.pumpAndSettle();

      expect(repository.cancelTokens, hasLength(2));
      expect(repository.cancelTokens.last!.isCancelled, isFalse);
      expect(find.text('Scene description'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('camera and review screens fit large text on a small phone', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(360, 640);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);

    await openFromHome(tester, 'Start Camera Analysis', textScale: 2.5);
    expect(tester.takeException(), isNull);
    await tapButton(tester, 'Take Photo');
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
    expect(find.text('Photo ready to analyze.'), findsOneWidget);
  });
}

Future<void> tapButton(WidgetTester tester, String label) async {
  final button = find.text(label);
  await tester.ensureVisible(button);
  await tester.pumpAndSettle();
  await tester.tap(button);
}
