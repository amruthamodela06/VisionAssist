import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:vision_assist_app/app/router.dart';
import 'package:vision_assist_app/core/config/api_config.dart';
import 'package:vision_assist_app/core/constants/app_spacing.dart';
import 'package:vision_assist_app/core/theme/app_theme.dart';
import 'package:vision_assist_app/features/analysis/analysis_results_screen.dart';
import 'package:vision_assist_app/features/analysis/data/analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/history/data/analysis_history_repository.dart';
import 'package:vision_assist_app/features/history/data/history_image_store.dart';
import 'package:vision_assist_app/features/history/domain/analysis_history_entry.dart';
import 'package:vision_assist_app/features/history/history_screen.dart';
import 'package:vision_assist_app/features/history/providers/analysis_history_providers.dart';
import 'package:vision_assist_app/features/home/home_screen.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/data/image_file_service.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/settings/providers/settings_providers.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';
import 'package:vision_assist_app/shared/widgets/empty_state_view.dart';
import 'package:vision_assist_app/shared/widgets/image_preview_container.dart';

import '../analysis/analysis_fixtures.dart';

// Minimal valid 1x1 transparent PNG.
final Uint8List _validPngBytes = Uint8List.fromList(<int>[
  0x89,
  0x50,
  0x4E,
  0x47,
  0x0D,
  0x0A,
  0x1A,
  0x0A,
  0x00,
  0x00,
  0x00,
  0x0D,
  0x49,
  0x48,
  0x44,
  0x52,
  0x00,
  0x00,
  0x00,
  0x01,
  0x00,
  0x00,
  0x00,
  0x01,
  0x08,
  0x06,
  0x00,
  0x00,
  0x00,
  0x1F,
  0x15,
  0xC4,
  0x89,
  0x00,
  0x00,
  0x00,
  0x0A,
  0x49,
  0x44,
  0x41,
  0x54,
  0x78,
  0x9C,
  0x63,
  0x00,
  0x01,
  0x00,
  0x00,
  0x05,
  0x00,
  0x01,
  0x0D,
  0x0A,
  0x2D,
  0xB4,
  0x00,
  0x00,
  0x00,
  0x00,
  0x49,
  0x45,
  0x4E,
  0x44,
  0xAE,
  0x42,
  0x60,
  0x82,
]);

class _SequentialCameraSession implements CameraSession {
  _SequentialCameraSession(this._paths, this._nextIndex);

  final List<String> _paths;
  final int Function() _nextIndex;

  @override
  Widget buildPreview() => const SizedBox(key: Key('widget-camera-preview'));

  @override
  Future<String> capture() async => _paths[_nextIndex()];

  @override
  Future<void> dispose() async {}
}

class _SequentialCameraGateway implements CameraGateway {
  _SequentialCameraGateway(this._paths);

  final List<String> _paths;
  int _index = 0;

  @override
  Future<bool> hasAccess() async => true;

  @override
  Future<CameraAccess> requestAccess() async => CameraAccess.granted;

  @override
  Future<void> openSettings() async {}

  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async => _SequentialCameraSession(
    _paths,
    () => _index < _paths.length ? _index++ : _paths.length - 1,
  );
}

class _SequenceAnalysisRepository implements AnalysisRepository {
  _SequenceAnalysisRepository(this._responses);

  final List<AnalyzeResponse> _responses;
  int _index = 0;

  @override
  Future<HealthResponse> checkHealth() => throw UnimplementedError();

  @override
  Future<AnalyzeResponse> analyzeImage(
    ImageInput input, {
    CancelToken? cancelToken,
  }) async {
    final idx = _index < _responses.length ? _index++ : _responses.length - 1;
    return _responses[idx];
  }
}

class _FailingMutationHistoryRepository implements AnalysisHistoryRepository {
  _FailingMutationHistoryRepository(this._inner);

  final AnalysisHistoryRepository _inner;
  bool failDelete = false;
  bool failClear = false;

  @override
  List<AnalysisHistoryEntry> loadSync() => _inner.loadSync();

  @override
  Future<List<AnalysisHistoryEntry>> saveEntry(
    AnalysisHistoryEntry entry, {
    String? sourceMimeType,
    String? sourceFileName,
    bool Function()? shouldCommit,
  }) => _inner.saveEntry(
    entry,
    sourceMimeType: sourceMimeType,
    sourceFileName: sourceFileName,
    shouldCommit: shouldCommit,
  );

  @override
  Future<List<AnalysisHistoryEntry>> deleteEntry(String id) async {
    if (failDelete) {
      throw PlatformException(code: 'delete_failed', message: 'Disk error');
    }
    return _inner.deleteEntry(id);
  }

  @override
  Future<List<AnalysisHistoryEntry>> clearAll() async {
    if (failClear) {
      throw PlatformException(code: 'clear_failed', message: 'Disk error');
    }
    return _inner.clearAll();
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late SharedPreferences prefs;
  late FakeSpeechGateway speechGateway;
  late Directory tempRoot;
  late Directory historyDir;
  late Directory sourceDir;
  late LocalHistoryImageStore imageStore;
  int fileCounter = 0;

  setUp(() async {
    SharedPreferences.setMockInitialValues(<String, Object>{});
    prefs = await SharedPreferences.getInstance();
    speechGateway = FakeSpeechGateway();
    tempRoot = Directory.systemTemp.createTempSync('visionassist_hist_ui_');
    historyDir = Directory(
      '${tempRoot.path}${Platform.pathSeparator}history_images',
    );
    sourceDir = Directory('${tempRoot.path}${Platform.pathSeparator}sources')
      ..createSync(recursive: true);
    imageStore = LocalHistoryImageStore(
      directoryResolver: () async => historyDir,
    );
    fileCounter = 0;
  });

  tearDown(() {
    try {
      tempRoot.deleteSync(recursive: true);
    } on FileSystemException {
      // Windows can briefly hold an image handle while preview disposes.
    }
  });

  File writeTempPng(String name) {
    final idx = fileCounter++;
    final file = File(
      '${sourceDir.path}${Platform.pathSeparator}${idx}_$name.png',
    )..writeAsBytesSync(_validPngBytes);
    return file;
  }

  Future<void> waitForFinder(WidgetTester tester, Finder finder) async {
    for (var i = 0; i < 200 && finder.evaluate().isEmpty; i++) {
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 10)),
      );
      await tester.pump(const Duration(milliseconds: 20));
    }
    expect(finder, findsOneWidget);
  }

  Future<void> scrollAndTap(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await tester.pumpAndSettle();
    await tester.tap(finder);
    await tester.pump();
  }

  Future<ProviderContainer> pumpHistory(
    WidgetTester tester, {
    List<AnalysisHistoryEntry> seedEntries = const [],
    ValueChanged<AnalysisHistoryEntry>? onOpenEntry,
    VoidCallback? onStartNewAnalysis,
    double textScale = 1.0,
    ThemeData? theme,
  }) async {
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
          speechGatewayProvider.overrideWithValue(speechGateway),
        ],
        child: MaterialApp(
          theme: theme ?? AppTheme.lightTheme,
          home: HistoryScreen(
            onOpenEntry: onOpenEntry ?? (_) {},
            onStartNewAnalysis: onStartNewAnalysis ?? () {},
          ),
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context)
                .copyWith(textScaler: TextScaler.linear(textScale)),
            child: child!,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    final container = ProviderScope.containerOf(
      tester.element(find.byType(HistoryScreen)),
    );
    for (final entry in seedEntries.reversed) {
      await tester.runAsync(
        () => container
            .read(analysisHistoryProvider.notifier)
            .recordAnalysis(
              image: ImageInput(
                filePath: entry.imagePath ?? '',
                fileName: 'sample.png',
                source: entry.source,
              ),
              response: entry.response,
              createdAt: entry.createdAt,
            ),
      );
    }
    await tester.pumpAndSettle();
    return container;
  }

  AnalysisHistoryEntry sampleEntry({
    ImageSourceType source = ImageSourceType.camera,
    String? imagePath,
  }) {
    return AnalysisHistoryEntry(
      id: 'seed-${source.name}',
      createdAt: DateTime.utc(2026, 12, 20, 9, 15),
      source: source,
      imagePath: imagePath,
      response: parse(successJson()),
    );
  }

  testWidgets('renders EmptyStateView when history is empty and handles CTA', (
    WidgetTester tester,
  ) async {
    var startedNew = 0;
    await pumpHistory(tester, onStartNewAnalysis: () => startedNew++);

    expect(find.byType(EmptyStateView), findsOneWidget);
    expect(find.text('No saved analyses yet'), findsOneWidget);
    await tester.tap(find.text('Start an Analysis'));
    await tester.pumpAndSettle();
    expect(startedNew, 1);
  });

  testWidgets(
    'supports viewing entry on /analysis with missing image fallback, TTS playback, delete, and clear all confirmation',
    (WidgetTester tester) async {
      final camFile = writeTempPng('deleted_capture');
      final galleryFile = writeTempPng('gallery_photo');
      final router = createAppRouter();
      addTearDown(router.dispose);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            sharedPreferencesProvider.overrideWithValue(prefs),
            historyImageStoreProvider.overrideWithValue(imageStore),
            speechGatewayProvider.overrideWithValue(speechGateway),
          ],
          child: MaterialApp.router(routerConfig: router),
        ),
      );
      await tester.pumpAndSettle();

      final container = ProviderScope.containerOf(
        tester.element(find.byType(MaterialApp)),
      );
      await tester.runAsync(() async {
        await container
            .read(analysisHistoryProvider.notifier)
            .recordAnalysis(
              image: ImageInput(
                filePath: camFile.path,
                fileName: 'deleted_capture.png',
                mimeType: 'image/png',
                source: ImageSourceType.camera,
              ),
              response: parse(successJson()),
            );
        await container
            .read(analysisHistoryProvider.notifier)
            .recordAnalysis(
              image: ImageInput(
                filePath: galleryFile.path,
                fileName: 'gallery_photo.png',
                mimeType: 'image/png',
                source: ImageSourceType.gallery,
              ),
              response: parse(successJson()),
            );
      });
      await tester.pumpAndSettle();

      // Simulate the newest entry's stored history image disappearing on disk.
      final newestOwnedPath = container
          .read(analysisHistoryProvider)
          .first
          .imagePath!;
      File(newestOwnedPath).deleteSync();

      await tester.ensureVisible(find.text('Analysis History'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Analysis History'));
      await tester.pumpAndSettle();
      expect(find.byType(HistoryScreen), findsOneWidget);
      expect(find.text('Showing 2 saved analyses.'), findsOneWidget);

      // Open the first saved entry on standalone /analysis route.
      await tester.tap(find.text('View Results').first);
      await tester.pumpAndSettle();
      expect(router.state.uri.toString(), AppRoutes.analysis);
      expect(find.byType(AnalysisResultsScreen), findsOneWidget);

      // Missing local file falls back cleanly in ImagePreviewContainer.
      await tester.ensureVisible(find.byType(ImagePreviewContainer));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await tester.pumpAndSettle();
      expect(
        find.text('Saved image file is no longer available on this device.'),
        findsOneWidget,
      );

      // TTS Play Description and Read Text controls work cleanly.
      await tester.ensureVisible(find.text('Play Description'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Play Description'));
      await tester.pump();
      expect(speechGateway.calls.last, startsWith('speak: An electric'));
      speechGateway.complete!();
      await tester.pumpAndSettle();

      await tester.ensureVisible(find.text('Read Text'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Read Text'));
      await tester.pump();
      expect(speechGateway.calls.last, 'speak: EMT.');

      // Return to History via Back to History button.
      await tester.ensureVisible(find.text('Back to History'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Back to History'));
      await tester.pumpAndSettle();
      expect(find.byType(HistoryScreen), findsOneWidget);

      // Delete one item.
      await tester.ensureVisible(find.text('Delete').first);
      await tester.pumpAndSettle();
      await tester.tap(find.text('Delete').first);
      await waitForFinder(tester, find.text('Showing 1 saved analysis.'));

      // Clear All History confirmation dialog: Cancel preserves, Clear All clears.
      await tester.ensureVisible(find.text('Clear All History'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Clear All History'));
      await tester.pumpAndSettle();
      expect(find.text('Clear all history?'), findsOneWidget);
      await tester.tap(find.text('Cancel'));
      await tester.pumpAndSettle();
      expect(find.text('Showing 1 saved analysis.'), findsOneWidget);

      await tester.ensureVisible(find.text('Clear All History'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Clear All History'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Clear All'));
      await waitForFinder(tester, find.byType(EmptyStateView));
    },
  );

  testWidgets(
    'camera capture -> analysis -> leave screen -> reopen from History retains and displays image',
    (WidgetTester tester) async {
      final camFile = writeTempPng('cam_leave');
      final camera = _SequentialCameraGateway([camFile.path]);
      final repo = _SequenceAnalysisRepository([parse(successJson())]);
      final router = createAppRouter();
      addTearDown(router.dispose);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            sharedPreferencesProvider.overrideWithValue(prefs),
            historyImageStoreProvider.overrideWithValue(imageStore),
            cameraGatewayProvider.overrideWithValue(camera),
            imageFileServiceProvider.overrideWithValue(
              const ImageFileService(ApiConfig()),
            ),
            analysisRepositoryProvider.overrideWithValue(repo),
            speechGatewayProvider.overrideWithValue(speechGateway),
          ],
          child: MaterialApp.router(routerConfig: router),
        ),
      );
      await tester.pumpAndSettle();

      await scrollAndTap(tester, find.text('Start Camera Analysis'));
      await waitForFinder(tester, find.text('Take Photo'));
      await scrollAndTap(tester, find.text('Take Photo'));
      await waitForFinder(tester, find.text('Analyze Image'));
      await scrollAndTap(tester, find.text('Analyze Image'));
      await waitForFinder(tester, find.text('Go Home'));

      // Leaving via Go Home deletes the temporary camera capture.
      await scrollAndTap(tester, find.text('Go Home'));
      await waitForFinder(tester, find.byType(HomeScreen));
      expect(camFile.existsSync(), isFalse);

      // Reopen from History: persistent image renders cleanly.
      await scrollAndTap(tester, find.text('Analysis History'));
      await waitForFinder(tester, find.text('View Results'));
      await scrollAndTap(tester, find.text('View Results'));
      await waitForFinder(tester, find.byType(AnalysisResultsScreen));

      await tester.ensureVisible(find.byType(ImagePreviewContainer));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await tester.pumpAndSettle();

      expect(find.byType(Image), findsOneWidget);
      expect(
        find.text('Saved image file is no longer available on this device.'),
        findsNothing,
      );
      expect(
        find.text('Original image not available on this device.'),
        findsNothing,
      );
    },
  );

  testWidgets(
    'camera capture -> analysis -> retake -> reopen previous History entry retains previous image',
    (WidgetTester tester) async {
      final cam1 = writeTempPng('cam_first');
      final cam2 = writeTempPng('cam_second');
      final camera = _SequentialCameraGateway([cam1.path, cam2.path]);
      final firstJson = successJson();
      final secondJson = successJson()
        ..['request_id'] = 'req-2'
        ..['analysis'] = <String, dynamic>{
          ...firstJson['analysis'] as Map<String, dynamic>,
          'scene_description': 'Second captured scene.',
        };
      final repo = _SequenceAnalysisRepository([
        parse(firstJson),
        parse(secondJson),
      ]);
      final router = createAppRouter();
      addTearDown(router.dispose);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            sharedPreferencesProvider.overrideWithValue(prefs),
            historyImageStoreProvider.overrideWithValue(imageStore),
            cameraGatewayProvider.overrideWithValue(camera),
            imageFileServiceProvider.overrideWithValue(
              const ImageFileService(ApiConfig()),
            ),
            analysisRepositoryProvider.overrideWithValue(repo),
            speechGatewayProvider.overrideWithValue(speechGateway),
          ],
          child: MaterialApp.router(routerConfig: router),
        ),
      );
      await tester.pumpAndSettle();

      // First capture & analysis.
      await scrollAndTap(tester, find.text('Start Camera Analysis'));
      await waitForFinder(tester, find.text('Take Photo'));
      await scrollAndTap(tester, find.text('Take Photo'));
      await waitForFinder(tester, find.text('Analyze Image'));
      await scrollAndTap(tester, find.text('Analyze Image'));
      await waitForFinder(tester, find.text('Analyze Another Image'));

      // Retake & second analysis.
      await scrollAndTap(tester, find.text('Analyze Another Image'));
      await waitForFinder(tester, find.text('Take Photo'));
      await scrollAndTap(tester, find.text('Take Photo'));
      await waitForFinder(tester, find.text('Analyze Image'));
      await scrollAndTap(tester, find.text('Analyze Image'));
      await waitForFinder(tester, find.text('Go Home'));

      await scrollAndTap(tester, find.text('Go Home'));
      await waitForFinder(tester, find.byType(HomeScreen));
      expect(cam1.existsSync(), isFalse);
      expect(cam2.existsSync(), isFalse);

      // Open History and select the PREVIOUS (2nd) entry.
      await scrollAndTap(tester, find.text('Analysis History'));
      await waitForFinder(tester, find.text('Showing 2 saved analyses.'));
      await scrollAndTap(tester, find.text('View Results').at(1));
      await waitForFinder(tester, find.byType(AnalysisResultsScreen));

      await tester.ensureVisible(find.byType(ImagePreviewContainer));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await tester.pumpAndSettle();

      expect(find.byType(Image), findsOneWidget);
      expect(
        find.text('Saved image file is no longer available on this device.'),
        findsNothing,
      );
    },
  );

  testWidgets(
    'surfaces error feedback and preserves provider state when delete or clearAll fails',
    (WidgetTester tester) async {
      final baseRepo = SharedPreferencesAnalysisHistoryRepository(
        prefs: prefs,
        imageStore: imageStore,
      );
      final failingRepo = _FailingMutationHistoryRepository(baseRepo);
      final src = writeTempPng('persist_err');

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            sharedPreferencesProvider.overrideWithValue(prefs),
            historyImageStoreProvider.overrideWithValue(imageStore),
            analysisHistoryRepositoryProvider.overrideWithValue(failingRepo),
            speechGatewayProvider.overrideWithValue(speechGateway),
          ],
          child: MaterialApp(
            theme: AppTheme.lightTheme,
            home: HistoryScreen(onOpenEntry: (_) {}, onStartNewAnalysis: () {}),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final container = ProviderScope.containerOf(
        tester.element(find.byType(HistoryScreen)),
      );
      await tester.runAsync(
        () => container
            .read(analysisHistoryProvider.notifier)
            .recordAnalysis(
              image: ImageInput(
                filePath: src.path,
                fileName: 'persist_err.png',
                mimeType: 'image/png',
                source: ImageSourceType.gallery,
              ),
              response: parse(successJson()),
            ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Showing 1 saved analysis.'), findsOneWidget);

      failingRepo.failDelete = true;
      await scrollAndTap(tester, find.text('Delete'));
      await tester.pumpAndSettle();
      expect(
        find.text('Could not remove analysis from history.'),
        findsOneWidget,
      );
      expect(find.text('Showing 1 saved analysis.'), findsOneWidget);
      expect(container.read(analysisHistoryProvider), hasLength(1));

      failingRepo.failClear = true;
      await scrollAndTap(tester, find.text('Clear All History'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Clear All'));
      await tester.pumpAndSettle();
      expect(find.text('Could not clear analysis history.'), findsOneWidget);
      expect(find.text('Showing 1 saved analysis.'), findsOneWidget);
      expect(container.read(analysisHistoryProvider), hasLength(1));
    },
  );

  testWidgets(
    'exposes semantic headings, 48dp buttons, and renders cleanly at 2.5x text scale',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(360, 640);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);

      final semanticsHandle = tester.ensureSemantics();
      try {
        await pumpHistory(
          tester,
          seedEntries: [sampleEntry()],
          textScale: 2.5,
          theme: AppTheme.darkTheme,
        );
        expect(tester.takeException(), isNull);

        final header = tester.getSemantics(find.text('Camera'));
        expect(header.flagsCollection.isHeader, isTrue);

        final viewButtonSize = tester.getSize(
          find.widgetWithText(FilledButton, 'View Results'),
        );
        expect(
          viewButtonSize.height,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );

        final deleteButtonSize = tester.getSize(
          find.widgetWithText(OutlinedButton, 'Delete'),
        );
        expect(
          deleteButtonSize.height,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );
      } finally {
        semanticsHandle.dispose();
      }
    },
  );

  testWidgets(
    'shows accessible BackButton wired to onExit in empty and populated states and dismisses dialog before exit',
    (WidgetTester tester) async {
      final semanticsHandle = tester.ensureSemantics();
      try {
        var exitCount = 0;

        // Without onExit, standalone root screen omits BackButton.
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              sharedPreferencesProvider.overrideWithValue(prefs),
              historyImageStoreProvider.overrideWithValue(imageStore),
              speechGatewayProvider.overrideWithValue(speechGateway),
            ],
            child: MaterialApp(
              theme: AppTheme.lightTheme,
              home: HistoryScreen(
                onOpenEntry: (_) {},
                onStartNewAnalysis: () {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(BackButton), findsNothing);

        // Empty state with onExit shows accessible BackButton and handles system Back.
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              sharedPreferencesProvider.overrideWithValue(prefs),
              historyImageStoreProvider.overrideWithValue(imageStore),
              speechGatewayProvider.overrideWithValue(speechGateway),
            ],
            child: MaterialApp(
              theme: AppTheme.lightTheme,
              home: HistoryScreen(
                onOpenEntry: (_) {},
                onStartNewAnalysis: () {},
                onExit: () => exitCount++,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final emptyBackButton = find.byType(BackButton);
        expect(emptyBackButton, findsOneWidget);
        final backSize = tester.getSize(emptyBackButton);
        expect(
          backSize.width,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );
        expect(
          backSize.height,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );
        expect(tester.getSemantics(emptyBackButton).label, contains('Back'));

        await tester.tap(emptyBackButton);
        await tester.pumpAndSettle();
        expect(exitCount, 1);

        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
        expect(exitCount, 2);

        // Populated state wires BackButton and lets open dialog consume Back first.
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              sharedPreferencesProvider.overrideWithValue(prefs),
              historyImageStoreProvider.overrideWithValue(imageStore),
              speechGatewayProvider.overrideWithValue(speechGateway),
            ],
            child: MaterialApp(
              theme: AppTheme.lightTheme,
              home: HistoryScreen(
                onOpenEntry: (_) {},
                onStartNewAnalysis: () {},
                onExit: () => exitCount++,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final container = ProviderScope.containerOf(
          tester.element(find.byType(HistoryScreen)),
        );
        final entry = sampleEntry();
        await tester.runAsync(
          () => container
              .read(analysisHistoryProvider.notifier)
              .recordAnalysis(
                image: ImageInput(
                  filePath: entry.imagePath ?? '',
                  fileName: 'sample.png',
                  source: entry.source,
                ),
                response: entry.response,
                createdAt: entry.createdAt,
              ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(BackButton), findsOneWidget);
        await tester.tap(find.byType(BackButton));
        await tester.pumpAndSettle();
        expect(exitCount, 3);

        await tester.ensureVisible(find.text('Clear All History'));
        await tester.tap(find.text('Clear All History'));
        await tester.pumpAndSettle();
        expect(find.text('Clear all history?'), findsOneWidget);

        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
        expect(find.text('Clear all history?'), findsNothing);
        expect(exitCount, 3);
      } finally {
        semanticsHandle.dispose();
      }
    },
  );
}
