import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:vision_assist_app/core/config/api_config.dart';
import 'package:vision_assist_app/features/analysis/data/analysis_repository.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/history/data/analysis_history_repository.dart';
import 'package:vision_assist_app/features/history/data/history_image_store.dart';
import 'package:vision_assist_app/features/history/domain/analysis_history_entry.dart';
import 'package:vision_assist_app/features/history/providers/analysis_history_providers.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/data/image_file_service.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_controller.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/settings/providers/settings_providers.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/health_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';

import '../analysis/analysis_fixtures.dart';
import '../image_acquisition/fakes.dart';

class _RecordingRepository implements AnalysisRepository {
  _RecordingRepository(this.response);

  AnalyzeResponse response;

  @override
  Future<HealthResponse> checkHealth() => throw UnimplementedError();

  @override
  Future<AnalyzeResponse> analyzeImage(
    ImageInput input, {
    CancelToken? cancelToken,
  }) async => response;
}

class _FailingCopyImageStore implements HistoryImageStore {
  @override
  Future<String?> retainImage({
    required String sourcePath,
    required String entryId,
    String? mimeType,
    String? fileName,
  }) async => null;

  @override
  Future<void> deleteIfOwned(
    String? imagePath, {
    Iterable<String?> referencedPaths = const <String?>[],
  }) async {}

  @override
  Future<void> clearAll() async {}
}

class _DelayedCopyImageStore implements HistoryImageStore {
  _DelayedCopyImageStore(this._delegate);

  final HistoryImageStore _delegate;
  Completer<void>? gate;
  int retainCalls = 0;

  @override
  Future<String?> retainImage({
    required String sourcePath,
    required String entryId,
    String? mimeType,
    String? fileName,
  }) async {
    retainCalls++;
    final pending = gate;
    if (pending != null) {
      await pending.future;
    }
    return _delegate.retainImage(
      sourcePath: sourcePath,
      entryId: entryId,
      mimeType: mimeType,
      fileName: fileName,
    );
  }

  @override
  Future<void> deleteIfOwned(
    String? imagePath, {
    Iterable<String?> referencedPaths = const <String?>[],
  }) => _delegate.deleteIfOwned(imagePath, referencedPaths: referencedPaths);

  @override
  Future<void> clearAll() => _delegate.clearAll();
}

class _FaultySharedPreferences implements SharedPreferences {
  _FaultySharedPreferences(this._delegate);

  final SharedPreferences _delegate;
  Object? setStringError;
  Object? removeError;
  bool returnFalseOnSetString = false;
  bool returnFalseOnRemove = false;
  Completer<void>? setStringGate;
  int setStringCalls = 0;

  @override
  bool containsKey(String key) => _delegate.containsKey(key);

  @override
  Object? get(String key) => _delegate.get(key);

  @override
  bool? getBool(String key) => _delegate.getBool(key);

  @override
  double? getDouble(String key) => _delegate.getDouble(key);

  @override
  int? getInt(String key) => _delegate.getInt(key);

  @override
  Set<String> getKeys() => _delegate.getKeys();

  @override
  String? getString(String key) => _delegate.getString(key);

  @override
  List<String>? getStringList(String key) => _delegate.getStringList(key);

  @override
  Future<void> reload() => _delegate.reload();

  @override
  Future<bool> clear() => _delegate.clear();

  @override
  @Deprecated('No-op')
  Future<bool> commit() async => true;

  @override
  Future<bool> remove(String key) async {
    final err = removeError;
    if (err != null) throw err;
    if (returnFalseOnRemove) return false;
    return _delegate.remove(key);
  }

  @override
  Future<bool> setBool(String key, bool value) => _delegate.setBool(key, value);

  @override
  Future<bool> setDouble(String key, double value) =>
      _delegate.setDouble(key, value);

  @override
  Future<bool> setInt(String key, int value) => _delegate.setInt(key, value);

  @override
  Future<bool> setString(String key, String value) async {
    setStringCalls++;
    final gate = setStringGate;
    if (gate != null) {
      await gate.future;
    }
    final err = setStringError;
    if (err != null) throw err;
    if (returnFalseOnSetString) return false;
    return _delegate.setString(key, value);
  }

  @override
  Future<bool> setStringList(String key, List<String> value) =>
      _delegate.setStringList(key, value);
}

class _RealTempCameraSession implements CameraSession {
  _RealTempCameraSession(this._capturePath);

  final String Function() _capturePath;
  int disposeCount = 0;

  @override
  Widget buildPreview() => const SizedBox(key: Key('real-camera-preview'));

  @override
  Future<String> capture() async => _capturePath();

  @override
  Future<void> dispose() async => disposeCount++;
}

class _RealTempCameraGateway implements CameraGateway {
  _RealTempCameraGateway(this._paths);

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
  }) async => _RealTempCameraSession(
    () => _paths[_index < _paths.length ? _index++ : _paths.length - 1],
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late SharedPreferences prefs;
  late Directory tempRoot;
  late Directory historyDir;
  late Directory sourceDir;
  late LocalHistoryImageStore imageStore;
  int fileCounter = 0;

  setUp(() async {
    SharedPreferences.setMockInitialValues(<String, Object>{});
    prefs = await SharedPreferences.getInstance();
    tempRoot = Directory.systemTemp.createTempSync('visionassist_hist_test_');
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
      // Ignore transient Windows file lock during teardown.
    }
  });

  File createSampleImageFile({String name = 'sample.jpg', List<int>? bytes}) {
    final index = fileCounter++;
    final file = File(
      '${sourceDir.path}${Platform.pathSeparator}${index}_$name',
    );
    file.writeAsBytesSync(
      bytes ?? <int>[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, index & 0xFF],
    );
    return file;
  }

  AnalysisHistoryEntry makeEntry(
    String id, {
    DateTime? createdAt,
    ImageSourceType source = ImageSourceType.gallery,
    String? imagePath,
    AnalyzeResponse? response,
  }) {
    return AnalysisHistoryEntry(
      id: id,
      createdAt: createdAt ?? DateTime.utc(2026, 12, 20, 10, 30),
      source: source,
      imagePath: imagePath,
      response: response ?? parse(successJson()),
    );
  }

  group('AnalysisHistoryEntry', () {
    test('round-trips JSON cleanly and handles optional imagePath', () {
      final entry = makeEntry('entry-1', imagePath: null);
      final decoded = AnalysisHistoryEntry.fromJson(entry.toJson());
      expect(decoded, equals(entry));
      expect(decoded.imagePath, isNull);
      expect(decoded.sourceLabel, 'Gallery');
      expect(decoded.previewDescription, contains('An electric transit bus'));
    });

    test('rejects invalid id, timestamp, source, or response', () {
      final valid = makeEntry('entry-1').toJson();
      expect(
        () => AnalysisHistoryEntry.fromJson({...valid, 'id': '  '}),
        throwsFormatException,
      );
      expect(
        () => AnalysisHistoryEntry.fromJson({...valid, 'created_at': 'bad'}),
        throwsFormatException,
      );
      expect(
        () => AnalysisHistoryEntry.fromJson({...valid, 'source': 'unknown'}),
        throwsFormatException,
      );
      expect(
        () => AnalysisHistoryEntry.fromJson({...valid, 'response': 'bad'}),
        throwsFormatException,
      );
    });
  });

  group('LocalHistoryImageStore', () {
    test('copies valid source files and rejects missing, empty, or directory inputs', () async {
      final source = createSampleImageFile(name: 'bus.jpg');
      final retained = await imageStore.retainImage(
        sourcePath: source.path,
        entryId: 'entry:1',
        mimeType: 'image/jpeg',
      );
      expect(retained, isNotNull);
      expect(retained, startsWith(historyDir.path));
      expect(File(retained!).existsSync(), isTrue);
      expect(File(retained).readAsBytesSync(), source.readAsBytesSync());

      // Missing file returns null gracefully.
      expect(
        await imageStore.retainImage(
          sourcePath: '${sourceDir.path}${Platform.pathSeparator}missing.jpg',
          entryId: 'entry-missing',
        ),
        isNull,
      );

      // Empty file returns null gracefully.
      final emptyFile = File(
        '${sourceDir.path}${Platform.pathSeparator}empty.jpg',
      )..writeAsBytesSync(const <int>[]);
      expect(
        await imageStore.retainImage(
          sourcePath: emptyFile.path,
          entryId: 'entry-empty',
        ),
        isNull,
      );

      // Directory path returns null gracefully.
      expect(
        await imageStore.retainImage(
          sourcePath: sourceDir.path,
          entryId: 'entry-dir',
        ),
        isNull,
      );
    });

    test('never deletes files outside the history-owned directory', () async {
      final externalFile = createSampleImageFile(name: 'gallery_original.jpg');
      final traversalPath =
          '${historyDir.path}${Platform.pathSeparator}..${Platform.pathSeparator}sources${Platform.pathSeparator}${externalFile.uri.pathSegments.last}';

      await imageStore.deleteIfOwned(externalFile.path);
      await imageStore.deleteIfOwned(traversalPath);
      await imageStore.clearAll();

      expect(externalFile.existsSync(), isTrue);
    });

    test('does not cache temporary fallback on Android when MethodChannel fails and succeeds once available', () async {
      const channel = MethodChannel(
        'com.visionassist.vision_assist_app/storage',
      );
      final androidFilesDir = Directory(
        '${tempRoot.path}${Platform.pathSeparator}android_files',
      )..createSync(recursive: true);
      var failChannel = true;
      var channelCalls = 0;

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            if (call.method == 'getApplicationFilesDir') {
              channelCalls++;
              if (failChannel) {
                throw PlatformException(
                  code: 'unavailable',
                  message: 'Channel temporarily unavailable',
                );
              }
              return androidFilesDir.path;
            }
            return null;
          });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, null);
      });

      final androidStore = LocalHistoryImageStore(isAndroid: () => true);
      final src = createSampleImageFile(name: 'android_test.jpg');

      // First call fails MethodChannel -> returns null and does not cache temp fallback.
      final firstResult = await androidStore.retainImage(
        sourcePath: src.path,
        entryId: 'android-1',
      );
      expect(firstResult, isNull);
      expect(channelCalls, 1);

      // Second call succeeds once channel recovers -> uses filesDir/history_images and caches it.
      failChannel = false;
      final secondResult = await androidStore.retainImage(
        sourcePath: src.path,
        entryId: 'android-2',
      );
      expect(secondResult, isNotNull);
      expect(
        secondResult,
        startsWith(
          '${androidFilesDir.path}${Platform.pathSeparator}${LocalHistoryImageStore.directoryName}',
        ),
      );
      expect(File(secondResult!).existsSync(), isTrue);
      expect(channelCalls, 2);

      // Third call reuses cached filesDir without querying the MethodChannel again.
      final thirdResult = await androidStore.retainImage(
        sourcePath: src.path,
        entryId: 'android-3',
      );
      expect(thirdResult, isNotNull);
      expect(channelCalls, 2);
    });
  });

  group('SharedPreferencesAnalysisHistoryRepository', () {
    test('persists entries newest-first, enforces FIFO cap and evicts owned images, deletes, and clears', () async {
      final repo = SharedPreferencesAnalysisHistoryRepository(
        prefs: prefs,
        imageStore: imageStore,
        maxEntries: 3,
      );

      final src1 = createSampleImageFile(name: 'img1.jpg');
      final src2 = createSampleImageFile(name: 'img2.jpg');
      final src3 = createSampleImageFile(name: 'img3.jpg');
      final src4 = createSampleImageFile(name: 'img4.jpg');

      final after1 = await repo.saveEntry(makeEntry('1', imagePath: src1.path));
      final path1 = after1.first.imagePath!;
      final after2 = await repo.saveEntry(makeEntry('2', imagePath: src2.path));
      final path2 = after2.first.imagePath!;
      final after3 = await repo.saveEntry(makeEntry('3', imagePath: src3.path));
      final path3 = after3.first.imagePath!;
      final afterFourth = await repo.saveEntry(
        makeEntry('4', imagePath: src4.path),
      );
      final path4 = afterFourth.first.imagePath!;

      expect(afterFourth.map((e) => e.id).toList(), ['4', '3', '2']);
      // FIFO eviction removed entry '1's owned image while retaining 2..4.
      expect(File(path1).existsSync(), isFalse);
      expect(File(path2).existsSync(), isTrue);
      expect(File(path3).existsSync(), isTrue);
      expect(File(path4).existsSync(), isTrue);
      // External sources were never deleted by history eviction.
      expect(src1.existsSync(), isTrue);

      // Reloading from fresh repository instance reads persisted bounded history.
      final reloadedRepo = SharedPreferencesAnalysisHistoryRepository(
        prefs: prefs,
        imageStore: imageStore,
        maxEntries: 3,
      );
      expect(reloadedRepo.loadSync().map((e) => e.id).toList(), [
        '4',
        '3',
        '2',
      ]);

      // Deleting one entry removes its owned image.
      final afterDelete = await reloadedRepo.deleteEntry('3');
      expect(afterDelete.map((e) => e.id).toList(), ['4', '2']);
      expect(File(path3).existsSync(), isFalse);
      expect(File(path2).existsSync(), isTrue);
      expect(File(path4).existsSync(), isTrue);

      // Clearing all history removes all owned images while sparing sources.
      final afterClear = await reloadedRepo.clearAll();
      expect(afterClear, isEmpty);
      expect(reloadedRepo.loadSync(), isEmpty);
      expect(File(path2).existsSync(), isFalse);
      expect(File(path4).existsSync(), isFalse);
      expect(src2.existsSync(), isTrue);
      expect(src4.existsSync(), isTrue);
    });

    test('preserves shared owned image reference until last referencing entry is removed', () async {
      final repo = SharedPreferencesAnalysisHistoryRepository(
        prefs: prefs,
        imageStore: imageStore,
        maxEntries: 2,
      );

      final src = createSampleImageFile(name: 'shared.jpg');
      final firstSaved = await repo.saveEntry(
        makeEntry('a', imagePath: src.path),
      );
      final sharedOwnedPath = firstSaved.single.imagePath!;

      // Seed a second entry pointing to the same owned file path.
      final afterSecond = await repo.saveEntry(
        makeEntry('b', imagePath: sharedOwnedPath),
      );
      expect(afterSecond.map((e) => e.imagePath).toList(), [
        sharedOwnedPath,
        sharedOwnedPath,
      ]);

      // Deleting 'a' must NOT delete sharedOwnedPath while 'b' references it.
      await repo.deleteEntry('a');
      expect(File(sharedOwnedPath).existsSync(), isTrue);

      // Deleting 'b' removes the last reference, so sharedOwnedPath is deleted.
      await repo.deleteEntry('b');
      expect(File(sharedOwnedPath).existsSync(), isFalse);
    });

    test('FIFO eviction preserves shared owned image reference until last referencing entry is evicted', () async {
      final repo = SharedPreferencesAnalysisHistoryRepository(
        prefs: prefs,
        imageStore: imageStore,
        maxEntries: 2,
      );

      final src1 = createSampleImageFile(name: 'fifo_shared.jpg');
      final src3 = createSampleImageFile(name: 'fifo_3.jpg');
      final src4 = createSampleImageFile(name: 'fifo_4.jpg');

      final saved1 = await repo.saveEntry(makeEntry('1', imagePath: src1.path));
      final sharedPath = saved1.single.imagePath!;

      // Entry '2' shares sharedPath with entry '1'.
      await repo.saveEntry(makeEntry('2', imagePath: sharedPath));

      // Saving '3' evicts '1', but '2' still references sharedPath.
      final after3 = await repo.saveEntry(makeEntry('3', imagePath: src3.path));
      expect(after3.map((e) => e.id).toList(), ['3', '2']);
      expect(File(sharedPath).existsSync(), isTrue);

      // Saving '4' evicts '2' (last reference), so sharedPath is deleted.
      final after4 = await repo.saveEntry(makeEntry('4', imagePath: src4.path));
      expect(after4.map((e) => e.id).toList(), ['4', '3']);
      expect(File(sharedPath).existsSync(), isFalse);
    });

    test(
      'replacing an existing entry ID deletes the old unreferenced owned image',
      () async {
        final repo = SharedPreferencesAnalysisHistoryRepository(
          prefs: prefs,
          imageStore: imageStore,
          maxEntries: 5,
        );

        final src1 = createSampleImageFile(name: 'replace_1.jpg');
        final src2 = createSampleImageFile(name: 'replace_2.jpg');

        final first = await repo.saveEntry(
          makeEntry('dup-id', imagePath: src1.path),
        );
        final firstPath = first.single.imagePath!;
        expect(File(firstPath).existsSync(), isTrue);

        final second = await repo.saveEntry(
          makeEntry('dup-id', imagePath: src2.path),
        );
        expect(second, hasLength(1));
        final secondPath = second.single.imagePath!;
        expect(secondPath, isNot(firstPath));
        expect(File(secondPath).existsSync(), isTrue);
        expect(File(firstPath).existsSync(), isFalse);
      },
    );

    test('serializes concurrent repository mutations without losing entries or leaking files', () async {
      final delayedStore = _DelayedCopyImageStore(imageStore);
      final repo = SharedPreferencesAnalysisHistoryRepository(
        prefs: prefs,
        imageStore: delayedStore,
        maxEntries: 5,
      );

      final src1 = createSampleImageFile(name: 'conc_1.jpg');
      final src2 = createSampleImageFile(name: 'conc_2.jpg');
      final src3 = createSampleImageFile(name: 'conc_3.jpg');

      final f1 = repo.saveEntry(makeEntry('c1', imagePath: src1.path));
      final f2 = repo.saveEntry(makeEntry('c2', imagePath: src2.path));
      final f3 = repo.deleteEntry('c1');
      final f4 = repo.saveEntry(makeEntry('c3', imagePath: src3.path));

      await Future.wait([f1, f2, f3, f4]);

      final finalEntries = repo.loadSync();
      expect(finalEntries.map((e) => e.id).toList(), ['c3', 'c2']);
      final ownedFiles = historyDir
          .listSync()
          .whereType<File>()
          .map((f) => f.path)
          .toSet();
      expect(ownedFiles, hasLength(2));
      for (final entry in finalEntries) {
        expect(ownedFiles, contains(entry.imagePath));
      }
    });

    test('cleans up copied file on failed persistence and allows subsequent writes', () async {
      final faultyPrefs = _FaultySharedPreferences(prefs)
        ..setStringError = PlatformException(
          code: 'write_failed',
          message: 'Disk full',
        );
      final repo = SharedPreferencesAnalysisHistoryRepository(
        prefs: faultyPrefs,
        imageStore: imageStore,
      );

      final src1 = createSampleImageFile(name: 'fail_persist.jpg');
      await expectLater(
        () => repo.saveEntry(makeEntry('f1', imagePath: src1.path)),
        throwsA(isA<PlatformException>()),
      );
      expect(repo.loadSync(), isEmpty);
      if (historyDir.existsSync()) {
        expect(historyDir.listSync().whereType<File>(), isEmpty);
      }

      // Subsequent write succeeds once persistence recovers (_writeQueue not poisoned).
      faultyPrefs.setStringError = null;
      final src2 = createSampleImageFile(name: 'recover_persist.jpg');
      final recovered = await repo.saveEntry(
        makeEntry('f2', imagePath: src2.path),
      );
      expect(recovered, hasLength(1));
      expect(recovered.single.id, 'f2');
      expect(File(recovered.single.imagePath!).existsSync(), isTrue);
    });

    test('keeps AnalysisHistoryController state consistent when deleteEntry or clearAll fails', () async {
      final faultyPrefs = _FaultySharedPreferences(prefs);
      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(faultyPrefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
        ],
      );
      addTearDown(container.dispose);

      final controller = container.read(analysisHistoryProvider.notifier);
      final src = createSampleImageFile(name: 'keep_on_err.jpg');
      await controller.recordAnalysis(
        image: ImageInput(
          filePath: src.path,
          fileName: 'keep_on_err.jpg',
          mimeType: 'image/jpeg',
          source: ImageSourceType.gallery,
        ),
        response: parse(successJson()),
      );
      final initial = container.read(analysisHistoryProvider);
      expect(initial, hasLength(1));
      final retainedPath = initial.single.imagePath!;

      faultyPrefs.returnFalseOnSetString = true;
      await expectLater(
        () => controller.deleteEntry(initial.single.id),
        throwsA(isA<PlatformException>()),
      );
      expect(container.read(analysisHistoryProvider), equals(initial));
      expect(File(retainedPath).existsSync(), isTrue);

      faultyPrefs
        ..returnFalseOnSetString = false
        ..removeError = PlatformException(
          code: 'remove_failed',
          message: 'Locked',
        );
      await expectLater(controller.clearAll, throwsA(isA<PlatformException>()));
      expect(container.read(analysisHistoryProvider), equals(initial));
      expect(File(retainedPath).existsSync(), isTrue);
    });

    test('keeps AnalysisHistoryController state consistent across overlapping mutations and trailing failure', () async {
      final faultyPrefs = _FaultySharedPreferences(prefs);
      final delayedStore = _DelayedCopyImageStore(imageStore)
        ..gate = Completer<void>();
      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(faultyPrefs),
          historyImageStoreProvider.overrideWithValue(delayedStore),
        ],
      );
      addTearDown(container.dispose);

      final controller = container.read(analysisHistoryProvider.notifier);
      final src1 = createSampleImageFile(name: 'overlap_1.jpg');
      final src2 = createSampleImageFile(name: 'overlap_2.jpg');

      final save1 = controller.recordAnalysis(
        image: ImageInput(
          filePath: src1.path,
          fileName: 'overlap_1.jpg',
          mimeType: 'image/jpeg',
          source: ImageSourceType.gallery,
        ),
        response: parse(successJson()),
      );
      await pumpEventQueue();

      // Queue a second save and then clearAll concurrently while save1 is pending.
      final save2 = controller.recordAnalysis(
        image: ImageInput(
          filePath: src2.path,
          fileName: 'overlap_2.jpg',
          mimeType: 'image/jpeg',
          source: ImageSourceType.gallery,
        ),
        response: parse(successJson()),
      );
      final clearing = controller.clearAll();

      delayedStore.gate!.complete();
      delayedStore.gate = null;
      await Future.wait([save1, save2, clearing]);

      // Final provider state reflects clearAll, not the older saves.
      expect(container.read(analysisHistoryProvider), isEmpty);

      // Now test a succeeding save followed by a failing clearAll:
      final src3 = createSampleImageFile(name: 'overlap_3.jpg');
      final save3 = controller.recordAnalysis(
        image: ImageInput(
          filePath: src3.path,
          fileName: 'overlap_3.jpg',
          mimeType: 'image/jpeg',
          source: ImageSourceType.gallery,
        ),
        response: parse(successJson()),
      );
      faultyPrefs.removeError = PlatformException(
        code: 'remove_failed',
        message: 'Locked',
      );
      final failingClear = controller.clearAll();

      await save3;
      await expectLater(failingClear, throwsA(isA<PlatformException>()));

      // Even though save3 saw a newer mutation in flight, failingClear synced state to loadSync().
      final persisted = container.read(analysisHistoryProvider);
      expect(persisted, hasLength(1));
      expect(File(persisted.single.imagePath!).existsSync(), isTrue);
    });

    test(
      'keeps history consistent with null imagePath when image copy fails',
      () async {
        final repo = SharedPreferencesAnalysisHistoryRepository(
          prefs: prefs,
          imageStore: _FailingCopyImageStore(),
        );
        final src = createSampleImageFile(name: 'unreadable.jpg');
        final saved = await repo.saveEntry(
          makeEntry('copy-fail', imagePath: src.path),
        );

        expect(saved, hasLength(1));
        expect(saved.single.imagePath, isNull);
        expect(repo.loadSync().single.imagePath, isNull);
      },
    );

    test(
      'recovers safely from corrupted JSON and skips invalid items',
      () async {
        await prefs.setString(
          SharedPreferencesAnalysisHistoryRepository.storageKey,
          '{not valid json',
        );
        final repo = SharedPreferencesAnalysisHistoryRepository(
          prefs: prefs,
          imageStore: imageStore,
        );
        expect(repo.loadSync(), isEmpty);

        final validJson = makeEntry('valid-1').toJson();
        await prefs.setString(
          SharedPreferencesAnalysisHistoryRepository.storageKey,
          jsonEncode([
            {'id': 'broken', 'created_at': 'bad-date'},
            'not-a-map',
            validJson,
          ]),
        );
        final entries = repo.loadSync();
        expect(entries, hasLength(1));
        expect(entries.single.id, 'valid-1');
      },
    );
  });

  group('ImageAcquisitionController history retention', () {
    test('retains gallery copy even if original source disappears and skips error status', () async {
      final galleryFile = createSampleImageFile(name: 'bus.jpg');
      final gallery = FakeGalleryGateway()..path = galleryFile.path;
      final files = FakeImageFileService();
      final success = parse(successJson());
      final errorJson = successJson()..['status'] = 'error';
      final errorResponse = parse(errorJson);
      final repo = _RecordingRepository(success);

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
          galleryGatewayProvider.overrideWithValue(gallery),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      addTearDown(container.dispose);
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      addTearDown(sub.close);

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.pickFromGallery();
      await controller.submit();

      var history = container.read(analysisHistoryProvider);
      expect(history, hasLength(1));
      expect(history.single.source, ImageSourceType.gallery);
      final retainedPath = history.single.imagePath!;
      expect(retainedPath, startsWith(historyDir.path));
      expect(retainedPath, isNot(galleryFile.path));
      expect(File(retainedPath).existsSync(), isTrue);

      // Even if the transient gallery cache file is evicted by OS, history copy remains.
      galleryFile.deleteSync();
      expect(File(retainedPath).existsSync(), isTrue);

      // Error overall status should NOT be saved into history.
      repo.response = errorResponse;
      final secondGalleryFile = createSampleImageFile(name: 'bus2.jpg');
      gallery.path = secondGalleryFile.path;
      await controller.pickFromGallery();
      await controller.submit();

      history = container.read(analysisHistoryProvider);
      expect(history, hasLength(1));

      // Persisted across a fresh container reading the same SharedPreferences & store.
      final nextContainer = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
        ],
      );
      addTearDown(nextContainer.dispose);
      final reloaded = nextContainer.read(analysisHistoryProvider);
      expect(reloaded, hasLength(1));
      expect(reloaded.single.imagePath, retainedPath);
      expect(File(reloaded.single.imagePath!).existsSync(), isTrue);
    });

    test('camera capture -> analysis -> discard/dispose retains history-owned file while deleting temp capture', () async {
      final cameraTemp = createSampleImageFile(name: 'cam_temp_1.jpg');
      final camera = _RealTempCameraGateway([cameraTemp.path]);
      final realFiles = const ImageFileService(ApiConfig());
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(realFiles),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      final controller = container.read(imageAcquisitionProvider.notifier);

      await controller.startCamera();
      await controller.capture();
      await controller.submit();

      final historyEntry = container.read(analysisHistoryProvider).single;
      final retainedPath = historyEntry.imagePath!;
      expect(retainedPath, startsWith(historyDir.path));
      expect(File(retainedPath).existsSync(), isTrue);

      // Leave screen (discard + dispose): temporary capture is deleted, history copy survives.
      await controller.discard();
      sub.close();
      container.dispose();

      expect(cameraTemp.existsSync(), isFalse);
      expect(File(retainedPath).existsSync(), isTrue);
    });

    test('camera capture -> analysis -> retake keeps previous history entry image intact', () async {
      final cam1 = createSampleImageFile(name: 'cam_1.jpg');
      final cam2 = createSampleImageFile(name: 'cam_2.jpg');
      final camera = _RealTempCameraGateway([cam1.path, cam2.path]);
      final realFiles = const ImageFileService(ApiConfig());
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(realFiles),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      addTearDown(container.dispose);
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      addTearDown(sub.close);

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      await controller.capture();
      await controller.submit();

      // Retake another photo and analyze it.
      await controller.startCamera();
      expect(cam1.existsSync(), isFalse);
      await controller.capture();
      await controller.submit();
      await controller.discard();

      final history = container.read(analysisHistoryProvider);
      expect(history, hasLength(2));
      expect(cam2.existsSync(), isFalse);
      expect(File(history[0].imagePath!).existsSync(), isTrue);
      expect(File(history[1].imagePath!).existsSync(), isTrue);
      expect(history[0].imagePath, isNot(history[1].imagePath));
    });

    test('delayed save followed by cancelSubmission prevents history commit and keeps source intact', () async {
      final cam = createSampleImageFile(name: 'delayed_cancel.jpg');
      final camera = _RealTempCameraGateway([cam.path]);
      final delayedStore = _DelayedCopyImageStore(imageStore)
        ..gate = Completer<void>();
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(delayedStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(
            const ImageFileService(ApiConfig()),
          ),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      addTearDown(container.dispose);
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      addTearDown(sub.close);

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      await controller.capture();

      final submission = controller.submit();
      await pumpEventQueue();
      expect(delayedStore.retainCalls, 1);

      // Cancel while history copy is still pending.
      controller.cancelSubmission();
      expect(controller.state.runtimeType.toString(), 'ImageReady');

      delayedStore.gate!.complete();
      await submission;

      expect(controller.state.runtimeType.toString(), 'ImageReady');
      expect(container.read(analysisHistoryProvider), isEmpty);
      expect(cam.existsSync(), isTrue);
      if (historyDir.existsSync()) {
        expect(historyDir.listSync().whereType<File>(), isEmpty);
      }
    });

    test('delayed save followed by discard waits for pending copy, skips commit, and cleans up files', () async {
      final cam = createSampleImageFile(name: 'delayed_discard.jpg');
      final camera = _RealTempCameraGateway([cam.path]);
      final delayedStore = _DelayedCopyImageStore(imageStore)
        ..gate = Completer<void>();
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(delayedStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(
            const ImageFileService(ApiConfig()),
          ),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      addTearDown(container.dispose);
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      addTearDown(sub.close);

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      await controller.capture();

      final submission = controller.submit();
      await pumpEventQueue();
      expect(delayedStore.retainCalls, 1);

      final discarding = controller.discard();
      await pumpEventQueue();
      // Source file must NOT be deleted before the pending copy completes.
      expect(cam.existsSync(), isTrue);

      delayedStore.gate!.complete();
      await Future.wait([submission, discarding]);

      expect(cam.existsSync(), isFalse);
      expect(container.read(analysisHistoryProvider), isEmpty);
      if (historyDir.existsSync()) {
        expect(historyDir.listSync().whereType<File>(), isEmpty);
      }
    });

    test('delayed save followed by retake waits before deleting first capture and commits only second analysis', () async {
      final cam1 = createSampleImageFile(name: 'delayed_retake_1.jpg');
      final cam2 = createSampleImageFile(name: 'delayed_retake_2.jpg');
      final camera = _RealTempCameraGateway([cam1.path, cam2.path]);
      final delayedStore = _DelayedCopyImageStore(imageStore)
        ..gate = Completer<void>();
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(delayedStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(
            const ImageFileService(ApiConfig()),
          ),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      addTearDown(container.dispose);
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      addTearDown(sub.close);

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      await controller.capture();

      final firstSubmission = controller.submit();
      await pumpEventQueue();
      expect(delayedStore.retainCalls, 1);

      // Retake while first history copy is still pending.
      final retaking = controller.startCamera();
      await pumpEventQueue();
      expect(cam1.existsSync(), isTrue);

      delayedStore.gate!.complete();
      delayedStore.gate = null;
      await Future.wait([firstSubmission, retaking]);

      expect(cam1.existsSync(), isFalse);
      expect(container.read(analysisHistoryProvider), isEmpty);

      // Second capture & analysis completes normally and persists.
      await controller.capture();
      await controller.submit();
      await controller.discard();

      final history = container.read(analysisHistoryProvider);
      expect(history, hasLength(1));
      expect(cam2.existsSync(), isFalse);
      expect(File(history.single.imagePath!).existsSync(), isTrue);
    });

    test('controller disposal during delayed save waits before deleting source and prevents commit', () async {
      final cam = createSampleImageFile(name: 'delayed_dispose.jpg');
      final camera = _RealTempCameraGateway([cam.path]);
      final delayedStore = _DelayedCopyImageStore(imageStore)
        ..gate = Completer<void>();
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(delayedStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(
            const ImageFileService(ApiConfig()),
          ),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      await controller.capture();

      final submission = controller.submit();
      await pumpEventQueue();
      expect(delayedStore.retainCalls, 1);

      sub.close();
      container.dispose();
      await pumpEventQueue();
      // Source file must remain intact until pending copy finishes.
      expect(cam.existsSync(), isTrue);

      delayedStore.gate!.complete();
      await submission;
      await pumpEventQueue();

      expect(cam.existsSync(), isFalse);
      if (historyDir.existsSync()) {
        expect(historyDir.listSync().whereType<File>(), isEmpty);
      }

      // Fresh container reading the same prefs confirms no entry was committed.
      final verifyContainer = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
        ],
      );
      addTearDown(verifyContainer.dispose);
      expect(verifyContainer.read(analysisHistoryProvider), isEmpty);
    });

    test('cancellation while SharedPreferences.setString is suspended keeps committed provider state synced', () async {
      final cam = createSampleImageFile(name: 'cancel_during_setstring.jpg');
      final camera = _RealTempCameraGateway([cam.path]);
      final faultyPrefs = _FaultySharedPreferences(prefs)
        ..setStringGate = Completer<void>();
      final repo = _RecordingRepository(parse(successJson()));

      final container = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(faultyPrefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
          cameraGatewayProvider.overrideWithValue(camera),
          imageFileServiceProvider.overrideWithValue(
            const ImageFileService(ApiConfig()),
          ),
          analysisRepositoryProvider.overrideWithValue(repo),
        ],
      );
      addTearDown(container.dispose);
      final sub = container.listen(imageAcquisitionProvider, (_, _) {});
      addTearDown(sub.close);

      final controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      await controller.capture();

      final submission = controller.submit();
      for (var i = 0; i < 50 && faultyPrefs.setStringCalls == 0; i++) {
        await pumpEventQueue();
      }
      expect(faultyPrefs.setStringCalls, 1);

      // Cancel while prefs.setString is already in flight.
      controller.cancelSubmission();
      expect(controller.state.runtimeType.toString(), 'ImageReady');

      faultyPrefs.setStringGate!.complete();
      await submission;

      // Controller stays at ImageReady (does not jump to AnalysisComplete).
      expect(controller.state.runtimeType.toString(), 'ImageReady');

      // Committed entry must be reflected in both SharedPreferences and provider state.
      final stateEntries = container.read(analysisHistoryProvider);
      expect(stateEntries, hasLength(1));
      expect(File(stateEntries.single.imagePath!).existsSync(), isTrue);

      final reloadContainer = ProviderContainer(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          historyImageStoreProvider.overrideWithValue(imageStore),
        ],
      );
      addTearDown(reloadContainer.dispose);
      expect(
        reloadContainer.read(analysisHistoryProvider),
        equals(stateEntries),
      );
    });
  });
}
