import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../shared/models/analyze_response.dart';
import '../../../shared/models/image_input.dart';
import '../../settings/providers/settings_providers.dart';
import '../data/analysis_history_repository.dart';
import '../data/history_image_store.dart';
import '../domain/analysis_history_entry.dart';

/// Provides persistent app-owned storage for analysis history image copies.
final historyImageStoreProvider = Provider<HistoryImageStore>((ref) {
  return LocalHistoryImageStore();
});

/// Provides bounded local storage for single-shot analysis history.
final analysisHistoryRepositoryProvider = Provider<AnalysisHistoryRepository>((
  ref,
) {
  return SharedPreferencesAnalysisHistoryRepository(
    prefs: ref.watch(sharedPreferencesProvider),
    imageStore: ref.watch(historyImageStoreProvider),
  );
});

/// Reactive list of saved single-shot analysis entries (most recent first).
final analysisHistoryProvider =
    NotifierProvider<AnalysisHistoryController, List<AnalysisHistoryEntry>>(
      AnalysisHistoryController.new,
    );

/// Coordinates recording, deleting, and clearing bounded local analysis history.
class AnalysisHistoryController extends Notifier<List<AnalysisHistoryEntry>> {
  late AnalysisHistoryRepository _repository;
  int _nextSequence = 0;
  int _latestMutation = 0;

  @override
  List<AnalysisHistoryEntry> build() {
    _repository = ref.watch(analysisHistoryRepositoryProvider);
    ++_latestMutation;
    return _repository.loadSync();
  }

  /// Saves a completed single-shot analysis unless its overall status is error.
  ///
  /// When [shouldCommit] is provided and returns `false` before persistence
  /// commits, no history entry is created.
  Future<void> recordAnalysis({
    required ImageInput image,
    required AnalyzeResponse response,
    DateTime? createdAt,
    bool Function()? shouldCommit,
  }) async {
    if (response.status == AnalyzeOverallStatus.error) {
      return;
    }
    if (shouldCommit != null && !shouldCommit()) {
      return;
    }

    final timestamp = (createdAt ?? DateTime.now()).toUtc();
    final id =
        '${timestamp.microsecondsSinceEpoch}-${_nextSequence++}-${response.requestId}';
    final entry = AnalysisHistoryEntry(
      id: id,
      createdAt: timestamp,
      source: image.source,
      imagePath: image.filePath,
      response: response,
    );

    return _applyMutation(
      () => _repository.saveEntry(
        entry,
        sourceMimeType: image.mimeType,
        sourceFileName: image.fileName,
        shouldCommit: shouldCommit,
      ),
    );
  }

  /// Deletes a single entry by [id], updating state only after persistence succeeds.
  Future<void> deleteEntry(String id) {
    return _applyMutation(() => _repository.deleteEntry(id));
  }

  /// Removes all saved history entries, updating state only after persistence succeeds.
  Future<void> clearAll() {
    return _applyMutation(_repository.clearAll);
  }

  Future<void> _applyMutation(
    Future<List<AnalysisHistoryEntry>> Function() operation,
  ) async {
    final mutation = ++_latestMutation;
    try {
      final persisted = await operation();
      if (ref.mounted && mutation == _latestMutation) {
        state = persisted;
      }
    } catch (_) {
      if (ref.mounted && mutation == _latestMutation) {
        state = _repository.loadSync();
      }
      rethrow;
    }
  }
}
