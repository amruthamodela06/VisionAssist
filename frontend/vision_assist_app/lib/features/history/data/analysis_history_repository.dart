import 'dart:async';
import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../domain/analysis_history_entry.dart';
import 'history_image_store.dart';

/// Persistence boundary for bounded local single-shot analysis history.
abstract interface class AnalysisHistoryRepository {
  static const int defaultMaxEntries = 20;

  /// Synchronously reads saved entries (newest first), skipping corrupted items.
  List<AnalysisHistoryEntry> loadSync();

  /// Copies any referenced image into persistent history storage, prepends the
  /// updated entry, evicts oldest items beyond retention capacity (deleting
  /// their unreferenced history-owned images), and saves.
  ///
  /// When [shouldCommit] is provided and returns `false` before persistence
  /// commits, any newly copied image is cleaned up and no entry is written.
  Future<List<AnalysisHistoryEntry>> saveEntry(
    AnalysisHistoryEntry entry, {
    String? sourceMimeType,
    String? sourceFileName,
    bool Function()? shouldCommit,
  });

  /// Removes the entry with [id], cleans up its unreferenced history-owned
  /// image, and persists the updated list.
  Future<List<AnalysisHistoryEntry>> deleteEntry(String id);

  /// Removes all saved analysis history entries and all history-owned images.
  Future<List<AnalysisHistoryEntry>> clearAll();
}

/// [AnalysisHistoryRepository] backed by bounded JSON storage in `shared_preferences`.
///
/// Falls back to a bounded in-memory list when [prefs] is `null` (e.g. in
/// widget tests that do not configure platform preferences).
class SharedPreferencesAnalysisHistoryRepository
    implements AnalysisHistoryRepository {
  SharedPreferencesAnalysisHistoryRepository({
    this._prefs,
    HistoryImageStore? imageStore,
    this.maxEntries = AnalysisHistoryRepository.defaultMaxEntries,
  }) : assert(maxEntries > 0, 'maxEntries must be positive'),
       _imageStore = imageStore ?? LocalHistoryImageStore();

  static const String storageKey = 'history.entries_v1';

  final SharedPreferences? _prefs;
  final HistoryImageStore _imageStore;
  final int maxEntries;
  List<AnalysisHistoryEntry> _inMemoryFallback = const <AnalysisHistoryEntry>[];
  Future<void> _writeQueue = Future<void>.value();

  @override
  List<AnalysisHistoryEntry> loadSync() {
    final prefs = _prefs;
    if (prefs == null) {
      return _inMemoryFallback;
    }
    return _decodeEntries(prefs.getString(storageKey));
  }

  @override
  Future<List<AnalysisHistoryEntry>> saveEntry(
    AnalysisHistoryEntry entry, {
    String? sourceMimeType,
    String? sourceFileName,
    bool Function()? shouldCommit,
  }) {
    return _enqueue(() async {
      final current = loadSync();
      if (shouldCommit != null && !shouldCommit()) {
        return List<AnalysisHistoryEntry>.unmodifiable(current);
      }

      AnalysisHistoryEntry? replaced;
      for (final existing in current) {
        if (existing.id == entry.id) {
          replaced = existing;
          break;
        }
      }

      String? retainedPath;
      final rawSourcePath = entry.imagePath?.trim();
      if (rawSourcePath != null && rawSourcePath.isNotEmpty) {
        retainedPath = await _imageStore.retainImage(
          sourcePath: rawSourcePath,
          entryId: entry.id,
          mimeType: sourceMimeType,
          fileName: sourceFileName ?? rawSourcePath,
        );
      }

      if (shouldCommit != null && !shouldCommit()) {
        if (retainedPath != null) {
          await _imageStore.deleteIfOwned(
            retainedPath,
            referencedPaths: current.map((e) => e.imagePath),
          );
        }
        return List<AnalysisHistoryEntry>.unmodifiable(current);
      }

      final entryToSave = retainedPath == null
          ? entry.copyWith(clearImagePath: true)
          : entry.copyWith(imagePath: retainedPath);

      final updated = <AnalysisHistoryEntry>[
        entryToSave,
        for (final existing in current)
          if (existing.id != entryToSave.id) existing,
      ];
      final bounded = updated.length > maxEntries
          ? updated.sublist(0, maxEntries)
          : updated;
      final evicted = updated.length > maxEntries
          ? updated.sublist(maxEntries)
          : const <AnalysisHistoryEntry>[];

      try {
        await _persist(bounded);
      } catch (_) {
        if (retainedPath != null) {
          await _imageStore.deleteIfOwned(
            retainedPath,
            referencedPaths: current.map((e) => e.imagePath),
          );
        }
        rethrow;
      }

      final retainedRefs = <String?>[for (final e in bounded) e.imagePath];
      if (replaced != null && replaced.imagePath != retainedPath) {
        await _imageStore.deleteIfOwned(
          replaced.imagePath,
          referencedPaths: retainedRefs,
        );
      }
      for (final evictedEntry in evicted) {
        await _imageStore.deleteIfOwned(
          evictedEntry.imagePath,
          referencedPaths: retainedRefs,
        );
      }

      return List<AnalysisHistoryEntry>.unmodifiable(bounded);
    });
  }

  @override
  Future<List<AnalysisHistoryEntry>> deleteEntry(String id) {
    return _enqueue(() async {
      final current = loadSync();
      final removed = <AnalysisHistoryEntry>[];
      final updated = <AnalysisHistoryEntry>[];
      for (final entry in current) {
        if (entry.id == id) {
          removed.add(entry);
        } else {
          updated.add(entry);
        }
      }
      await _persist(updated);

      final remainingRefs = <String?>[for (final e in updated) e.imagePath];
      for (final entry in removed) {
        await _imageStore.deleteIfOwned(
          entry.imagePath,
          referencedPaths: remainingRefs,
        );
      }
      return List<AnalysisHistoryEntry>.unmodifiable(updated);
    });
  }

  @override
  Future<List<AnalysisHistoryEntry>> clearAll() {
    return _enqueue(() async {
      final prefs = _prefs;
      if (prefs == null) {
        _inMemoryFallback = const <AnalysisHistoryEntry>[];
      } else {
        final removed = await prefs.remove(storageKey);
        if (!removed) {
          throw PlatformException(
            code: 'persistence_failed',
            message: 'Could not clear analysis history.',
          );
        }
      }
      await _imageStore.clearAll();
      return const <AnalysisHistoryEntry>[];
    });
  }

  Future<T> _enqueue<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    _writeQueue = _writeQueue.catchError((_) {}).then((_) async {
      try {
        completer.complete(await action());
      } catch (error, stackTrace) {
        completer.completeError(error, stackTrace);
      }
    });
    return completer.future;
  }

  List<AnalysisHistoryEntry> _decodeEntries(String? raw) {
    if (raw == null || raw.trim().isEmpty) {
      return const <AnalysisHistoryEntry>[];
    }
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! List<Object?>) {
        return const <AnalysisHistoryEntry>[];
      }
      final entries = <AnalysisHistoryEntry>[];
      for (final item in decoded) {
        if (item is! Map<String, dynamic>) continue;
        try {
          entries.add(AnalysisHistoryEntry.fromJson(item));
        } catch (_) {
          // Skip corrupted record instead of discarding valid history.
        }
      }
      final bounded = entries.length > maxEntries
          ? entries.sublist(0, maxEntries)
          : entries;
      return List<AnalysisHistoryEntry>.unmodifiable(bounded);
    } catch (_) {
      return const <AnalysisHistoryEntry>[];
    }
  }

  Future<void> _persist(List<AnalysisHistoryEntry> entries) async {
    final prefs = _prefs;
    if (prefs == null) {
      _inMemoryFallback = List<AnalysisHistoryEntry>.unmodifiable(entries);
      return;
    }
    final payload = jsonEncode([for (final entry in entries) entry.toJson()]);
    final saved = await prefs.setString(storageKey, payload);
    if (!saved) {
      throw PlatformException(
        code: 'persistence_failed',
        message: 'Could not persist analysis history.',
      );
    }
  }
}
