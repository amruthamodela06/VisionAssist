import 'dart:developer' as developer;
import 'dart:io';

import 'package:flutter/services.dart';

/// Persistence boundary for history-owned local image copies.
abstract interface class HistoryImageStore {
  /// Copies [sourcePath] into the app-owned history directory for [entryId]
  /// and returns the persistent destination path, or `null` when [sourcePath]
  /// is missing, invalid, or copying fails.
  Future<String?> retainImage({
    required String sourcePath,
    required String entryId,
    String? mimeType,
    String? fileName,
  });

  /// Deletes [imagePath] only if it resides inside the history-owned directory
  /// and is not still referenced by any path in [referencedPaths].
  Future<void> deleteIfOwned(
    String? imagePath, {
    Iterable<String?> referencedPaths = const <String?>[],
  });

  /// Removes all files inside the history-owned directory.
  Future<void> clearAll();
}

/// Resolves the root directory used to store persistent history image copies.
typedef HistoryDirectoryResolver = Future<Directory> Function();

/// [HistoryImageStore] backed by a dedicated app-owned local directory.
class LocalHistoryImageStore implements HistoryImageStore {
  LocalHistoryImageStore({
    HistoryDirectoryResolver? directoryResolver,
    bool Function()? isAndroid,
  }) : _customDirectoryResolver = directoryResolver,
       _isAndroid = isAndroid ?? (() => Platform.isAndroid);

  static const MethodChannel _storageChannel = MethodChannel(
    'com.visionassist.vision_assist_app/storage',
  );
  static const String directoryName = 'history_images';
  static const String _logName = 'visionassist.history';
  static const int _maxBaseNameLength = 96;

  final HistoryDirectoryResolver? _customDirectoryResolver;
  final bool Function() _isAndroid;
  Directory? _cachedDirectory;

  @override
  Future<String?> retainImage({
    required String sourcePath,
    required String entryId,
    String? mimeType,
    String? fileName,
  }) async {
    final trimmedSource = sourcePath.trim();
    if (trimmedSource.isEmpty) {
      return null;
    }

    // Check synchronously first so missing fake paths in widget tests fail fast
    // without blocking FakeAsync on IO-thread existence probes.
    final FileSystemEntityType sourceType;
    try {
      sourceType = FileSystemEntity.typeSync(trimmedSource, followLinks: true);
    } on FileSystemException {
      return null;
    }
    if (sourceType != FileSystemEntityType.file) {
      return null;
    }

    final sourceFile = File(trimmedSource);
    final int sourceLength;
    try {
      sourceLength = sourceFile.lengthSync();
    } on FileSystemException {
      return null;
    }
    if (sourceLength <= 0) {
      return null;
    }

    final Directory? historyDir;
    try {
      historyDir = await _resolveDirectory();
      if (historyDir == null) {
        return null;
      }
      if (!await historyDir.exists()) {
        await historyDir.create(recursive: true);
      }
    } on FileSystemException {
      return null;
    }

    if (await _isWithinDirectory(trimmedSource, historyDir)) {
      final sourceLinkType = FileSystemEntity.typeSync(
        trimmedSource,
        followLinks: false,
      );
      if (sourceLinkType == FileSystemEntityType.file) {
        return _canonicalizeOwnedFilePath(trimmedSource, historyDir);
      }
    }

    final extension = _resolveExtension(
      mimeType: mimeType,
      fileName: fileName,
      sourcePath: trimmedSource,
    );
    final baseName = _sanitizeId(entryId);
    final destPath = _allocateDestinationPath(
      historyDir: historyDir,
      baseName: baseName,
      extension: extension,
    );

    try {
      final copied = await sourceFile.copy(destPath);
      if (!await copied.exists() || await copied.length() <= 0) {
        await _deleteQuietly(copied);
        return null;
      }
      return copied.path;
    } on FileSystemException {
      await _deleteQuietly(File(destPath));
      return null;
    } catch (_) {
      await _deleteQuietly(File(destPath));
      return null;
    }
  }

  @override
  Future<void> deleteIfOwned(
    String? imagePath, {
    Iterable<String?> referencedPaths = const <String?>[],
  }) async {
    final trimmed = imagePath?.trim();
    if (trimmed == null || trimmed.isEmpty) {
      return;
    }

    final Directory? historyDir;
    try {
      historyDir = await _resolveDirectory();
    } on FileSystemException {
      return;
    }
    if (historyDir == null) {
      return;
    }

    if (!await _isWithinDirectory(trimmed, historyDir)) {
      return;
    }

    final targetKey = _comparisonKey(trimmed);
    for (final reference in referencedPaths) {
      final trimmedRef = reference?.trim();
      if (trimmedRef == null || trimmedRef.isEmpty) continue;
      if (_comparisonKey(trimmedRef) == targetKey) {
        return;
      }
    }

    try {
      final type = FileSystemEntity.typeSync(trimmed, followLinks: false);
      if (type == FileSystemEntityType.directory) {
        return;
      }
      final file = File(trimmed);
      if (await file.exists()) {
        await file.delete();
      }
    } on FileSystemException {
      // Best-effort cleanup; ignore locked or already-removed files.
    }
  }

  @override
  Future<void> clearAll() async {
    final Directory? historyDir;
    try {
      historyDir = await _resolveDirectory();
      if (historyDir == null || !await historyDir.exists()) {
        return;
      }
      final entities = await historyDir.list(followLinks: false).toList();
      for (final entity in entities) {
        if (entity is File) {
          await _deleteQuietly(entity);
        }
      }
    } on FileSystemException {
      // Best-effort cleanup; ignore directory read/delete errors.
    }
  }

  Future<Directory?> _resolveDirectory() async {
    final cached = _cachedDirectory;
    if (cached != null) {
      return cached;
    }

    final customResolver = _customDirectoryResolver;
    if (customResolver != null) {
      final resolved = await customResolver();
      _cachedDirectory = resolved;
      return resolved;
    }

    if (_isAndroid()) {
      try {
        final filesDir = await _storageChannel.invokeMethod<String>(
          'getApplicationFilesDir',
        );
        if (filesDir != null && filesDir.trim().isNotEmpty) {
          final resolved = Directory(
            '${filesDir.trim()}${Platform.pathSeparator}$directoryName',
          );
          _cachedDirectory = resolved;
          return resolved;
        }
        developer.log(
          'Android filesDir returned empty; skipping durable history image storage.',
          name: _logName,
        );
      } on MissingPluginException catch (exc) {
        developer.log(
          'Android storage channel unavailable; skipping durable history image storage.',
          name: _logName,
          error: exc,
        );
      } on PlatformException catch (exc) {
        developer.log(
          'Android filesDir lookup failed; skipping durable history image storage.',
          name: _logName,
          error: exc,
        );
      }
      // Do not cache a temporary fallback on Android when MethodChannel fails.
      return null;
    }

    final fallback = Directory(
      '${Directory.systemTemp.path}${Platform.pathSeparator}vision_assist_$directoryName',
    );
    _cachedDirectory = fallback;
    return fallback;
  }

  static Future<bool> _isWithinDirectory(
    String candidatePath,
    Directory ownerDir,
  ) async {
    try {
      final normalizedCandidate = _normalizePath(candidatePath);
      final candidateParent = File(normalizedCandidate).parent;
      final ownerCanonical = await _canonicalizeDirectory(ownerDir);
      final parentCanonical = await _canonicalizeDirectory(candidateParent);
      return parentCanonical == ownerCanonical;
    } on FileSystemException {
      return false;
    }
  }

  static Future<String> _canonicalizeDirectory(Directory dir) async {
    final normalized = _normalizePath(dir.path);
    try {
      if (await dir.exists()) {
        return _normalizePath(await dir.resolveSymbolicLinks());
      }
    } on FileSystemException {
      // Fall back to normalized path when symlink resolution fails.
    }
    return normalized;
  }

  static Future<String> _canonicalizeOwnedFilePath(
    String path,
    Directory ownerDir,
  ) async {
    final fileName = File(_normalizePath(path)).uri.pathSegments.last;
    try {
      if (await ownerDir.exists()) {
        final canonicalDir = await ownerDir.resolveSymbolicLinks();
        return '$canonicalDir${Platform.pathSeparator}$fileName';
      }
    } on FileSystemException {
      // Fall back to ownerDir path.
    }
    return '${ownerDir.path}${Platform.pathSeparator}$fileName';
  }

  static String _comparisonKey(String path) {
    final normalized = _normalizePath(path);
    try {
      final file = File(normalized);
      final parent = file.parent;
      if (parent.existsSync()) {
        final canonicalParent = _normalizePath(
          parent.resolveSymbolicLinksSync(),
        );
        final name = file.uri.pathSegments.last;
        final joined = '$canonicalParent${Platform.pathSeparator}$name';
        return Platform.isWindows ? joined.toLowerCase() : joined;
      }
    } on FileSystemException {
      // Fall back to normalized path.
    }
    return normalized;
  }

  static String _normalizePath(String rawPath) {
    var normalized = File(rawPath).absolute.uri.normalizePath().toFilePath();
    while (normalized.length > 1 &&
        (normalized.endsWith('/') || normalized.endsWith('\\'))) {
      if (Platform.isWindows &&
          normalized.length == 3 &&
          normalized[1] == ':') {
        break;
      }
      normalized = normalized.substring(0, normalized.length - 1);
    }
    return Platform.isWindows ? normalized.toLowerCase() : normalized;
  }

  static String _allocateDestinationPath({
    required Directory historyDir,
    required String baseName,
    required String extension,
  }) {
    var candidate =
        '${historyDir.path}${Platform.pathSeparator}$baseName.$extension';
    var suffix = 1;
    while (File(candidate).existsSync()) {
      candidate =
          '${historyDir.path}${Platform.pathSeparator}${baseName}_$suffix.$extension';
      suffix++;
    }
    return candidate;
  }

  static String _sanitizeId(String entryId) {
    final cleaned = entryId.trim().replaceAll(RegExp(r'[^A-Za-z0-9_-]'), '_');
    if (cleaned.isEmpty) {
      return 'entry';
    }
    if (cleaned.length <= _maxBaseNameLength) {
      return cleaned;
    }
    final hash = cleaned.hashCode.toUnsigned(32).toRadixString(16);
    final prefix = cleaned.substring(0, _maxBaseNameLength - hash.length - 1);
    return '${prefix}_$hash';
  }

  static String _resolveExtension({
    String? mimeType,
    String? fileName,
    required String sourcePath,
  }) {
    final mime = mimeType?.split(';').first.trim().toLowerCase();
    switch (mime) {
      case 'image/jpeg' || 'image/jpg':
        return 'jpg';
      case 'image/png':
        return 'png';
      case 'image/webp':
        return 'webp';
    }
    for (final candidate in <String?>[fileName, sourcePath]) {
      final lower = candidate?.trim().toLowerCase() ?? '';
      if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'jpg';
      if (lower.endsWith('.png')) return 'png';
      if (lower.endsWith('.webp')) return 'webp';
    }
    return 'jpg';
  }

  static Future<void> _deleteQuietly(File file) async {
    try {
      if (await file.exists()) {
        await file.delete();
      }
    } on FileSystemException {
      // Best-effort cleanup.
    }
  }
}
