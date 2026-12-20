import 'dart:async';

import 'package:flutter/widgets.dart';

import 'camera_gateway.dart';

/// Why a camera screen released the camera while it is still open.
///
/// A screen may be suspended for several reasons at once; the camera is
/// reopened only when none remain.
enum CameraSuspendReason {
  /// The app moved to the background.
  background,

  /// Another page route covers the camera screen.
  covered,
}

/// Grants the device camera to one owner at a time, app-wide.
///
/// Camera screens (single-shot capture and live assistance) each manage their
/// own camera session. Without coordination, a new screen could open the
/// camera while the previous screen still held it, for example when the user
/// pressed Back on one camera screen and opened the other before the previous
/// route finished closing, or when one camera route was pushed over another.
///
/// The coordinator therefore:
///
/// * starts every release immediately, and runs opens one at a time, each
///   only after all releases in progress have finished, so the camera is
///   never opened while another session is still closing, and
/// * before opening, releases the session held by a different owner and
///   notifies that owner through its `onPreempted` callback.
class CameraAccessCoordinator {
  CameraAccessCoordinator(this._gateway);

  final CameraGateway _gateway;

  /// Completes when the latest queued open has finished.
  Future<void> _openTail = Future<void>.value();
  final Set<Future<void>> _pendingReleases = <Future<void>>{};
  _CameraLease? _active;

  /// Owner of the currently open session, if any.
  @visibleForTesting
  Object? get activeOwner => _active?.owner;

  /// Opens the camera for [owner].
  ///
  /// Any session still open, by this or another owner, is released first.
  /// When it belonged to another owner, that owner's [onPreempted] callback
  /// runs after its session is released.
  ///
  /// Throws a [CameraGatewayException] when the camera cannot be opened.
  Future<CameraSession> open({
    required Object owner,
    CameraQuality quality = CameraQuality.high,
    VoidCallback? onPreempted,
  }) {
    final result = _openTail.then((_) async {
      final previous = _active;
      if (previous != null) {
        await _release(previous);
        if (!identical(previous.owner, owner)) {
          previous.onPreempted?.call();
        }
      }
      await _waitForPendingReleases();

      final session = await _gateway.open(quality: quality);
      final lease = _CameraLease(this, owner, session, onPreempted);
      _active = lease;
      return lease;
    });
    _openTail = result.then<void>((_) {}, onError: (Object _) {});
    return result;
  }

  /// Starts releasing [lease] right away; repeated calls share one release.
  Future<void> _release(_CameraLease lease) {
    if (identical(_active, lease)) {
      _active = null;
    }
    if (lease.isReleased) {
      return lease.released;
    }
    lease.isReleased = true;
    final release = _disposeSession(lease);
    _pendingReleases.add(release);
    unawaited(release.whenComplete(() => _pendingReleases.remove(release)));
    return release;
  }

  Future<void> _disposeSession(_CameraLease lease) async {
    try {
      await lease.session.dispose();
    } catch (_) {
      // A camera that fails to close cannot be recovered here; the next open
      // reports its own error if the hardware is still unavailable.
    } finally {
      lease.markReleased();
    }
  }

  Future<void> _waitForPendingReleases() async {
    while (_pendingReleases.isNotEmpty) {
      await Future.wait(_pendingReleases.toList());
    }
  }
}

/// A session handed out by [CameraAccessCoordinator]; disposing it releases
/// the camera through the coordinator.
class _CameraLease implements CameraSession {
  _CameraLease(this._coordinator, this.owner, this.session, this.onPreempted);

  final CameraAccessCoordinator _coordinator;
  final Object owner;
  final CameraSession session;
  final VoidCallback? onPreempted;
  final Completer<void> _released = Completer<void>();

  bool isReleased = false;

  Future<void> get released => _released.future;

  void markReleased() {
    if (!_released.isCompleted) _released.complete();
  }

  @override
  Widget buildPreview() => session.buildPreview();

  @override
  Future<String> capture() {
    if (isReleased) {
      throw const CameraGatewayException(
        'The camera was closed. Please try again.',
      );
    }
    return session.capture();
  }

  @override
  Future<void> dispose() => _coordinator._release(this);
}
