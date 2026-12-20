import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_state.dart';

import '../image_acquisition/fakes.dart';

class _ControllableSession extends FakeCameraSession {
  Completer<void>? disposeGate;

  @override
  Future<void> dispose() async {
    final gate = disposeGate;
    if (gate != null) {
      await gate.future;
    }
    disposeCount++;
  }
}

class _DelayedPermissionCameraGateway extends FakeCameraGateway {
  Completer<CameraAccess>? accessGate;
  Completer<void>? nextDisposeGate;
  int requestAccessCalls = 0;

  @override
  Future<CameraAccess> requestAccess() async {
    requestAccessCalls++;
    final gate = accessGate;
    if (gate != null) {
      return gate.future;
    }
    return super.requestAccess();
  }

  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async {
    lastOpenedQuality = quality;
    await openGate?.future;
    final error = openError;
    if (error != null) throw error;
    final session = _ControllableSession()..disposeGate = nextDisposeGate;
    nextDisposeGate = null;
    sessions.add(session);
    return session;
  }
}

void main() {
  late _DelayedPermissionCameraGateway camera;
  late ProviderContainer container;
  late LiveCameraController controller;

  ProviderContainer createContainer() {
    final c = ProviderContainer(
      overrides: [cameraGatewayProvider.overrideWithValue(camera)],
    );
    c.listen(liveCameraProvider, (_, _) {});
    return c;
  }

  setUp(() {
    camera = _DelayedPermissionCameraGateway();
    container = createContainer();
    addTearDown(container.dispose);
    controller = container.read(liveCameraProvider.notifier);
  });

  LiveCameraState state() => container.read(liveCameraProvider);

  test('starts live preview when camera permission is granted', () async {
    await controller.start();

    expect(state(), isA<LiveCameraReady>());
    expect(controller.activeSession, isNotNull);
    expect(camera.sessions, hasLength(1));
  });

  for (final access in [CameraAccess.denied, CameraAccess.blocked]) {
    test('reports ${access.name} permission without opening camera', () async {
      camera.access = access;

      await controller.start();

      final error = state() as LiveCameraError;
      expect(error.access, access);
      expect(error.isPermissionIssue, isTrue);
      expect(controller.activeSession, isNull);
      expect(camera.sessions, isEmpty);
    });
  }

  test(
    'reports CameraGatewayException and unexpected hardware failures',
    () async {
      camera.openError = const CameraGatewayException('Camera in use.');
      await controller.start();
      var error = state() as LiveCameraError;
      expect(error.message, 'Camera in use.');
      expect(error.isPermissionIssue, isFalse);

      camera.openError = StateError('Native driver failure');
      await controller.start();
      error = state() as LiveCameraError;
      expect(error.message, 'The live camera could not be started. Try again.');
      expect(controller.activeSession, isNull);
    },
  );

  test(
    'releases camera on dispose and initializes cleanly when reopened',
    () async {
      await controller.start();
      expect(camera.sessions, hasLength(1));
      expect(camera.sessions.single.disposeCount, 0);

      container.dispose();
      expect(camera.sessions.single.disposeCount, 1);

      final reopened = createContainer();
      addTearDown(reopened.dispose);
      await reopened.read(liveCameraProvider.notifier).start();
      expect(reopened.read(liveCameraProvider), isA<LiveCameraReady>());
      expect(camera.sessions, hasLength(2));
      expect(camera.sessions.last.disposeCount, 0);
    },
  );

  test('releases camera on suspend and reopens on resume', () async {
    await controller.start();
    expect(camera.sessions.single.disposeCount, 0);

    await controller.suspend();
    expect(camera.sessions.single.disposeCount, 1);
    expect(controller.activeSession, isNull);
    expect(state(), isA<LiveCameraLoading>());

    await controller.resume();
    expect(state(), isA<LiveCameraReady>());
    expect(camera.sessions, hasLength(2));
  });

  test(
    'disposes late session if suspended while camera open is in flight',
    () async {
      camera.openGate = Completer<void>();
      final startFuture = controller.start();
      await Future<void>.delayed(Duration.zero);

      await controller.suspend();
      camera.openGate!.complete();
      await startFuture;

      expect(camera.sessions, hasLength(1));
      expect(camera.sessions.single.disposeCount, 1);
      expect(controller.activeSession, isNull);
    },
  );

  test(
    'does not double-prompt permission when paused by permission dialog',
    () async {
      camera.accessGate = Completer<CameraAccess>();
      final startFuture = controller.start();
      await Future<void>.delayed(Duration.zero);

      await controller.suspend();
      await controller.resume();
      camera.accessGate!.complete(CameraAccess.denied);
      await startFuture;

      expect(camera.requestAccessCalls, 1);
      expect((state() as LiveCameraError).access, CameraAccess.denied);
      expect(camera.sessions, isEmpty);
    },
  );

  test(
    'restarts automatically on resume if permission was granted in settings',
    () async {
      camera.access = CameraAccess.blocked;
      await controller.start();
      expect((state() as LiveCameraError).access, CameraAccess.blocked);

      await controller.openSettings();
      expect(camera.settingsOpened, 1);

      await controller.suspend();
      camera.access = CameraAccess.granted;
      await controller.resume();

      expect(state(), isA<LiveCameraReady>());
      expect(camera.sessions, hasLength(1));
    },
  );

  test('opens camera using configured liveBalanced quality preset', () async {
    await controller.start();

    expect(state(), isA<LiveCameraReady>());
    expect(camera.lastOpenedQuality, CameraQuality.liveBalanced);
  });

  test(
    'stop releases active camera session and enters LiveCameraStopped',
    () async {
      await controller.start();
      expect(camera.sessions.single.disposeCount, 0);

      await controller.stop();

      expect(state(), isA<LiveCameraStopped>());
      expect(controller.activeSession, isNull);
      expect(camera.sessions.single.disposeCount, 1);

      await controller.start();
      expect(state(), isA<LiveCameraReady>());
      expect(camera.sessions, hasLength(2));
    },
  );

  group('BUG-008 suspend during start async gaps', () {
    test('defers camera open cleanly when suspended during delayed session.dispose()', () async {
      final disposeGate = Completer<void>();
      camera.nextDisposeGate = disposeGate;

      await controller.start();
      expect(camera.sessions, hasLength(1));
      expect(camera.requestAccessCalls, 1);

      // Restarting enters _releaseCamera() and awaits delayed dispose().
      final restartFuture = controller.start();
      await Future<void>.delayed(Duration.zero);

      await controller.suspend();
      disposeGate.complete();
      await restartFuture;

      // Must neither prompt nor open a new session while suspended.
      expect(camera.sessions, hasLength(1));
      expect(camera.sessions.single.disposeCount, 1);
      expect(camera.requestAccessCalls, 1);
      expect(controller.activeSession, isNull);
      expect(state(), isA<LiveCameraLoading>());

      await controller.resume();
      expect(state(), isA<LiveCameraReady>());
      expect(camera.sessions, hasLength(2));
    });

    test('opens only one session on quick suspend/resume bounce during delayed dispose()', () async {
      final disposeGate = Completer<void>();
      camera.nextDisposeGate = disposeGate;

      await controller.start();
      final restartFuture = controller.start();
      await Future<void>.delayed(Duration.zero);

      await controller.suspend();
      await controller.resume();
      disposeGate.complete();
      await restartFuture;

      expect(state(), isA<LiveCameraReady>());
      expect(camera.sessions, hasLength(2));
    });

    test('defers opening until resume if granted permission resolves while suspended', () async {
      camera.accessGate = Completer<CameraAccess>();

      final startFuture = controller.start();
      await Future<void>.delayed(Duration.zero);

      await controller.suspend();
      camera.accessGate!.complete(CameraAccess.granted);
      await startFuture;

      expect(camera.sessions, isEmpty);
      expect(controller.activeSession, isNull);

      camera.accessGate = null;
      await controller.resume();
      expect(state(), isA<LiveCameraReady>());
      expect(camera.sessions, hasLength(1));
    });
  });
}
