import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_access_coordinator.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_controller.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_state.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_controller.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_camera_state.dart';

import 'fakes.dart';

const _covered = CameraSuspendReason.covered;
const _background = CameraSuspendReason.background;

void main() {
  late FakeCameraGateway camera;
  late ProviderContainer container;

  int openSessions() =>
      camera.sessions.where((s) => s.disposeCount == 0).length;

  /// Opens the camera for an unrelated owner, as another screen would.
  Future<void> openElsewhere() async {
    final session = await container
        .read(cameraAccessCoordinatorProvider)
        .open(owner: Object());
    addTearDown(session.dispose);
  }

  setUp(() {
    camera = FakeCameraGateway();
    container = ProviderContainer(
      overrides: [
        cameraGatewayProvider.overrideWithValue(camera),
        imageFileServiceProvider.overrideWithValue(FakeImageFileService()),
      ],
    );
    addTearDown(container.dispose);
  });

  group('ImageAcquisitionController', () {
    late ImageAcquisitionController controller;

    ImageAcquisitionState state() => container.read(imageAcquisitionProvider);

    setUp(() async {
      container.listen(imageAcquisitionProvider, (_, _) {});
      controller = container.read(imageAcquisitionProvider.notifier);
      await controller.startCamera();
      expect(state(), isA<CameraReady>());
    });

    test('reopens only after every suspend reason has ended', () async {
      await controller.suspend(reason: _covered);
      expect(openSessions(), 0);

      await controller.suspend(reason: _background);
      await controller.resume(reason: _background);
      // Still covered by another page.
      expect(openSessions(), 0);
      expect(state(), isNot(isA<CameraReady>()));

      await controller.resume(reason: _covered);
      expect(openSessions(), 1);
      expect(state(), isA<CameraReady>());
    });

    test('ending a reason that was never active is ignored', () async {
      await controller.suspend(reason: _background);
      await controller.resume(reason: _covered);

      expect(openSessions(), 0);
      expect(camera.sessions, hasLength(1));
    });

    test('reports a preempted camera and opens it again on retry', () async {
      await openElsewhere();

      expect(
        state(),
        isA<AcquisitionFailure>().having(
          (s) => s.title,
          'title',
          'Camera in use',
        ),
      );

      await controller.startCamera();
      expect(state(), isA<CameraReady>());
      expect(openSessions(), 1);
    });

    test('reopens a camera preempted while covered once uncovered', () async {
      await controller.suspend(reason: _covered);
      await controller.resume(reason: _covered);
      await openElsewhere();
      expect(state(), isA<AcquisitionFailure>());

      await controller.suspend(reason: _covered);
      await controller.resume(reason: _covered);

      expect(state(), isA<CameraReady>());
      expect(openSessions(), 1);
    });
  });

  group('LiveCameraController', () {
    late LiveCameraController controller;

    LiveCameraState state() => container.read(liveCameraProvider);

    setUp(() async {
      container.listen(liveCameraProvider, (_, _) {});
      controller = container.read(liveCameraProvider.notifier);
      await controller.start();
      expect(state(), isA<LiveCameraReady>());
    });

    test('restarts only after every suspend reason has ended', () async {
      await controller.suspend(reason: _covered);
      expect(openSessions(), 0);

      await controller.suspend(reason: _background);
      await controller.resume(reason: _background);
      expect(openSessions(), 0);
      expect(state(), isNot(isA<LiveCameraReady>()));

      await controller.resume(reason: _covered);
      expect(openSessions(), 1);
      expect(state(), isA<LiveCameraReady>());
    });

    test('reports a preempted camera and restarts it on retry', () async {
      await openElsewhere();

      expect(
        state(),
        isA<LiveCameraError>().having((s) => s.title, 'title', 'Camera in use'),
      );
      expect(controller.activeSession, isNull);

      await controller.start();
      expect(state(), isA<LiveCameraReady>());
      expect(openSessions(), 1);
    });

    test('does not restart a preempted camera after Stop', () async {
      await openElsewhere();
      await controller.stop();

      await controller.suspend(reason: _background);
      await controller.resume(reason: _background);

      expect(state(), isA<LiveCameraStopped>());
    });
  });
}
