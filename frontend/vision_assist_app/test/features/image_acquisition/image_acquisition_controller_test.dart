import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/data/gallery_gateway.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_controller.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_state.dart';
import 'package:vision_assist_app/shared/models/analyze_response.dart';
import 'package:vision_assist_app/shared/models/image_input.dart';

import 'fakes.dart';

class _DelayedPermissionCameraGateway extends FakeCameraGateway {
  Completer<CameraAccess>? accessGate;
  int requestAccessCalls = 0;
  int hasAccessCalls = 0;
  int openCalls = 0;

  @override
  Future<bool> hasAccess() async {
    hasAccessCalls++;
    return super.hasAccess();
  }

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
    openCalls++;
    return super.open(quality: quality);
  }
}

void main() {
  late _DelayedPermissionCameraGateway camera;
  late FakeGalleryGateway gallery;
  late FakeImageFileService files;
  late FakeAnalysisRepository repository;
  late ProviderContainer container;
  late ImageAcquisitionController controller;

  setUp(() {
    camera = _DelayedPermissionCameraGateway();
    gallery = FakeGalleryGateway();
    files = FakeImageFileService();
    repository = FakeAnalysisRepository();
    container = ProviderContainer(
      overrides: [
        cameraGatewayProvider.overrideWithValue(camera),
        galleryGatewayProvider.overrideWithValue(gallery),
        imageFileServiceProvider.overrideWithValue(files),
        analysisRepositoryProvider.overrideWithValue(repository),
      ],
    );
    addTearDown(container.dispose);
    container.listen(imageAcquisitionProvider, (_, _) {});
    controller = container.read(imageAcquisitionProvider.notifier);
  });

  ImageAcquisitionState state() => container.read(imageAcquisitionProvider);

  group('camera', () {
    test('opens, captures a photo, and releases the camera', () async {
      await controller.start(ImageSourceType.camera);
      expect(state(), isA<CameraReady>());
      expect(camera.lastOpenedQuality, CameraQuality.high);

      await controller.capture();
      final ready = state() as ImageReady;
      expect(ready.image.source, ImageSourceType.camera);
      expect(camera.sessions.single.disposeCount, 1);
    });

    test('deletes raw capture when validation rejects captured file', () async {
      await controller.startCamera();
      files.error = const RequestValidationException(
        errorCode: 'empty_file',
        message: 'Empty photo.',
      );

      await controller.capture();

      expect(state(), isA<AcquisitionFailure>());
      expect(files.deletedPaths, ['/fake/photo.jpg']);
    });

    for (final access in [CameraAccess.denied, CameraAccess.blocked]) {
      test('reports ${access.name} access without opening', () async {
        camera.access = access;
        await controller.startCamera();

        expect((state() as AcquisitionFailure).access, access);
        expect(camera.sessions, isEmpty);
      });
    }

    test('reports initialization and capture failures', () async {
      camera.openError = const CameraGatewayException('Camera is busy.');
      await controller.startCamera();
      expect((state() as AcquisitionFailure).message, 'Camera is busy.');

      camera.openError = null;
      await controller.startCamera();
      camera.sessions.single.captureError = const CameraGatewayException(
        'Capture failed.',
      );
      await controller.capture();
      expect((state() as AcquisitionFailure).message, 'Capture failed.');
      expect(camera.sessions.single.disposeCount, 1);
    });

    test('retake deletes the previous photo and reopens the camera', () async {
      await controller.startCamera();
      await controller.capture();
      await controller.startCamera();

      expect(files.deletedPaths, ['/fake/photo.jpg']);
      expect(state(), isA<CameraReady>());
      expect(camera.sessions, hasLength(2));
    });

    test('releases the camera in the background and reopens it', () async {
      await controller.startCamera();
      await controller.suspend();
      expect(camera.sessions.single.disposeCount, 1);
      expect(state(), isA<AcquisitionLoading>());

      await controller.resume();
      expect(state(), isA<CameraReady>());
      expect(camera.sessions, hasLength(2));
    });

    test('opens after access is allowed in system settings', () async {
      camera.access = CameraAccess.blocked;
      await controller.startCamera();
      await controller.openSettings();
      expect(camera.settingsOpened, 1);

      await controller.suspend();
      camera.access = CameraAccess.granted;
      await controller.resume();
      expect(state(), isA<CameraReady>());
    });

    test('releases the camera when the screen closes', () async {
      await controller.startCamera();
      container.dispose();
      expect(camera.sessions.single.disposeCount, 1);
    });

    test('releases a camera that opens after the screen closes', () async {
      camera.openGate = Completer<void>();
      final opening = controller.startCamera();
      await pumpEventQueue();
      container.dispose();
      camera.openGate!.complete();
      await opening;

      expect(camera.sessions.single.disposeCount, 1);
    });
  });

  group('BUG-001 camera permission lifecycle regression', () {
    test('Test A: permission granted initializes one camera session without overlap', () async {
      camera.accessGate = Completer<CameraAccess>();

      final firstStart = controller.startCamera();
      await pumpEventQueue();
      // Overlapping startCamera while permission prompt is active is ignored.
      await controller.startCamera();

      camera.accessGate!.complete(CameraAccess.granted);
      await firstStart;

      expect(state(), isA<CameraReady>());
      expect(camera.requestAccessCalls, 1);
      expect(camera.openCalls, 1);
      expect(camera.sessions, hasLength(1));
    });

    test('Test B: permission denied during dialog pause does not re-prompt on resume', () async {
      camera
        ..access = CameraAccess.denied
        ..accessGate = Completer<CameraAccess>();

      final opening = controller.startCamera();
      await pumpEventQueue();

      // Simulate Android pausing for the system permission dialog.
      await controller.suspend();
      camera.accessGate!.complete(CameraAccess.denied);
      await opening;
      await controller.resume();

      final failure = state() as AcquisitionFailure;
      expect(failure.source, ImageSourceType.camera);
      expect(failure.access, CameraAccess.denied);
      expect(camera.requestAccessCalls, 1);
      expect(camera.openCalls, 0);
      expect(camera.sessions, isEmpty);
    });

    test(
      'Test B2: handles onResume firing right before platform denial delivers',
      () async {
        camera
          ..access = CameraAccess.denied
          ..accessGate = Completer<CameraAccess>();

        final opening = controller.startCamera();
        await pumpEventQueue();

        await controller.suspend();
        // Activity resumes before Permission.camera.request() future resolves.
        await controller.resume();
        camera.accessGate!.complete(CameraAccess.denied);
        await opening;

        final failure = state() as AcquisitionFailure;
        expect(failure.access, CameraAccess.denied);
        expect(camera.requestAccessCalls, 1);
        expect(camera.sessions, isEmpty);
      },
    );

    test('Test C: permanently denied permission exposes blocked state without loop', () async {
      camera
        ..access = CameraAccess.blocked
        ..accessGate = Completer<CameraAccess>();

      final opening = controller.startCamera();
      await pumpEventQueue();
      await controller.suspend();
      camera.accessGate!.complete(CameraAccess.blocked);
      await opening;
      await controller.resume();

      final failure = state() as AcquisitionFailure;
      expect(failure.access, CameraAccess.blocked);
      expect(failure.message, contains('Open settings'));
      expect(camera.requestAccessCalls, 1);
      expect(camera.sessions, isEmpty);

      // Additional background/foreground transitions stay in blocked state.
      await controller.suspend();
      await controller.resume();
      expect(state(), isA<AcquisitionFailure>());
      expect(camera.requestAccessCalls, 1);
    });

    test('Test D: returning after granting permission in Settings initializes camera cleanly', () async {
      camera.access = CameraAccess.blocked;
      await controller.startCamera();
      expect((state() as AcquisitionFailure).access, CameraAccess.blocked);
      expect(camera.requestAccessCalls, 1);
      expect(camera.sessions, isEmpty);

      await controller.openSettings();
      expect(camera.settingsOpened, 1);

      await controller.suspend();
      camera.access = CameraAccess.granted;
      await controller.resume();

      expect(camera.hasAccessCalls, 1);
      expect(state(), isA<CameraReady>());
      expect(camera.sessions, hasLength(1));
      expect(camera.openCalls, 1);
    });

    test('Test E: repeated suspend/resume cycles keep sessions consistent without loops', () async {
      await controller.startCamera();
      expect(state(), isA<CameraReady>());
      expect(camera.sessions, hasLength(1));

      for (var cycle = 0; cycle < 3; cycle++) {
        await controller.suspend();
        expect(camera.sessions[cycle].disposeCount, 1);
        expect(state(), isA<AcquisitionLoading>());

        await controller.resume();
        expect(state(), isA<CameraReady>());
        expect(camera.sessions, hasLength(cycle + 2));
      }
      expect(camera.sessions.last.disposeCount, 0);
    });

    test('Test F: stale permission or open results after dispose/invalidation are discarded', () async {
      // 1. Permission resolves after switching to gallery (invalidated).
      camera.accessGate = Completer<CameraAccess>();
      final opening = controller.startCamera();
      await pumpEventQueue();
      await controller.pickFromGallery();
      expect(state(), isA<ImageReady>());

      camera.accessGate!.complete(CameraAccess.granted);
      await opening;
      expect(state(), isA<ImageReady>());
      expect(camera.openCalls, 0);
      expect(camera.sessions, isEmpty);

      // 2. Permission resolves after controller disposal.
      final secondContainer = ProviderContainer(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          galleryGatewayProvider.overrideWithValue(gallery),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repository),
        ],
      );
      secondContainer.listen(imageAcquisitionProvider, (_, _) {});
      final secondGate = Completer<CameraAccess>();
      camera
        ..accessGate = secondGate
        ..openCalls = 0;
      final secondOpening = secondContainer
          .read(imageAcquisitionProvider.notifier)
          .startCamera();
      await pumpEventQueue();
      secondContainer.dispose();
      secondGate.complete(CameraAccess.granted);
      await secondOpening;
      expect(camera.openCalls, 0);

      // 3. Camera open resolves after suspend.
      camera.accessGate = null;
      await controller.startCamera();
      camera.openGate = Completer<void>();
      final reopening = controller.startCamera();
      await pumpEventQueue();
      await controller.suspend();
      camera.openGate!.complete();
      await reopening;
      expect(camera.sessions.last.disposeCount, 1);
    });
  });

  group('gallery', () {
    test('selects an image', () async {
      await controller.start(ImageSourceType.gallery);
      final ready = state() as ImageReady;
      expect(ready.image.filePath, '/fake/gallery.png');
      expect(ready.image.source, ImageSourceType.gallery);
    });

    test('cancelling leaves no image selected', () async {
      gallery.path = null;
      await controller.pickFromGallery();
      expect(state(), isA<NoImageSelected>());
    });

    test('reports gallery and validation failures', () async {
      gallery.error = const GalleryGatewayException('Access is off.');
      await controller.pickFromGallery();
      expect((state() as AcquisitionFailure).message, 'Access is off.');

      gallery.error = null;
      files.error = const RequestValidationException(
        errorCode: 'unsupported_media_type',
        message: 'Unsupported.',
      );
      await controller.pickFromGallery();
      expect((state() as AcquisitionFailure).message, 'Unsupported.');
    });

    test('keeps the current photo until a replacement is valid', () async {
      await controller.startCamera();
      await controller.capture();

      gallery.path = null;
      await controller.pickFromGallery();
      expect((state() as ImageReady).image.filePath, '/fake/photo.jpg');

      gallery
        ..path = '/fake/gallery.png'
        ..error = const GalleryGatewayException('Failed.');
      await controller.pickFromGallery();
      final failed = state() as ImageReady;
      expect(failed.image.filePath, '/fake/photo.jpg');
      expect(failed.error?.canAnalyze, isTrue);
      expect(files.deletedPaths, isEmpty);

      gallery.error = null;
      await controller.pickFromGallery();
      expect((state() as ImageReady).image.filePath, '/fake/gallery.png');
      expect(files.deletedPaths, ['/fake/photo.jpg']);
    });
  });

  test('discard removes the image and deletes a captured photo', () async {
    await controller.startCamera();
    await controller.capture();
    await controller.discard();

    expect(state(), isA<NoImageSelected>());
    expect(files.deletedPaths, ['/fake/photo.jpg']);
  });

  group('submission', () {
    test('sends the image through the shared repository once', () async {
      await controller.pickFromGallery();
      repository.gate = Completer<void>();
      final first = controller.submit();
      final second = controller.submit();
      expect(state(), isA<SubmittingImage>());

      repository.gate!.complete();
      await Future.wait([first, second]);
      expect(repository.submitted, hasLength(1));
      expect(state(), isA<AnalysisComplete>());
    });

    test('keeps the image and allows a retry after an API failure', () async {
      await controller.pickFromGallery();
      repository.error = const NetworkConnectionException();
      await controller.submit();

      final failed = state() as ImageReady;
      expect(
        failed.error?.message,
        'Unable to connect to the VisionAssist server.',
      );
      expect(failed.error?.canResubmit, isTrue);

      repository.error = null;
      await controller.submit();
      expect(state(), isA<AnalysisComplete>());
    });

    test('includes the server wait time when the service is busy', () async {
      await controller.pickFromGallery();
      repository.error = const HttpApiException(
        statusCode: 503,
        errorCode: 'service_busy',
        message: 'Busy.',
        retryAfter: Duration(seconds: 5),
      );
      await controller.submit();

      final error = (state() as ImageReady).error;
      expect(error?.message, contains('Wait about 5 seconds'));
      expect(error?.canResubmit, isTrue);
    });

    test('allows retrying HTTP 408 request timeouts', () async {
      await controller.pickFromGallery();
      repository.error = const HttpApiException(
        statusCode: 408,
        errorCode: 'request_timeout',
        message: 'Timed out.',
      );
      await controller.submit();

      final error = (state() as ImageReady).error;
      expect(error?.canResubmit, isTrue);
    });

    test('does not offer to resend an image the server rejected', () async {
      await controller.pickFromGallery();
      repository.error = const HttpApiException(
        statusCode: 400,
        errorCode: 'invalid_image',
        message: 'Uploaded file is corrupted or not a valid image.',
      );
      await controller.submit();

      final error = (state() as ImageReady).error;
      expect(error?.canResubmit, isFalse);
      expect(error?.canAnalyze, isFalse);
    });

    test('treats an error status in a 200 response as a failure', () async {
      await controller.pickFromGallery();
      repository.response = analyzeResponse(status: AnalyzeOverallStatus.error);
      await controller.submit();
      expect((state() as ImageReady).error?.canResubmit, isTrue);
    });

    test('ignores a response that arrives after the screen closes', () async {
      await controller.pickFromGallery();
      repository.gate = Completer<void>();
      final submission = controller.submit();
      container.dispose();
      repository.gate!.complete();
      await expectLater(submission, completes);
    });

    test('cancels in-flight CancelToken and deletes camera capture when disposed during SubmittingImage', () async {
      await controller.startCamera();
      await controller.capture();
      expect(state(), isA<ImageReady>());
      expect(files.deletedPaths, isEmpty);

      repository.throwOnCancel = true;
      repository.gate = Completer<void>();
      final submission = controller.submit();
      expect(state(), isA<SubmittingImage>());
      final token = repository.cancelTokens.single!;
      expect(token.isCancelled, isFalse);

      container.dispose();
      await expectLater(submission, completes);

      expect(token.isCancelled, isTrue);
      expect(files.deletedPaths, ['/fake/photo.jpg']);
    });

    test('deletes camera capture when disposed during ImageReady and AnalysisComplete', () async {
      await controller.startCamera();
      await controller.capture();
      expect(state(), isA<ImageReady>());
      expect(files.deletedPaths, isEmpty);

      container.dispose();
      expect(files.deletedPaths, ['/fake/photo.jpg']);

      // Also verify AnalysisComplete cleanup with a fresh container.
      final c2 = ProviderContainer(
        overrides: [
          cameraGatewayProvider.overrideWithValue(camera),
          galleryGatewayProvider.overrideWithValue(gallery),
          imageFileServiceProvider.overrideWithValue(files),
          analysisRepositoryProvider.overrideWithValue(repository),
        ],
      );
      c2.listen(imageAcquisitionProvider, (_, _) {});
      final ctrl2 = c2.read(imageAcquisitionProvider.notifier);
      await ctrl2.startCamera();
      await ctrl2.capture();
      await ctrl2.submit();
      expect(c2.read(imageAcquisitionProvider), isA<AnalysisComplete>());

      c2.dispose();
      expect(files.deletedPaths, ['/fake/photo.jpg', '/fake/photo.jpg']);
    });

    test(
      'cancels in-flight upload on dispose without deleting gallery images',
      () async {
        await controller.pickFromGallery();
        repository.throwOnCancel = true;
        repository.gate = Completer<void>();

        final submission = controller.submit();
        final token = repository.cancelTokens.single!;

        container.dispose();
        await expectLater(submission, completes);

        expect(token.isCancelled, isTrue);
        expect(files.deletedPaths, isEmpty);
      },
    );

    test(
      'cancels in-flight upload when discard or startCamera is called',
      () async {
        await controller.startCamera();
        await controller.capture();
        repository.throwOnCancel = true;
        repository.gate = Completer<void>();

        final submission = controller.submit();
        final token = repository.cancelTokens.single!;
        await controller.discard();
        await expectLater(submission, completes);

        expect(token.isCancelled, isTrue);
        expect(files.deletedPaths, ['/fake/photo.jpg']);
      },
    );

    test('cancelSubmission cancels active token, keeps image ready, and allows retry', () async {
      await controller.startCamera();
      await controller.capture();
      repository.throwOnCancel = true;
      repository.gate = Completer<void>();

      final firstSubmission = controller.submit();
      final firstToken = repository.cancelTokens.single!;
      expect(controller.state, isA<SubmittingImage>());

      controller.cancelSubmission();
      await expectLater(firstSubmission, completes);

      expect(firstToken.isCancelled, isTrue);
      expect(controller.state, isA<ImageReady>());
      expect((controller.state as ImageReady).error, isNull);
      expect(files.deletedPaths, isEmpty);

      // Calling cancelSubmission when not submitting is a no-op.
      controller.cancelSubmission();
      expect(controller.state, isA<ImageReady>());

      // Re-submitting uses a fresh CancelToken and completes cleanly.
      repository.throwOnCancel = false;
      repository.gate = null;
      await controller.submit();

      expect(repository.cancelTokens, hasLength(2));
      expect(repository.cancelTokens.last!.isCancelled, isFalse);
      expect(controller.state, isA<AnalysisComplete>());
    });

    test(
      'cancelSubmission ignores late repository success after user cancels',
      () async {
        await controller.startCamera();
        await controller.capture();
        final gate = Completer<void>();
        repository.gate = gate;

        final submission = controller.submit();
        controller.cancelSubmission();
        expect(controller.state, isA<ImageReady>());

        gate.complete();
        await expectLater(submission, completes);

        expect(controller.state, isA<ImageReady>());
        expect(files.deletedPaths, isEmpty);
      },
    );

    test('cancelSubmission cancels active token, keeps image ready, and allows retry', () async {
      await controller.startCamera();
      await controller.capture();
      repository.throwOnCancel = true;
      repository.gate = Completer<void>();

      final firstSubmission = controller.submit();
      final firstToken = repository.cancelTokens.single!;
      expect(controller.state, isA<SubmittingImage>());

      controller.cancelSubmission();
      await expectLater(firstSubmission, completes);

      expect(firstToken.isCancelled, isTrue);
      expect(controller.state, isA<ImageReady>());
      expect((controller.state as ImageReady).error, isNull);
      expect(files.deletedPaths, isEmpty);

      // Calling cancelSubmission when not submitting is a no-op.
      controller.cancelSubmission();
      expect(controller.state, isA<ImageReady>());

      // Re-submitting uses a fresh CancelToken and completes cleanly.
      repository.throwOnCancel = false;
      repository.gate = null;
      await controller.submit();

      expect(repository.cancelTokens, hasLength(2));
      expect(repository.cancelTokens.last!.isCancelled, isFalse);
      expect(controller.state, isA<AnalysisComplete>());
    });

    test(
      'cancelSubmission ignores late repository success after user cancels',
      () async {
        await controller.startCamera();
        await controller.capture();
        final gate = Completer<void>();
        repository.gate = gate;

        final submission = controller.submit();
        controller.cancelSubmission();
        expect(controller.state, isA<ImageReady>());

        gate.complete();
        await expectLater(submission, completes);

        expect(controller.state, isA<ImageReady>());
        expect(files.deletedPaths, isEmpty);
      },
    );
  });
}
