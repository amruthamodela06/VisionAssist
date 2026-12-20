import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/errors/api_exceptions.dart';
import '../../../shared/models/analyze_response.dart';
import '../../../shared/models/image_input.dart';
import '../../analysis/providers/analysis_providers.dart';
import '../../history/providers/analysis_history_providers.dart';
import '../data/camera_access_coordinator.dart';
import '../data/camera_gateway.dart';
import '../data/gallery_gateway.dart';
import '../data/image_file_service.dart';
import 'image_acquisition_providers.dart';
import 'image_acquisition_state.dart';

/// Manages one image acquisition flow and releases the camera when it closes.
final imageAcquisitionProvider =
    NotifierProvider.autoDispose<
      ImageAcquisitionController,
      ImageAcquisitionState
    >(ImageAcquisitionController.new);

/// Coordinates the camera, gallery, preview, and submission stages.
class ImageAcquisitionController extends Notifier<ImageAcquisitionState> {
  static const _openingCamera = AcquisitionLoading('Starting camera...');

  CameraSession? _session;
  CancelToken? _activeCancelToken;
  ImageInput? _retainedImage;
  Future<void>? _pendingHistorySave;

  /// Identifies the latest operation, so late results from others are ignored.
  int _operation = 0;

  /// Active reasons for keeping the camera released; see [suspend].
  final Set<CameraSuspendReason> _suspendReasons = <CameraSuspendReason>{};
  bool get _isSuspended => _suspendReasons.isNotEmpty;
  bool _resumeCamera = false;

  /// Another screen took the camera; reopen it once this screen resumes.
  bool _wasPreempted = false;
  bool _isRequestingAccess = false;
  bool _isOpeningCamera = false;

  @override
  ImageAcquisitionState build() {
    final files = ref.read(imageFileServiceProvider);
    ref.onDispose(() {
      _cancelInFlightUpload('Image acquisition disposed.');
      final retained = _retainedImage;
      _retainedImage = null;
      final pendingSave = _pendingHistorySave;
      _pendingHistorySave = null;
      unawaited(_releaseCamera());
      if (retained != null) {
        if (pendingSave == null) {
          unawaited(files.deleteCapture(retained));
        } else {
          unawaited(
            pendingSave.catchError((Object _) {}).whenComplete(() {
              return files.deleteCapture(retained);
            }),
          );
        }
      }
    });
    return const AcquisitionLoading('Getting ready...');
  }

  /// Opens the camera or the gallery.
  Future<void> start(ImageSourceType source) {
    return switch (source) {
      ImageSourceType.camera => startCamera(),
      ImageSourceType.gallery => pickFromGallery(),
    };
  }

  /// Requests access and opens the camera, replacing any current image.
  Future<void> startCamera() async {
    if (_isRequestingAccess) {
      return;
    }

    final gateway = ref.read(cameraGatewayProvider);
    final operation = ++_operation;
    _cancelInFlightUpload('Camera restarted.');
    final replacedImage = _retainedImage ?? _currentImage;
    _retainedImage = null;
    _resumeCamera = false;
    _wasPreempted = false;
    state = _openingCamera;
    await _releaseCamera();
    if (!_isCurrent(operation)) return;
    await _deleteCapture(replacedImage);
    if (!_isCurrent(operation)) return;
    if (_isSuspended) {
      _resumeCamera = true;
      return;
    }

    try {
      final access = await _requestAccess(gateway);
      if (!_isCurrent(operation)) return;
      if (access != CameraAccess.granted) {
        state = _accessFailure(access);
        return;
      }
      if (_isSuspended) {
        _resumeCamera = true;
        return;
      }

      final session = await _openSession();
      if (!_isCurrent(operation)) {
        await session.dispose();
        return;
      }
      _session = session;
      state = CameraReady(session);
    } on CameraGatewayException catch (exc) {
      _failCamera(operation, exc.message);
    } catch (_) {
      _failCamera(operation, 'The camera could not be started. Try again.');
    }
  }

  /// Captures a photo and moves to the preview stage.
  Future<void> capture() async {
    final current = state;
    if (current is! CameraReady || current.isCapturing) return;

    final files = ref.read(imageFileServiceProvider);
    final operation = ++_operation;
    state = CameraReady(current.session, isCapturing: true);
    String? capturedPath;
    try {
      final path = await current.session.capture();
      capturedPath = path;
      final image = await files.prepare(path, source: ImageSourceType.camera);
      if (!_isCurrent(operation)) {
        await files.deleteCapture(image);
        return;
      }
      _retainedImage = image;
      state = ImageReady(image);
    } on CameraGatewayException catch (exc) {
      await _deleteRawPath(files, capturedPath);
      _failCamera(operation, exc.message);
    } on RequestValidationException catch (exc) {
      await _deleteRawPath(files, capturedPath);
      _failCamera(operation, exc.message);
    } catch (_) {
      await _deleteRawPath(files, capturedPath);
      _failCamera(operation, 'The photo could not be captured. Try again.');
    }
    if (_isCurrent(operation)) {
      await _releaseCamera();
    }
  }

  /// Opens the gallery. The current image is kept unless a new one is chosen.
  Future<void> pickFromGallery() async {
    final gallery = ref.read(galleryGatewayProvider);
    final files = ref.read(imageFileServiceProvider);
    final operation = ++_operation;
    _cancelInFlightUpload('Gallery opened.');
    final previous = _retainedImage ?? _currentImage;
    _resumeCamera = false;
    state = const AcquisitionLoading('Opening gallery...');
    await _releaseCamera();
    if (!_isCurrent(operation)) return;

    try {
      final path = await gallery.pickImage();
      if (!_isCurrent(operation)) return;
      if (path == null) {
        state = previous == null
            ? const NoImageSelected()
            : ImageReady(previous);
        return;
      }

      state = const AcquisitionLoading('Checking image...');
      final image = await files.prepare(path, source: ImageSourceType.gallery);
      if (!_isCurrent(operation)) return;
      _retainedImage = image;
      state = ImageReady(image);
      await _deleteCapture(previous);
    } on GalleryGatewayException catch (exc) {
      _failGallery(operation, previous, exc.message);
    } on RequestValidationException catch (exc) {
      _failGallery(operation, previous, exc.message);
    } catch (_) {
      _failGallery(
        operation,
        previous,
        'The gallery could not be opened. Please try again.',
      );
    }
  }

  /// Removes the current image.
  Future<void> discard() async {
    _cancelInFlightUpload('Image discarded.');
    final image = _retainedImage ?? _currentImage;
    _retainedImage = null;
    _operation++;
    _resumeCamera = false;
    state = const NoImageSelected();
    await _deleteCapture(image);
  }

  /// Submits the current image through the shared analysis repository.
  Future<void> submit() async {
    final current = state;
    if (current is! ImageReady) return;

    final repository = ref.read(analysisRepositoryProvider);
    final operation = ++_operation;
    final image = current.image;
    _cancelInFlightUpload('Replaced by new submission.');
    final cancelToken = CancelToken();
    _activeCancelToken = cancelToken;
    _retainedImage = image;
    state = SubmittingImage(image);
    try {
      final response = await repository.analyzeImage(
        image,
        cancelToken: cancelToken,
      );
      if (!_isCurrent(operation)) return;
      if (response.status == AnalyzeOverallStatus.error) {
        _failSubmission(
          operation,
          image,
          'The server could not analyze this image. Please try again.',
        );
        return;
      }
      if (!_isCurrent(operation)) return;
      final saveFuture = ref
          .read(analysisHistoryProvider.notifier)
          .recordAnalysis(
            image: image,
            response: response,
            shouldCommit: () => _isCurrent(operation),
          );
      final previousSave = _pendingHistorySave;
      final trackedSave = previousSave == null
          ? saveFuture
          : previousSave.catchError((Object _) {}).then((_) => saveFuture);
      _pendingHistorySave = trackedSave;
      try {
        await saveFuture;
      } catch (_) {
        // History persistence errors should never block displaying results.
      } finally {
        if (identical(_pendingHistorySave, trackedSave)) {
          _pendingHistorySave = null;
        }
      }
      if (!_isCurrent(operation)) return;
      state = AnalysisComplete(image, response);
    } on RequestCancelledException {
      if (!_isCurrent(operation)) return;
      state = ImageReady(image);
    } on ApiException catch (exc) {
      _failSubmission(
        operation,
        image,
        _submissionMessage(exc),
        canResubmit: _canResubmit(exc),
      );
    } catch (_) {
      _failSubmission(
        operation,
        image,
        'Something unexpected went wrong. Please try again.',
      );
    } finally {
      if (identical(_activeCancelToken, cancelToken)) {
        _activeCancelToken = null;
      }
    }
  }

  /// Cancels an active analysis request and returns the user to image review.
  void cancelSubmission() {
    final current = state;
    if (current is! SubmittingImage) {
      return;
    }

    _operation++;
    _cancelInFlightUpload('Analysis cancelled by user.');
    state = ImageReady(current.image);
  }

  /// Opens system settings so the user can allow camera access.
  Future<void> openSettings() => ref.read(cameraGatewayProvider).openSettings();

  /// Releases the camera while the app is in the background or while another
  /// page covers the camera screen.
  ///
  /// Each [reason] is tracked separately: the camera reopens only after
  /// [resume] has been called for every active reason.
  Future<void> suspend({
    CameraSuspendReason reason = CameraSuspendReason.background,
  }) async {
    final wasSuspended = _isSuspended;
    _suspendReasons.add(reason);
    if (wasSuspended) return;

    // Permission prompts briefly pause the Android activity; do not invalidate
    // the pending permission result or schedule a re-prompt on resume.
    if (_isRequestingAccess) return;

    if (state is CameraReady || _isOpeningCamera) {
      _resumeCamera = true;
      _operation++;
      _isOpeningCamera = false;
      state = _openingCamera;
      await _releaseCamera();
    }
  }

  /// Ends the [suspend] for [reason]. Once no reason remains, reopens the
  /// camera, or opens it after access was allowed in settings.
  Future<void> resume({
    CameraSuspendReason reason = CameraSuspendReason.background,
  }) async {
    if (!_suspendReasons.remove(reason)) return;
    if (_isSuspended) return;
    if (_resumeCamera || _wasPreempted) {
      _resumeCamera = false;
      await startCamera();
      return;
    }

    final current = state;
    if (current is AcquisitionFailure &&
        current.source == ImageSourceType.camera &&
        current.access != CameraAccess.granted) {
      final operation = _operation;
      final hasAccess = await ref.read(cameraGatewayProvider).hasAccess();
      if (hasAccess && _isCurrent(operation)) {
        await startCamera();
      }
    }
  }

  Future<CameraAccess> _requestAccess(CameraGateway gateway) async {
    _isRequestingAccess = true;
    try {
      return await gateway.requestAccess();
    } finally {
      _isRequestingAccess = false;
    }
  }

  Future<CameraSession> _openSession() async {
    _isOpeningCamera = true;
    try {
      return await ref
          .read(cameraAccessCoordinatorProvider)
          .open(owner: this, onPreempted: _handlePreempted);
    } finally {
      _isOpeningCamera = false;
    }
  }

  /// Another camera screen took the camera; its coordinator already released
  /// this controller's session.
  void _handlePreempted() {
    if (!ref.mounted) return;
    _session = null;
    if (state is! CameraReady) return;
    _operation++;
    if (_isSuspended) {
      // Reopen when the screen is visible again.
      _resumeCamera = true;
      state = _openingCamera;
      return;
    }
    _wasPreempted = true;
    state = const AcquisitionFailure(
      source: ImageSourceType.camera,
      title: 'Camera in use',
      message: 'Another screen is using the camera. Try again to use it here.',
    );
  }

  ImageInput? get _currentImage {
    return switch (state) {
      ImageReady(:final image) => image,
      SubmittingImage(:final image) => image,
      AnalysisComplete(:final image) => image,
      _ => null,
    };
  }

  bool _isCurrent(int operation) => ref.mounted && operation == _operation;

  void _cancelInFlightUpload([String reason = 'Analysis cancelled.']) {
    final token = _activeCancelToken;
    _activeCancelToken = null;
    if (token != null && !token.isCancelled) {
      token.cancel(reason);
    }
  }

  Future<void> _releaseCamera() async {
    final session = _session;
    _session = null;
    try {
      await session?.dispose();
    } catch (_) {
      // Nothing more can be done for a camera that fails to close.
    }
  }

  Future<void> _deleteCapture(ImageInput? image) async {
    if (image == null) return;
    final pendingSave = _pendingHistorySave;
    if (pendingSave != null) {
      try {
        await pendingSave;
      } catch (_) {}
    }
    await ref.read(imageFileServiceProvider).deleteCapture(image);
  }

  Future<void> _deleteRawPath(ImageFileService files, String? path) async {
    if (path == null) return;
    await files.deleteCapture(
      ImageInput(
        filePath: path,
        fileName: 'photo.jpg',
        mimeType: 'image/jpeg',
        source: ImageSourceType.camera,
      ),
    );
  }

  AcquisitionFailure _accessFailure(CameraAccess access) {
    return AcquisitionFailure(
      source: ImageSourceType.camera,
      title: 'Camera access needed',
      message: access == CameraAccess.blocked
          ? 'Camera access is turned off. Open settings and allow the camera '
                'to take photos.'
          : 'VisionAssist needs the camera to take photos of your '
                'surroundings.',
      access: access,
    );
  }

  void _failCamera(int operation, String message) {
    if (!_isCurrent(operation)) return;
    state = AcquisitionFailure(
      source: ImageSourceType.camera,
      title: 'Camera problem',
      message: message,
    );
  }

  void _failGallery(int operation, ImageInput? previous, String message) {
    if (!_isCurrent(operation)) return;
    const title = 'Image not added';
    state = previous == null
        ? AcquisitionFailure(
            source: ImageSourceType.gallery,
            title: title,
            message: message,
          )
        : ImageReady(
            previous,
            error: ImageReadyError(
              title: title,
              message: message,
              canAnalyze: true,
            ),
          );
  }

  /// Sending the same image again cannot fix a rejected image or request.
  bool _canResubmit(ApiException exc) {
    return switch (exc) {
      RequestValidationException() => false,
      HttpApiException(:final statusCode) =>
        statusCode == null ||
            statusCode >= 500 ||
            statusCode == 408 ||
            statusCode == 429,
      _ => true,
    };
  }

  String _submissionMessage(ApiException exc) {
    final seconds = exc.retryAfter?.inSeconds;
    if (seconds == null || seconds == 0) {
      return exc.message;
    }
    final unit = seconds == 1 ? 'second' : 'seconds';
    return 'The analysis service is busy. Wait about $seconds $unit, then try '
        'again.';
  }

  void _failSubmission(
    int operation,
    ImageInput image,
    String message, {
    bool canResubmit = true,
  }) {
    if (!_isCurrent(operation)) return;
    state = ImageReady(
      image,
      error: ImageReadyError(
        title: 'Analysis failed',
        message: message,
        canResubmit: canResubmit,
      ),
    );
  }
}
