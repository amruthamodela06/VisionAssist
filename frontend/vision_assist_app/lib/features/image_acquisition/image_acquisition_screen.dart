import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/constants/app_spacing.dart';
import '../../core/navigation/app_route_observer.dart';
import '../../shared/models/image_input.dart';
import '../../shared/widgets/app_scaffold.dart';
import '../../shared/widgets/empty_state_view.dart';
import '../../shared/widgets/error_state_view.dart';
import '../../shared/widgets/image_preview_container.dart';
import '../../shared/widgets/loading_state_view.dart';
import '../../shared/widgets/primary_action_button.dart';
import '../../shared/widgets/secondary_action_button.dart';
import '../analysis/analysis_results_screen.dart';
import 'data/camera_access_coordinator.dart';
import 'data/camera_gateway.dart';
import 'providers/image_acquisition_controller.dart';
import 'providers/image_acquisition_state.dart';

/// Captures or selects an image, previews it, and submits it for analysis.
class ImageAcquisitionScreen extends ConsumerStatefulWidget {
  const ImageAcquisitionScreen({
    super.key,
    required this.source,
    required this.onExit,
  });

  /// Source opened when the screen first appears.
  final ImageSourceType source;

  /// Invoked when the user discards the image and leaves the workflow.
  final VoidCallback onExit;

  @override
  ConsumerState<ImageAcquisitionScreen> createState() =>
      _ImageAcquisitionScreenState();
}

class _ImageAcquisitionScreenState extends ConsumerState<ImageAcquisitionScreen>
    with RouteAware {
  late final AppLifecycleListener _lifecycleListener;
  PageRoute<dynamic>? _observedRoute;

  ImageAcquisitionController get _controller =>
      ref.read(imageAcquisitionProvider.notifier);

  @override
  void initState() {
    super.initState();
    _lifecycleListener = AppLifecycleListener(
      onPause: () => unawaited(_controller.suspend()),
      onResume: () => unawaited(_controller.resume()),
    );
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        unawaited(_controller.start(widget.source));
      }
    });
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final route = ModalRoute.of(context);
    if (route is PageRoute<dynamic> && !identical(route, _observedRoute)) {
      appRouteObserver.unsubscribe(this);
      _observedRoute = route;
      appRouteObserver.subscribe(this, route);
    }
  }

  @override
  void dispose() {
    appRouteObserver.unsubscribe(this);
    _lifecycleListener.dispose();
    super.dispose();
  }

  /// Another page now covers this screen: release the camera.
  ///
  /// Route notifications can arrive while the navigator rebuilds, when
  /// providers must not change, so the call is deferred to a microtask.
  @override
  void didPushNext() {
    Future.microtask(() {
      if (mounted) {
        unawaited(_controller.suspend(reason: CameraSuspendReason.covered));
      }
    });
  }

  /// This screen is visible again: reopen the camera if it was in use.
  @override
  void didPopNext() {
    Future.microtask(() {
      if (mounted) {
        unawaited(_controller.resume(reason: CameraSuspendReason.covered));
      }
    });
  }

  void _discard() {
    unawaited(_controller.discard());
    widget.onExit();
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(imageAcquisitionProvider);
    return switch (state) {
      AcquisitionLoading(:final message) => AppScaffold(
        title: _sourceTitle,
        scrollable: false,
        body: LoadingStateView(message: message),
      ),
      CameraReady() => _buildCamera(state),
      NoImageSelected() => AppScaffold(
        title: _sourceTitle,
        scrollable: false,
        body: EmptyStateView(
          title: 'No image selected',
          description: 'Choose an image from your device to analyze it.',
          icon: Icons.photo_library_outlined,
          actionLabel: 'Choose from Gallery',
          liveRegion: true,
          onAction: _controller.pickFromGallery,
        ),
      ),
      AcquisitionFailure() => _buildFailure(state),
      ImageReady() => _buildImageReady(state),
      SubmittingImage(:final image) => AppScaffold(
        title: 'Analyzing',
        body: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            ImagePreviewContainer(imagePath: image.filePath),
            const LoadingStateView(
              message: 'Analyzing image...',
              detail: 'This can take a few minutes.',
            ),
            const SizedBox(height: AppSpacing.md),
            SecondaryActionButton(
              label: 'Cancel Analysis',
              icon: Icons.cancel_outlined,
              semanticHint: 'Cancels the active image analysis and returns to image review',
              onPressed: _controller.cancelSubmission,
            ),
          ],
        ),
      ),
      AnalysisComplete(:final image, :final response) => AnalysisResultsScreen(
        response: response,
        imagePath: image.filePath,
        onAnalyzeAnother: () => _controller.start(widget.source),
        onExit: _discard,
      ),
    };
  }

  String get _sourceTitle => switch (widget.source) {
    ImageSourceType.camera => 'Take a Photo',
    ImageSourceType.gallery => 'Choose an Image',
  };

  Widget _buildCamera(CameraReady state) {
    return AppScaffold(
      title: 'Take a Photo',
      scrollable: false,
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Expanded(
            child: Semantics(
              container: true,
              liveRegion: true,
              label: 'Camera ready. Point your phone at the scene.',
              excludeSemantics: true,
              child: Center(child: state.session.buildPreview()),
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          PrimaryActionButton(
            label: 'Take Photo',
            icon: Icons.camera_alt_outlined,
            isLoading: state.isCapturing,
            loadingSemanticLabel: 'Taking photo',
            onPressed: _controller.capture,
          ),
        ],
      ),
    );
  }

  Widget _buildFailure(AcquisitionFailure state) {
    final isBlocked = state.access == CameraAccess.blocked;
    return AppScaffold(
      title: _sourceTitle,
      centerVertically: true,
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ErrorStateView(
            title: state.title,
            message: state.message,
            retryLabel: isBlocked ? 'Open Settings' : 'Try Again',
            retryIcon: isBlocked ? Icons.settings_outlined : Icons.refresh,
            onRetry: isBlocked
                ? _controller.openSettings
                : () => _controller.start(state.source),
          ),
          if (state.source == ImageSourceType.camera)
            SecondaryActionButton(
              label: 'Choose from Gallery',
              icon: Icons.photo_library_outlined,
              onPressed: _controller.pickFromGallery,
            ),
        ],
      ),
    );
  }

  Widget _buildImageReady(ImageReady state) {
    final error = state.error;
    final canResubmit = error?.canResubmit ?? false;
    final isPhoto = state.image.source == ImageSourceType.camera;
    return AppScaffold(
      title: 'Review Image',
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ImagePreviewContainer(
            imagePath: state.image.filePath,
            semanticLabel: isPhoto ? 'Captured photo' : 'Selected image',
          ),
          const SizedBox(height: AppSpacing.md),
          if (error != null)
            ErrorStateView(
              title: error.title,
              message: error.message,
              onRetry: canResubmit ? _controller.submit : null,
            )
          else
            Semantics(
              container: true,
              liveRegion: true,
              child: Text(
                isPhoto ? 'Photo ready to analyze.' : 'Image ready to analyze.',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.titleMedium,
              ),
            ),
          const SizedBox(height: AppSpacing.md),
          if (error == null || error.canAnalyze) ...[
            PrimaryActionButton(
              label: 'Analyze Image',
              icon: Icons.auto_awesome_outlined,
              semanticHint: 'Sends this image for scene analysis',
              onPressed: _controller.submit,
            ),
            const SizedBox(height: AppSpacing.md),
          ],
          SecondaryActionButton(
            label: isPhoto ? 'Retake Photo' : 'Take a Photo Instead',
            icon: Icons.camera_alt_outlined,
            onPressed: _controller.startCamera,
          ),
          const SizedBox(height: AppSpacing.md),
          SecondaryActionButton(
            label: isPhoto ? 'Choose from Gallery' : 'Choose Another Image',
            icon: Icons.photo_library_outlined,
            onPressed: _controller.pickFromGallery,
          ),
          const SizedBox(height: AppSpacing.md),
          SecondaryActionButton(
            label: 'Discard Image',
            icon: Icons.delete_outline,
            semanticHint: 'Removes this image and returns home',
            onPressed: _discard,
          ),
        ],
      ),
    );
  }
}
