import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/constants/app_spacing.dart';
import '../../core/navigation/app_route_observer.dart';
import '../../shared/widgets/app_scaffold.dart';
import '../../shared/widgets/app_section_card.dart';
import '../../shared/widgets/error_state_view.dart';
import '../../shared/widgets/loading_state_view.dart';
import '../../shared/widgets/primary_action_button.dart';
import '../../shared/widgets/secondary_action_button.dart';
import '../image_acquisition/data/camera_access_coordinator.dart';
import '../image_acquisition/data/camera_gateway.dart';
import 'providers/live_assistance_session_controller.dart';
import 'providers/live_assistance_session_state.dart';
import 'providers/live_camera_controller.dart';
import 'providers/live_camera_state.dart';

/// Displays the live camera preview, periodic assistance session status, and
/// accessible Start / Pause / Resume / Stop controls.
class LiveCameraScreen extends ConsumerStatefulWidget {
  const LiveCameraScreen({super.key, required this.onExit, this.canPop});

  /// Invoked when the user closes the live preview screen.
  final VoidCallback onExit;

  /// Optional route-level hint indicating whether a previous route can be popped.
  final bool? canPop;

  @override
  ConsumerState<LiveCameraScreen> createState() => _LiveCameraScreenState();
}

class _LiveCameraScreenState extends ConsumerState<LiveCameraScreen>
    with RouteAware {
  late final AppLifecycleListener _lifecycleListener;
  PageRoute<dynamic>? _observedRoute;

  LiveCameraController get _cameraController =>
      ref.read(liveCameraProvider.notifier);

  @override
  void initState() {
    super.initState();
    _lifecycleListener = AppLifecycleListener(
      onPause: () => unawaited(_cameraController.suspend()),
      onResume: () => unawaited(_cameraController.resume()),
    );
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        unawaited(_cameraController.start());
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
        unawaited(
          _cameraController.suspend(reason: CameraSuspendReason.covered),
        );
      }
    });
  }

  /// This screen is visible again: restart the camera if it was in use.
  @override
  void didPopNext() {
    Future.microtask(() {
      if (mounted) {
        unawaited(
          _cameraController.resume(reason: CameraSuspendReason.covered),
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final cameraState = ref.watch(liveCameraProvider);
    final sessionState = ref.watch(liveSessionProvider);
    final backButton = BackButton(onPressed: widget.onExit);

    final Widget screen = switch (cameraState) {
      LiveCameraLoading(:final message) => AppScaffold(
        title: 'Live Assistance',
        leading: backButton,
        scrollable: false,
        body: LoadingStateView(message: message),
      ),
      LiveCameraReady() => _buildReady(
        context,
        cameraState,
        sessionState,
        backButton,
      ),
      LiveCameraStopped() => _buildStopped(context, sessionState, backButton),
      LiveCameraError() => _buildError(cameraState, backButton),
    };

    final allowsPop =
        widget.canPop ?? (Navigator.maybeOf(context)?.canPop() ?? false);
    return PopScope<Object?>(
      canPop: allowsPop,
      onPopInvokedWithResult: (bool didPop, Object? _) {
        if (!didPop) {
          widget.onExit();
        }
      },
      child: screen,
    );
  }

  Widget _buildReady(
    BuildContext context,
    LiveCameraReady cameraState,
    LiveAssistanceSessionState sessionState,
    Widget backButton,
  ) {
    final theme = Theme.of(context);
    final sessionController = ref.read(liveSessionProvider.notifier);
    return AppScaffold(
      title: 'Live Assistance',
      leading: backButton,
      scrollable: false,
      body: LayoutBuilder(
        builder: (context, constraints) {
          final previewHeight = (constraints.maxHeight * 0.44).clamp(
            160.0,
            440.0,
          );
          return SingleChildScrollView(
            child: ConstrainedBox(
              constraints: BoxConstraints(minHeight: constraints.maxHeight),
              child: Column(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      SizedBox(
                        height: previewHeight,
                        child: Semantics(
                          container: true,
                          liveRegion: !sessionState.isSessionActive,
                          label:
                              'Live camera preview active. Point your phone '
                              'toward your surroundings.',
                          excludeSemantics: true,
                          child: ClipRRect(
                            borderRadius: BorderRadius.circular(
                              AppSpacing.cardBorderRadius,
                            ),
                            child: ColoredBox(
                              color: theme.colorScheme.surfaceContainerHighest,
                              child: Center(
                                child: cameraState.session.buildPreview(),
                              ),
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(height: AppSpacing.sm),
                      AppSectionCard(
                        icon: _phaseIcon(sessionState.phase),
                        title: sessionState.statusLabel,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            if (sessionState.statusDetail case final detail?)
                              Text(
                                detail,
                                style: theme.textTheme.bodyMedium?.copyWith(
                                  color: theme.colorScheme.onSurfaceVariant,
                                ),
                              ),
                            if (sessionState.noticeMessage
                                case final notice?) ...[
                              const SizedBox(height: AppSpacing.xs),
                              Semantics(
                                container: true,
                                liveRegion: true,
                                child: Text(
                                  notice,
                                  style: theme.textTheme.bodySmall?.copyWith(
                                    color: theme.colorScheme.error,
                                  ),
                                ),
                              ),
                            ],
                          ],
                        ),
                      ),
                    ],
                  ),
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      const SizedBox(height: AppSpacing.sm),
                      Text(
                        'Environmental awareness aid only. Do not rely on it '
                        'for obstacle avoidance or safe navigation.',
                        textAlign: TextAlign.center,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                      const SizedBox(height: AppSpacing.md),
                      ..._buildControlButtons(sessionState, sessionController),
                    ],
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  List<Widget> _buildControlButtons(
    LiveAssistanceSessionState sessionState,
    LiveAssistanceSessionController sessionController,
  ) {
    if (sessionState.phase == LiveSessionPhase.ready) {
      return [
        PrimaryActionButton(
          label: 'Start Live Assistance',
          icon: Icons.play_arrow,
          semanticHint: 'Starts periodic scene analysis and spoken updates',
          isLoading: sessionState.isTransitioning,
          loadingSemanticLabel: 'Starting live assistance',
          onPressed: sessionState.canStart ? sessionController.start : null,
        ),
        const SizedBox(height: AppSpacing.sm),
        SecondaryActionButton(
          label: 'Close Live Preview',
          icon: Icons.close,
          semanticHint: 'Stops live camera preview and returns home',
          onPressed: widget.onExit,
        ),
      ];
    }

    if (sessionState.phase == LiveSessionPhase.paused) {
      return [
        PrimaryActionButton(
          label: 'Resume Assistance',
          icon: Icons.play_arrow,
          semanticHint: 'Resumes periodic scene analysis and spoken updates',
          isLoading: sessionState.isTransitioning,
          loadingSemanticLabel: 'Resuming live assistance',
          onPressed: sessionState.canResume ? sessionController.resume : null,
        ),
        const SizedBox(height: AppSpacing.sm),
        SecondaryActionButton(
          label: 'Stop Assistance',
          icon: Icons.stop,
          semanticHint:
              'Stops live assistance and releases camera and session resources',
          onPressed: sessionState.canStop ? sessionController.stop : null,
        ),
      ];
    }

    return [
      PrimaryActionButton(
        label: 'Pause Assistance',
        icon: Icons.pause,
        semanticHint: 'Pauses frame capture, analysis, and speech',
        isLoading: sessionState.isTransitioning,
        loadingSemanticLabel: 'Pausing live assistance',
        onPressed: sessionState.canPause ? sessionController.pause : null,
      ),
      const SizedBox(height: AppSpacing.sm),
      SecondaryActionButton(
        label: 'Stop Assistance',
        icon: Icons.stop,
        semanticHint:
            'Stops live assistance and releases camera and session resources',
        onPressed: sessionState.canStop ? sessionController.stop : null,
      ),
    ];
  }

  Widget _buildStopped(
    BuildContext context,
    LiveAssistanceSessionState sessionState,
    Widget backButton,
  ) {
    final sessionController = ref.read(liveSessionProvider.notifier);
    return AppScaffold(
      title: 'Live Assistance',
      leading: backButton,
      centerVertically: true,
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          AppSectionCard(
            icon: Icons.stop_circle_outlined,
            title: sessionState.statusLabel,
            child: Text(
              sessionState.statusDetail ??
                  'Camera and analysis resources have been released.',
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          PrimaryActionButton(
            label: 'Restart Live Preview',
            icon: Icons.refresh,
            semanticHint: 'Reopens the live camera preview',
            isLoading: sessionState.isTransitioning,
            loadingSemanticLabel: 'Restarting live preview',
            onPressed: sessionState.isTransitioning
                ? null
                : sessionController.restart,
          ),
          const SizedBox(height: AppSpacing.sm),
          SecondaryActionButton(
            label: 'Go Home',
            icon: Icons.home_outlined,
            semanticHint: 'Returns to the home screen',
            onPressed: widget.onExit,
          ),
        ],
      ),
    );
  }

  Widget _buildError(LiveCameraError state, Widget backButton) {
    final isBlocked = state.access == CameraAccess.blocked;
    return AppScaffold(
      title: 'Live Assistance',
      leading: backButton,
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
                ? _cameraController.openSettings
                : _cameraController.start,
          ),
          const SizedBox(height: AppSpacing.sm),
          SecondaryActionButton(
            label: 'Go Back',
            icon: Icons.arrow_back,
            semanticHint: 'Returns to the previous screen',
            onPressed: widget.onExit,
          ),
        ],
      ),
    );
  }

  static IconData _phaseIcon(LiveSessionPhase phase) => switch (phase) {
    LiveSessionPhase.ready => Icons.visibility_outlined,
    LiveSessionPhase.running => Icons.record_voice_over_outlined,
    LiveSessionPhase.analyzing => Icons.auto_awesome_outlined,
    LiveSessionPhase.backingOff => Icons.hourglass_top_outlined,
    LiveSessionPhase.paused => Icons.pause_circle_outline,
    LiveSessionPhase.stopped => Icons.stop_circle_outlined,
    LiveSessionPhase.initializingCamera => Icons.camera_alt_outlined,
    LiveSessionPhase.cameraUnavailable => Icons.error_outline,
  };
}
