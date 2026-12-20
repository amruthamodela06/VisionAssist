import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/constants/app_spacing.dart';
import '../../core/errors/api_exceptions.dart';
import '../../shared/widgets/app_scaffold.dart';
import '../../shared/widgets/app_section_card.dart';
import '../../shared/widgets/error_state_view.dart';
import '../../shared/widgets/primary_action_button.dart';
import '../../shared/widgets/secondary_action_button.dart';
import '../analysis/data/speech_gateway.dart';
import '../analysis/providers/speech_controller.dart';
import '../auth/providers/backend_auth_provider.dart';
import '../image_acquisition/data/camera_gateway.dart';
import '../live_assistance/providers/live_capture_config.dart';
import 'domain/app_settings.dart';
import 'providers/settings_providers.dart';

/// Application and accessibility settings screen for VisionAssist.
class SettingsScreen extends ConsumerStatefulWidget {
  const SettingsScreen({
    super.key,
    this.onOpenOnboarding,
    this.onExit,
    this.canPop,
  });

  /// Invoked when the user chooses to open or replay the onboarding guide.
  final VoidCallback? onOpenOnboarding;

  /// Optional exit callback used by the AppBar back button and root back navigation.
  final VoidCallback? onExit;

  /// Optional route-level hint indicating whether a previous route can be popped.
  final bool? canPop;

  static const String appVersionLabel = 'VisionAssist v1.0.0+1';
  static const String testSpeechSample =
      'VisionAssist speech test. Ready to describe your surroundings.';

  @override
  ConsumerState<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends ConsumerState<SettingsScreen> {
  static const List<int> _intervalPresets = <int>[10, 15, 20, 30];

  late final TextEditingController _backendUrlController;
  String? _syncedCustomUrl;
  bool _isBackendUrlDirty = false;
  bool _isSavingBackendUrl = false;
  String? _backendUrlError;

  @override
  void initState() {
    super.initState();
    final initialUrl = ref.read(appSettingsProvider).customApiBaseUrl;
    _syncedCustomUrl = initialUrl;
    _backendUrlController = TextEditingController(text: initialUrl ?? '');
  }

  @override
  void dispose() {
    _backendUrlController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    ref.listen<String?>(appSettingsProvider.select((s) => s.customApiBaseUrl), (
      previous,
      next,
    ) {
      if (next == _syncedCustomUrl) {
        return;
      }
      _syncedCustomUrl = next;
      if (!_isBackendUrlDirty) {
        final nextText = next ?? '';
        if (_backendUrlController.text != nextText) {
          _backendUrlController.text = nextText;
        }
        if (_backendUrlError != null) {
          setState(() {
            _backendUrlError = null;
          });
        }
      }
    });

    final settings = ref.watch(appSettingsProvider);
    final settingsController = ref.read(appSettingsProvider.notifier);
    final authState = ref.watch(backendAuthProvider);
    final authController = ref.read(backendAuthProvider.notifier);
    final speech = ref.watch(speechProvider);
    final speechController = ref.read(speechProvider.notifier);
    final voicesAsync = ref.watch(availableSpeechVoicesProvider);
    final voices = voicesAsync.asData?.value ?? const <AvailableSpeechVoice>[];

    const gap = SizedBox(height: AppSpacing.md);
    final exitCallback = widget.onExit;

    final scaffold = AppScaffold(
      title: 'Settings',
      leading: exitCallback == null
          ? null
          : BackButton(onPressed: exitCallback),
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildAppearanceCard(settings, settingsController),
          gap,
          _buildSpeechCard(
            context: context,
            settings: settings,
            settingsController: settingsController,
            speech: speech,
            speechController: speechController,
            voices: voices,
          ),
          gap,
          _buildLiveAssistanceCard(context, settings, settingsController),
          gap,
          _buildBackendConnectionCard(context, settings, settingsController),
          gap,
          _buildBackendAuthCard(context, authState, authController),
          gap,
          _buildAboutAndResetCard(context, settingsController),
        ],
      ),
    );

    if (exitCallback == null) {
      return scaffold;
    }

    final allowsPop =
        widget.canPop ?? (Navigator.maybeOf(context)?.canPop() ?? false);
    return PopScope<Object?>(
      canPop: allowsPop,
      onPopInvokedWithResult: (bool didPop, Object? _) {
        if (!didPop) {
          exitCallback();
        }
      },
      child: scaffold,
    );
  }

  Widget _buildAppearanceCard(
    AppSettings settings,
    AppSettingsController controller,
  ) {
    return AppSectionCard(
      icon: Icons.palette_outlined,
      title: 'Appearance',
      subtitle: 'Choose how light or dark themes are applied.',
      child: _OptionGroup<ThemeMode>(
        selectedValue: settings.themeMode,
        onSelected: (mode) => unawaited(controller.setThemeMode(mode)),
        options: const [
          _SelectableOption(
            value: ThemeMode.system,
            label: 'System default',
            description: 'Matches your Android display setting',
          ),
          _SelectableOption(
            value: ThemeMode.light,
            label: 'Light',
            description: 'High-contrast light background',
          ),
          _SelectableOption(
            value: ThemeMode.dark,
            label: 'Dark',
            description: 'Low-glare dark background',
          ),
        ],
      ),
    );
  }

  Widget _buildSpeechCard({
    required BuildContext context,
    required AppSettings settings,
    required AppSettingsController settingsController,
    required SpeechState speech,
    required SpeechController speechController,
    required List<AvailableSpeechVoice> voices,
  }) {
    final isSpeaking = speech.isActive;
    final selectedLocaleLabel = _localeLabel(settings.speechPreferredLocale);
    final selectedVoiceLabel = _voiceLabel(settings.speechVoiceName, voices);

    return AppSectionCard(
      icon: Icons.record_voice_over_outlined,
      title: 'Voice & Speech',
      subtitle: 'Customize spoken speed, pitch, volume, and voice selection.',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _PickerRow(
            title: 'Speech language',
            valueLabel: selectedLocaleLabel,
            semanticHint: 'Opens speech language options',
            onTap: () => _pickLocale(context, settings, settingsController),
          ),
          const Divider(height: AppSpacing.md),
          _PickerRow(
            title: 'Voice',
            valueLabel: selectedVoiceLabel,
            semanticHint: 'Opens installed offline English voice options',
            onTap: () =>
                _pickVoice(context, settings, settingsController, voices),
          ),
          if (voices.isEmpty) ...[
            const SizedBox(height: AppSpacing.xs),
            Text(
              'Automatic offline English voice selection is active.',
              style: Theme.of(context).textTheme.bodySmall?.copyWith(
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
            ),
          ],
          const SizedBox(height: AppSpacing.md),
          _LabeledSlider(
            label: 'Speech rate',
            valueText: '${(settings.speechRate * 2).toStringAsFixed(2)}x',
            value: settings.speechRate,
            min: AppSettings.minSpeechRate,
            max: AppSettings.maxSpeechRate,
            divisions: 18,
            semanticFormatter: (v) => '${(v * 2).toStringAsFixed(2)}x',
            onChanged: (value) =>
                unawaited(settingsController.setSpeechRate(value)),
          ),
          _LabeledSlider(
            label: 'Speech pitch',
            valueText: settings.speechPitch.toStringAsFixed(2),
            value: settings.speechPitch,
            min: AppSettings.minSpeechPitch,
            max: AppSettings.maxSpeechPitch,
            divisions: 15,
            semanticFormatter: (v) => v.toStringAsFixed(2),
            onChanged: (value) =>
                unawaited(settingsController.setSpeechPitch(value)),
          ),
          _LabeledSlider(
            label: 'Speech volume',
            valueText: '${(settings.speechVolume * 100).round()}%',
            value: settings.speechVolume,
            min: AppSettings.minSpeechVolume,
            max: AppSettings.maxSpeechVolume,
            divisions: 10,
            semanticFormatter: (v) => '${(v * 100).round()}%',
            onChanged: (value) =>
                unawaited(settingsController.setSpeechVolume(value)),
          ),
          const SizedBox(height: AppSpacing.sm),
          if (speech.status == SpeechStatus.failed) ...[
            ErrorStateView(
              title: 'Speech test failed',
              message:
                  speech.errorMessage ??
                  'The description could not be read aloud.',
              retryLabel: 'Retry Test Voice',
              padding: const EdgeInsets.symmetric(vertical: AppSpacing.sm),
              onRetry: () => speechController.play(
                SettingsScreen.testSpeechSample,
                target: SpeechTarget.description,
                requestAudioFocus: !MediaQuery.accessibleNavigationOf(context),
              ),
            ),
            const SizedBox(height: AppSpacing.sm),
          ],
          PrimaryActionButton(
            label:
                speech.status == SpeechStatus.speaking ||
                    speech.status == SpeechStatus.paused
                ? 'Stop Voice Test'
                : 'Test Voice',
            icon:
                speech.status == SpeechStatus.speaking ||
                    speech.status == SpeechStatus.paused
                ? Icons.stop
                : Icons.volume_up_outlined,
            isLoading: speech.status == SpeechStatus.starting,
            loadingSemanticLabel: 'Starting speech test',
            semanticHint: isSpeaking
                ? 'Stops the voice sample'
                : 'Speaks a short sample using your saved voice settings',
            onPressed: isSpeaking
                ? speechController.stop
                : () => speechController.play(
                    SettingsScreen.testSpeechSample,
                    target: SpeechTarget.description,
                    requestAudioFocus: !MediaQuery.accessibleNavigationOf(
                      context,
                    ),
                  ),
          ),
          if (speech.status == SpeechStatus.starting) ...[
            const SizedBox(height: AppSpacing.sm),
            SecondaryActionButton(
              label: 'Stop Voice Test',
              icon: Icons.stop,
              semanticHint: 'Cancels the starting voice test',
              onPressed: speechController.stop,
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildLiveAssistanceCard(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
  ) {
    return AppSectionCard(
      icon: Icons.videocam_outlined,
      title: 'Live Assistance',
      subtitle: 'Adjust periodic camera sampling and TalkBack behavior.',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _PickerRow(
            title: 'Capture interval',
            valueLabel: '${settings.liveCaptureIntervalSeconds} seconds',
            semanticHint: 'Opens live capture interval options',
            onTap: () => _pickInterval(context, settings, controller),
          ),
          const Divider(height: AppSpacing.md),
          _PickerRow(
            title: 'Capture quality',
            valueLabel: _cameraQualityLabel(settings.liveCameraQuality),
            semanticHint: 'Opens live camera resolution options',
            onTap: () => _pickCameraQuality(context, settings, controller),
          ),
          const Divider(height: AppSpacing.md),
          _PickerRow(
            title: 'TalkBack audio focus',
            valueLabel: _audioFocusLabel(settings.liveSpeechAudioFocusPolicy),
            semanticHint: 'Opens audio focus options for live speech',
            onTap: () => _pickAudioFocusPolicy(context, settings, controller),
          ),
        ],
      ),
    );
  }

  String? _resolveEffectiveBaseUrl(AppSettings settings) {
    try {
      return settings.toApiConfig().normalizedBaseUrl;
    } on ArgumentError {
      return null;
    }
  }

  Widget _buildBackendConnectionCard(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
  ) {
    final theme = Theme.of(context);
    final effectiveUrl = _resolveEffectiveBaseUrl(settings);
    final urlHint = kReleaseMode
        ? 'https://api.example.com'
        : 'http://127.0.0.1:8000';

    return AppSectionCard(
      icon: Icons.dns_outlined,
      title: 'Backend Connection',
      subtitle: 'Configure the backend server URL used for analysis and session pairing.',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Semantics(
            liveRegion: true,
            label: effectiveUrl != null
                ? 'Effective URL: $effectiveUrl'
                : 'Effective URL: Not configured',
            child: ExcludeSemantics(
              child: Text(
                effectiveUrl != null
                    ? 'Effective URL: $effectiveUrl'
                    : 'Effective URL: Not configured (HTTPS required)',
                style: theme.textTheme.titleSmall,
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.xs),
          Text(
            settings.customApiBaseUrl != null
                ? 'Using saved custom backend URL.'
                : 'Using default configured backend URL.',
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          TextField(
            controller: _backendUrlController,
            keyboardType: TextInputType.url,
            autocorrect: false,
            enableSuggestions: false,
            enabled: !_isSavingBackendUrl,
            textInputAction: TextInputAction.done,
            onChanged: (_) {
              _isBackendUrlDirty = true;
              if (_backendUrlError != null) {
                setState(() {
                  _backendUrlError = null;
                });
              }
            },
            onSubmitted: (_) =>
                _isSavingBackendUrl ? null : _saveBackendUrl(controller),
            decoration: InputDecoration(
              labelText: 'Custom backend URL',
              hintText: urlHint,
              border: const OutlineInputBorder(),
              errorText: _backendUrlError,
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          PrimaryActionButton(
            label: 'Save URL',
            icon: Icons.save_outlined,
            isLoading: _isSavingBackendUrl,
            semanticHint: 'Validates and saves the custom backend URL',
            onPressed: _isSavingBackendUrl
                ? null
                : () => _saveBackendUrl(controller),
          ),
          const SizedBox(height: AppSpacing.sm),
          SecondaryActionButton(
            label: 'Clear URL',
            icon: Icons.restart_alt,
            semanticHint:
                'Clears the custom backend URL and restores the default URL',
            onPressed: _isSavingBackendUrl
                ? null
                : () => _clearBackendUrl(controller),
          ),
        ],
      ),
    );
  }

  Future<void> _saveBackendUrl(AppSettingsController controller) async {
    final messenger = ScaffoldMessenger.of(context);
    final raw = _backendUrlController.text;
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      await _clearBackendUrl(controller);
      return;
    }

    setState(() {
      _isSavingBackendUrl = true;
      _backendUrlError = null;
    });

    final saved = await controller.setCustomApiBaseUrl(trimmed);
    if (!mounted) return;

    if (!saved) {
      setState(() {
        _isSavingBackendUrl = false;
        _isBackendUrlDirty = true;
        _backendUrlError = kReleaseMode
            ? 'Enter a valid HTTPS backend URL (for example, https://api.example.com).'
            : 'Enter a valid HTTP or HTTPS backend URL (for example, http://127.0.0.1:8000).';
      });
      return;
    }

    final persisted = ref.read(appSettingsProvider).customApiBaseUrl;
    setState(() {
      _isSavingBackendUrl = false;
      _syncedCustomUrl = persisted;
      _isBackendUrlDirty = false;
      _backendUrlError = null;
      _backendUrlController.text = persisted ?? '';
    });
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(const SnackBar(content: Text('Backend URL saved.')));
  }

  Future<void> _clearBackendUrl(AppSettingsController controller) async {
    final messenger = ScaffoldMessenger.of(context);
    setState(() {
      _isSavingBackendUrl = true;
      _backendUrlError = null;
    });
    await controller.setCustomApiBaseUrl(null);
    if (!mounted) return;
    setState(() {
      _isSavingBackendUrl = false;
      _syncedCustomUrl = null;
      _isBackendUrlDirty = false;
      _backendUrlError = null;
      _backendUrlController.clear();
    });
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(content: Text('Backend URL restored to default.')),
      );
  }

  Widget _buildBackendAuthCard(
    BuildContext context,
    BackendAuthState authState,
    BackendAuthController authController,
  ) {
    final theme = Theme.of(context);
    final statusLabel = !authState.isInitialized
        ? 'Checking pairing status...'
        : authState.hasActiveSession
        ? 'Paired (active session)'
        : authState.hasPairingCredential
        ? 'Pairing credential saved'
        : 'Not paired';

    return AppSectionCard(
      icon: Icons.key_outlined,
      title: 'Backend Authentication',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Semantics(
            liveRegion: true,
            label: 'Pairing status: $statusLabel',
            child: ExcludeSemantics(
              child: Text(
                'Status: $statusLabel',
                style: theme.textTheme.titleSmall,
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.xs),
          Text(
            'Enter the backend pairing credential at runtime to obtain '
            'short-lived session tokens without storing permanent secrets in '
            'the app package.',
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              height: 1.4,
            ),
          ),
          if (authState.errorMessage != null) ...[
            const SizedBox(height: AppSpacing.sm),
            Semantics(
              liveRegion: true,
              child: Text(
                authState.errorMessage!,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                ),
              ),
            ),
          ],
          const SizedBox(height: AppSpacing.md),
          PrimaryActionButton(
            label: authState.hasPairingCredential
                ? 'Update Pairing Credential'
                : 'Set Pairing Credential',
            icon: Icons.vpn_key_outlined,
            isLoading: authState.isAuthenticating,
            semanticHint: 'Opens a secure dialog to verify and save the backend pairing credential',
            onPressed: authState.isAuthenticating
                ? null
                : () => _showPairingCredentialDialog(context, authController),
          ),
          if (authState.hasPairingCredential) ...[
            const SizedBox(height: AppSpacing.sm),
            SecondaryActionButton(
              label: 'Clear Pairing Credential',
              icon: Icons.delete_outline,
              semanticHint: 'Removes the saved backend pairing credential from secure storage',
              onPressed: authState.isAuthenticating
                  ? null
                  : () => _confirmClearPairing(context, authController),
            ),
          ],
        ],
      ),
    );
  }

  Future<void> _showPairingCredentialDialog(
    BuildContext context,
    BackendAuthController authController,
  ) async {
    final messenger = ScaffoldMessenger.of(context);
    final saved = await showDialog<bool>(
      context: context,
      builder: (_) => _PairingCredentialDialog(authController: authController),
    );
    if (saved == true && mounted) {
      messenger
        ..hideCurrentSnackBar()
        ..showSnackBar(
          const SnackBar(content: Text('Backend pairing credential saved.')),
        );
    }
  }

  Future<void> _confirmClearPairing(
    BuildContext context,
    BackendAuthController authController,
  ) async {
    final messenger = ScaffoldMessenger.of(context);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          scrollable: true,
          title: const Text('Clear pairing credential?'),
          content: const Text(
            'Analysis requests will stop authenticating until a new pairing '
            'credential is entered.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('Cancel'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                minimumSize: const Size(0, AppSpacing.minTouchTargetSize),
              ),
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('Clear'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !mounted) return;
    await authController.clearPairingCredential();
    if (!mounted) return;
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(content: Text('Backend pairing credential cleared.')),
      );
  }

  Widget _buildAboutAndResetCard(
    BuildContext context,
    AppSettingsController controller,
  ) {
    final theme = Theme.of(context);
    return AppSectionCard(
      icon: Icons.info_outline,
      title: 'About & Reset',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            SettingsScreen.appVersionLabel,
            style: theme.textTheme.titleSmall,
          ),
          const SizedBox(height: AppSpacing.xs),
          Text(
            'VisionAssist provides AI-assisted scene descriptions and relative '
            'depth estimates only. Relative depth does not measure physical '
            'distance. Do not rely on this app for obstacle avoidance or safe '
            'navigation.',
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              height: 1.4,
            ),
          ),
          const SizedBox(height: AppSpacing.md),
          SecondaryActionButton(
            label: 'View Onboarding Guide',
            icon: Icons.help_outline,
            semanticHint:
                'Opens the VisionAssist introduction and safety guide',
            onPressed: () => _openOnboarding(context),
          ),
          const SizedBox(height: AppSpacing.sm),
          SecondaryActionButton(
            label: 'Reset to Defaults',
            icon: Icons.restart_alt,
            semanticHint:
                'Resets appearance, speech, and live assistance settings',
            onPressed: () => _confirmReset(context, controller),
          ),
        ],
      ),
    );
  }

  void _openOnboarding(BuildContext context) {
    final callback = widget.onOpenOnboarding;
    if (callback != null) {
      callback();
      return;
    }
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(
          content: Text(
            'Onboarding guide will be available in a future update.',
          ),
        ),
      );
  }

  Future<void> _confirmReset(
    BuildContext context,
    AppSettingsController controller,
  ) async {
    final messenger = ScaffoldMessenger.of(context);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          scrollable: true,
          title: const Text('Reset settings to defaults?'),
          content: const Text(
            'This restores appearance, speech, and live assistance preferences '
            'to their default values.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('Cancel'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                minimumSize: const Size(0, AppSpacing.minTouchTargetSize),
              ),
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('Reset'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !mounted) return;
    await controller.resetToDefaults();
    if (!mounted) return;
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(content: Text('Settings reset to defaults.')),
      );
  }

  Future<void> _pickLocale(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
  ) async {
    final selected = await _showOptionDialog<String?>(
      context: context,
      title: 'Speech language',
      selectedValue: settings.speechPreferredLocale,
      options: const [
        _SelectableOption<String?>(
          value: null,
          label: 'Automatic (English)',
          description: 'Prefers en-IN, then en-US, then en-GB',
        ),
        _SelectableOption<String?>(
          value: 'en-IN',
          label: 'English (India) — en-IN',
        ),
        _SelectableOption<String?>(
          value: 'en-US',
          label: 'English (United States) — en-US',
        ),
        _SelectableOption<String?>(
          value: 'en-GB',
          label: 'English (United Kingdom) — en-GB',
        ),
      ],
    );
    if (selected != null && mounted) {
      await controller.setSpeechPreferredLocale(selected.value);
    }
  }

  Future<void> _pickVoice(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
    List<AvailableSpeechVoice> voices,
  ) async {
    final options = <_SelectableOption<String?>>[
      const _SelectableOption<String?>(
        value: null,
        label: 'Automatic (Best offline voice)',
        description: 'Selects highest quality installed offline English voice',
      ),
      for (final voice in voices)
        _SelectableOption<String?>(
          value: voice.name,
          label: voice.name,
          description: voice.locale,
        ),
    ];

    final selected = await _showOptionDialog<String?>(
      context: context,
      title: 'Voice',
      selectedValue: settings.speechVoiceName,
      options: options,
    );
    if (selected != null && mounted) {
      await controller.setSpeechVoiceName(selected.value);
    }
  }

  Future<void> _pickInterval(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
  ) async {
    final selected = await _showOptionDialog<int>(
      context: context,
      title: 'Capture interval',
      selectedValue: settings.liveCaptureIntervalSeconds,
      options: [
        for (final seconds in _intervalPresets)
          _SelectableOption<int>(
            value: seconds,
            label: seconds == 15
                ? '$seconds seconds (Default)'
                : '$seconds seconds',
          ),
      ],
    );
    if (selected != null && mounted) {
      await controller.setLiveCaptureIntervalSeconds(selected.value);
    }
  }

  Future<void> _pickCameraQuality(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
  ) async {
    final selected = await _showOptionDialog<CameraQuality>(
      context: context,
      title: 'Capture quality',
      selectedValue: settings.liveCameraQuality,
      options: const [
        _SelectableOption(
          value: CameraQuality.liveBalanced,
          label: 'Balanced (~480p)',
          description: 'Recommended for faster upload and CPU inference',
        ),
        _SelectableOption(
          value: CameraQuality.high,
          label: 'High',
          description: 'Higher detail with slower CPU analysis',
        ),
        _SelectableOption(
          value: CameraQuality.low,
          label: 'Low',
          description: 'Smallest upload size on slow connections',
        ),
      ],
    );
    if (selected != null && mounted) {
      await controller.setLiveCameraQuality(selected.value);
    }
  }

  Future<void> _pickAudioFocusPolicy(
    BuildContext context,
    AppSettings settings,
    AppSettingsController controller,
  ) async {
    final selected = await _showOptionDialog<LiveSpeechAudioFocusPolicy>(
      context: context,
      title: 'TalkBack audio focus',
      selectedValue: settings.liveSpeechAudioFocusPolicy,
      options: const [
        _SelectableOption(
          value: LiveSpeechAudioFocusPolicy.auto,
          label: 'Auto (Respect TalkBack)',
          description: 'Avoids audio ducking while TalkBack is active',
        ),
        _SelectableOption(
          value: LiveSpeechAudioFocusPolicy.always,
          label: 'Always request audio focus',
          description: 'Ducks background media on every live update',
        ),
        _SelectableOption(
          value: LiveSpeechAudioFocusPolicy.never,
          label: 'Never request audio focus',
          description: 'Speaks live updates without requesting audio focus',
        ),
      ],
    );
    if (selected != null && mounted) {
      await controller.setLiveSpeechAudioFocusPolicy(selected.value);
    }
  }

  Future<_DialogSelection<T>?> _showOptionDialog<T>({
    required BuildContext context,
    required String title,
    required T selectedValue,
    required List<_SelectableOption<T>> options,
  }) {
    return showDialog<_DialogSelection<T>>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          scrollable: true,
          title: Text(title),
          content: SizedBox(
            width: double.maxFinite,
            child: _OptionGroup<T>(
              selectedValue: selectedValue,
              options: options,
              onSelected: (value) =>
                  Navigator.of(dialogContext).pop(_DialogSelection<T>(value)),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(),
              child: const Text('Cancel'),
            ),
          ],
        );
      },
    );
  }

  static String _localeLabel(String? locale) {
    return switch (locale) {
      null || '' => 'Automatic (English)',
      'en-IN' => 'English (India) — en-IN',
      'en-US' => 'English (United States) — en-US',
      'en-GB' => 'English (United Kingdom) — en-GB',
      _ => locale,
    };
  }

  static String _voiceLabel(
    String? voiceName,
    List<AvailableSpeechVoice> voices,
  ) {
    if (voiceName == null || voiceName.isEmpty) {
      return 'Automatic (Best offline voice)';
    }
    for (final voice in voices) {
      if (voice.name == voiceName) {
        return '${voice.name} (${voice.locale})';
      }
    }
    return voiceName;
  }

  static String _cameraQualityLabel(CameraQuality quality) => switch (quality) {
    CameraQuality.liveBalanced => 'Balanced (~480p)',
    CameraQuality.high => 'High',
    CameraQuality.low => 'Low',
  };

  static String _audioFocusLabel(LiveSpeechAudioFocusPolicy policy) =>
      switch (policy) {
        LiveSpeechAudioFocusPolicy.auto => 'Auto (Respect TalkBack)',
        LiveSpeechAudioFocusPolicy.always => 'Always request audio focus',
        LiveSpeechAudioFocusPolicy.never => 'Never request audio focus',
      };
}

class _DialogSelection<T> {
  const _DialogSelection(this.value);

  final T value;
}

class _SelectableOption<T> {
  const _SelectableOption({
    required this.value,
    required this.label,
    this.description,
  });

  final T value;
  final String label;
  final String? description;
}

class _OptionGroup<T> extends StatelessWidget {
  const _OptionGroup({
    required this.selectedValue,
    required this.options,
    required this.onSelected,
  });

  final T selectedValue;
  final List<_SelectableOption<T>> options;
  final ValueChanged<T> onSelected;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (final option in options)
          Semantics(
            container: true,
            enabled: true,
            inMutuallyExclusiveGroup: true,
            checked: option.value == selectedValue,
            label: option.description != null
                ? '${option.label}. ${option.description}'
                : option.label,
            onTap: () => onSelected(option.value),
            excludeSemantics: true,
            child: InkWell(
              borderRadius: BorderRadius.circular(
                AppSpacing.buttonBorderRadius,
              ),
              onTap: () => onSelected(option.value),
              child: ConstrainedBox(
                constraints: const BoxConstraints(
                  minHeight: AppSpacing.minTouchTargetSize,
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: AppSpacing.xs,
                    vertical: AppSpacing.sm,
                  ),
                  child: Row(
                    children: [
                      Icon(
                        option.value == selectedValue
                            ? Icons.radio_button_checked
                            : Icons.radio_button_off,
                        color: option.value == selectedValue
                            ? colorScheme.primary
                            : colorScheme.onSurfaceVariant,
                      ),
                      const SizedBox(width: AppSpacing.sm),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              option.label,
                              style: theme.textTheme.bodyLarge,
                            ),
                            if (option.description != null)
                              Text(
                                option.description!,
                                style: theme.textTheme.bodySmall?.copyWith(
                                  color: colorScheme.onSurfaceVariant,
                                ),
                              ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}

class _PickerRow extends StatelessWidget {
  const _PickerRow({
    required this.title,
    required this.valueLabel,
    required this.semanticHint,
    required this.onTap,
  });

  final String title;
  final String valueLabel;
  final String semanticHint;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Semantics(
      container: true,
      button: true,
      enabled: true,
      label: title,
      value: valueLabel,
      hint: semanticHint,
      onTap: onTap,
      excludeSemantics: true,
      child: InkWell(
        borderRadius: BorderRadius.circular(AppSpacing.buttonBorderRadius),
        onTap: onTap,
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            minHeight: AppSpacing.minTouchTargetSize,
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: AppSpacing.xs),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(title, style: theme.textTheme.titleSmall),
                      const SizedBox(height: 2),
                      Text(
                        valueLabel,
                        style: theme.textTheme.bodyMedium?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
                Icon(
                  Icons.chevron_right,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _LabeledSlider extends StatelessWidget {
  const _LabeledSlider({
    required this.label,
    required this.valueText,
    required this.value,
    required this.min,
    required this.max,
    required this.divisions,
    required this.semanticFormatter,
    required this.onChanged,
  });

  final String label;
  final String valueText;
  final double value;
  final double min;
  final double max;
  final int divisions;
  final SemanticFormatterCallback semanticFormatter;
  final ValueChanged<double> onChanged;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return MergeSemantics(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(child: Text(label, style: theme.textTheme.titleSmall)),
              ExcludeSemantics(
                child: Text(
                  valueText,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: theme.colorScheme.primary,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
          Slider(
            value: value.clamp(min, max),
            min: min,
            max: max,
            divisions: divisions,
            semanticFormatterCallback: semanticFormatter,
            onChanged: onChanged,
          ),
        ],
      ),
    );
  }
}

class _PairingCredentialDialog extends StatefulWidget {
  const _PairingCredentialDialog({required this.authController});

  final BackendAuthController authController;

  @override
  State<_PairingCredentialDialog> createState() =>
      _PairingCredentialDialogState();
}

class _PairingCredentialDialogState extends State<_PairingCredentialDialog> {
  final TextEditingController _textController = TextEditingController();
  bool _obscure = true;
  bool _submitting = false;
  String? _inlineError;

  @override
  void dispose() {
    _textController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    final candidate = _textController.text.trim();
    if (candidate.isEmpty) {
      setState(() {
        _inlineError = 'Enter the pairing credential provided by your backend.';
      });
      return;
    }
    setState(() {
      _submitting = true;
      _inlineError = null;
    });
    try {
      await widget.authController.configurePairingCredential(candidate);
      if (mounted) {
        Navigator.of(context).pop(true);
      }
    } on ApiException catch (exc) {
      if (mounted) {
        setState(() {
          _submitting = false;
          _inlineError = exc.message;
        });
      }
    } on FormatException catch (exc) {
      if (mounted) {
        setState(() {
          _submitting = false;
          _inlineError = exc.message;
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _submitting = false;
          _inlineError = 'Could not verify pairing credential with backend.';
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      scrollable: true,
      title: const Text('Backend Pairing Credential'),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const Text(
            'Your credential is verified with the backend and stored '
            'in secure device storage.',
          ),
          const SizedBox(height: AppSpacing.md),
          TextField(
            controller: _textController,
            obscureText: _obscure,
            autocorrect: false,
            enableSuggestions: false,
            enabled: !_submitting,
            textInputAction: TextInputAction.done,
            onSubmitted: (_) => _submitting ? null : _submit(),
            decoration: InputDecoration(
              labelText: 'Pairing credential',
              border: const OutlineInputBorder(),
              errorText: _inlineError,
              suffixIcon: IconButton(
                constraints: const BoxConstraints(
                  minWidth: AppSpacing.minTouchTargetSize,
                  minHeight: AppSpacing.minTouchTargetSize,
                ),
                tooltip: _obscure ? 'Show credential' : 'Hide credential',
                icon: Icon(
                  _obscure
                      ? Icons.visibility_outlined
                      : Icons.visibility_off_outlined,
                ),
                onPressed: _submitting
                    ? null
                    : () => setState(() {
                        _obscure = !_obscure;
                      }),
              ),
            ),
          ),
        ],
      ),
      actions: [
        TextButton(
          onPressed: _submitting
              ? null
              : () => Navigator.of(context).pop(false),
          child: const Text('Cancel'),
        ),
        FilledButton(
          style: FilledButton.styleFrom(
            minimumSize: const Size(0, AppSpacing.minTouchTargetSize),
          ),
          onPressed: _submitting ? null : _submit,
          child: _submitting
              ? const SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Text('Verify & Save'),
        ),
      ],
    );
  }
}
