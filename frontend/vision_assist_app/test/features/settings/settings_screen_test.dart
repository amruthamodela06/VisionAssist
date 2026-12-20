import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:vision_assist_app/core/constants/app_spacing.dart';
import 'package:vision_assist_app/core/errors/api_exceptions.dart';
import 'package:vision_assist_app/core/theme/app_theme.dart';
import 'package:vision_assist_app/features/analysis/data/speech_gateway.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/auth/data/auth_repository.dart';
import 'package:vision_assist_app/features/auth/data/secure_credential_store.dart';
import 'package:vision_assist_app/features/auth/providers/backend_auth_provider.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';
import 'package:vision_assist_app/features/live_assistance/providers/live_capture_config.dart';
import 'package:vision_assist_app/features/settings/providers/settings_providers.dart';
import 'package:vision_assist_app/features/settings/settings_screen.dart';

import '../analysis/analysis_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late FakeSpeechGateway speechGateway;
  late SharedPreferences prefs;

  setUp(() async {
    SharedPreferences.setMockInitialValues(<String, Object>{});
    prefs = await SharedPreferences.getInstance();
    speechGateway = FakeSpeechGateway();
  });

  Future<ProviderContainer> pumpSettings(
    WidgetTester tester, {
    VoidCallback? onOpenOnboarding,
    double textScale = 1.0,
    ThemeData? theme,
    List<AvailableSpeechVoice> voices = const [
      AvailableSpeechVoice(name: 'en-in-high', locale: 'en-IN'),
      AvailableSpeechVoice(name: 'en-us-high', locale: 'en-US'),
    ],
  }) async {
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          speechGatewayProvider.overrideWithValue(speechGateway),
          availableSpeechVoicesProvider.overrideWith((ref) async => voices),
        ],
        child: MaterialApp(
          theme: theme ?? AppTheme.lightTheme,
          home: SettingsScreen(onOpenOnboarding: onOpenOnboarding),
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context)
                .copyWith(textScaler: TextScaler.linear(textScale)),
            child: child!,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    return ProviderScope.containerOf(
      tester.element(find.byType(SettingsScreen)),
    );
  }

  Future<void> scrollAndTap(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await tester.pumpAndSettle();
    await tester.tap(finder);
    await tester.pumpAndSettle();
  }

  testWidgets('renders all settings sections and updates preferences cleanly', (
    WidgetTester tester,
  ) async {
    final container = await pumpSettings(tester);

    expect(find.text('Appearance'), findsOneWidget);
    expect(find.text('Voice & Speech'), findsOneWidget);
    expect(find.text('Live Assistance'), findsOneWidget);
    expect(find.text('Backend Connection'), findsOneWidget);
    expect(find.text('About & Reset'), findsOneWidget);
    expect(find.text(SettingsScreen.appVersionLabel), findsOneWidget);

    // Theme switch persists cleanly.
    await scrollAndTap(tester, find.text('Dark'));
    expect(container.read(themeModeProvider), ThemeMode.dark);

    // Locale and installed voice selection.
    await scrollAndTap(tester, find.text('Speech language'));
    await tester.tap(find.text('English (United States) — en-US'));
    await tester.pumpAndSettle();
    expect(
      container.read(speechSettingsProvider).preferredLocales.first,
      'en-US',
    );

    await scrollAndTap(tester, find.text('Voice'));
    await tester.tap(find.text('en-us-high'));
    await tester.pumpAndSettle();
    expect(
      container.read(speechSettingsProvider).preferredVoiceName,
      'en-us-high',
    );

    // Live Assistance interval, quality, and TalkBack audio focus.
    await scrollAndTap(tester, find.text('Capture interval'));
    await tester.tap(find.text('30 seconds'));
    await tester.pumpAndSettle();
    expect(
      container.read(liveCaptureConfigProvider).captureInterval,
      const Duration(seconds: 30),
    );

    await scrollAndTap(tester, find.text('Capture quality'));
    await tester.tap(find.text('High'));
    await tester.pumpAndSettle();
    expect(
      container.read(liveCaptureConfigProvider).cameraQuality,
      CameraQuality.high,
    );

    await scrollAndTap(tester, find.text('TalkBack audio focus'));
    await tester.tap(find.text('Never request audio focus'));
    await tester.pumpAndSettle();
    expect(
      container.read(liveCaptureConfigProvider).speechAudioFocusPolicy,
      LiveSpeechAudioFocusPolicy.never,
    );
  });

  testWidgets('Test Voice plays sample and surfaces TTS errors safely', (
    WidgetTester tester,
  ) async {
    await pumpSettings(tester);

    await scrollAndTap(tester, find.text('Test Voice'));
    expect(
      speechGateway.calls,
      contains('speak: ${SettingsScreen.testSpeechSample}'),
    );
    expect(find.text('Stop Voice Test'), findsOneWidget);

    speechGateway.complete!();
    await tester.pumpAndSettle();
    expect(find.text('Test Voice'), findsOneWidget);

    // TTS failure renders ErrorStateView without crashing.
    speechGateway.error = const SpeechException('No voice installed.');
    await scrollAndTap(tester, find.text('Test Voice'));
    expect(find.text('Speech test failed'), findsOneWidget);
    expect(find.text('No voice installed.'), findsOneWidget);
  });

  testWidgets(
    'Stop Voice Test stays clickable while starting and voice query does not clobber TTS callbacks',
    (WidgetTester tester) async {
      const channel = MethodChannel('flutter_tts');
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            return switch (call.method) {
              'getDefaultEngine' => 'com.google.android.tts',
              'isLanguageAvailable' => true,
              'isLanguageInstalled' => true,
              'setLanguage' => 1,
              'getVoices' => <Map<String, String>>[
                {
                  'name': 'en-in-high',
                  'locale': 'en-IN',
                  'quality': 'high',
                  'network_required': '0',
                  'features': '',
                },
              ],
              'setVoice' => 1,
              'setSpeechRate' => 1,
              'setPitch' => 1,
              'setVolume' => 1,
              'speak' => 1,
              'stop' => 1,
              _ => 1,
            };
          });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, null);
      });

      Future<void> dispatchTtsEvent(String method) {
        return TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .handlePlatformMessage(
              channel.name,
              channel.codec.encodeMethodCall(MethodCall(method, true)),
              (_) {},
            );
      }

      // Use real speechGatewayProvider + availableSpeechVoicesProvider together.
      await tester.pumpWidget(
        ProviderScope(
          overrides: [sharedPreferencesProvider.overrideWithValue(prefs)],
          child: MaterialApp(
            theme: AppTheme.lightTheme,
            home: const SettingsScreen(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.ensureVisible(find.text('Test Voice'));
      await tester.pump();
      await tester.tap(find.text('Test Voice'));
      await tester.pump();

      // Even while SpeechStatus.starting, an enabled Stop Voice Test button exists.
      expect(find.text('Stop Voice Test'), findsOneWidget);

      await dispatchTtsEvent('speak.onStart');
      await tester.pump();
      expect(find.text('Stop Voice Test'), findsOneWidget);

      await dispatchTtsEvent('speak.onComplete');
      await tester.pump();
      expect(find.text('Stop Voice Test'), findsNothing);
      expect(find.text('Test Voice'), findsOneWidget);

      // Tapping Stop Voice Test while starting cancels cleanly back to Test Voice.
      await tester.tap(find.text('Test Voice'));
      await tester.pump();
      expect(find.text('Stop Voice Test'), findsOneWidget);
      await tester.tap(find.text('Stop Voice Test'));
      await tester.pump();
      expect(find.text('Stop Voice Test'), findsNothing);
      expect(find.text('Test Voice'), findsOneWidget);
    },
  );

  testWidgets(
    'supports onboarding navigation, confirmation reset, and large text scaling',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(360, 640);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);

      var onboardingOpened = 0;
      final container = await pumpSettings(
        tester,
        textScale: 2.5,
        theme: AppTheme.darkTheme,
        onOpenOnboarding: () => onboardingOpened++,
      );
      expect(tester.takeException(), isNull);

      await container
          .read(appSettingsProvider.notifier)
          .setThemeMode(ThemeMode.light);
      await tester.pumpAndSettle();

      // Onboarding shortcut works cleanly.
      await scrollAndTap(tester, find.text('View Onboarding Guide'));
      expect(onboardingOpened, 1);

      // Cancel reset preserves settings; Reset restores defaults.
      await scrollAndTap(tester, find.text('Reset to Defaults'));
      expect(find.text('Reset settings to defaults?'), findsOneWidget);
      await tester.tap(find.text('Cancel'));
      await tester.pumpAndSettle();
      expect(container.read(themeModeProvider), ThemeMode.light);

      await scrollAndTap(tester, find.text('Reset to Defaults'));
      await tester.tap(find.text('Reset'));
      await tester.pumpAndSettle();
      expect(container.read(themeModeProvider), ThemeMode.system);
      expect(find.text('Settings reset to defaults.'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Primary and secondary buttons stay >= minTouchTargetSize.
      final testVoiceSize = tester.getSize(
        find.widgetWithText(FilledButton, 'Test Voice'),
      );
      expect(
        testVoiceSize.height,
        greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
      );
      final resetSize = tester.getSize(
        find.widgetWithText(OutlinedButton, 'Reset to Defaults'),
      );
      expect(
        resetSize.height,
        greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
      );
    },
  );

  testWidgets(
    'exposes single merged slider semantics nodes and avoids TalkBack audio focus conflict',
    (WidgetTester tester) async {
      final handle = tester.ensureSemantics();
      try {
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              sharedPreferencesProvider.overrideWithValue(prefs),
              speechGatewayProvider.overrideWithValue(speechGateway),
              availableSpeechVoicesProvider.overrideWith(
                (ref) async => const <AvailableSpeechVoice>[],
              ),
            ],
            child: MaterialApp(
              theme: AppTheme.lightTheme,
              home: const SettingsScreen(),
              builder: (context, child) => MediaQuery(
                data: MediaQuery.of(context)
                    .copyWith(accessibleNavigation: true),
                child: child!,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final voiceHeader = tester.getSemantics(find.text('Voice & Speech'));
        expect(voiceHeader.flagsCollection.isHeader, isTrue);
        expect(voiceHeader.label, 'Voice & Speech');

        final rateSlider = tester
            .getSemantics(find.bySemanticsLabel('Speech rate'))
            .getSemanticsData();
        expect(rateSlider.flagsCollection.isSlider, isTrue);
        expect(rateSlider.value, '1.00x');

        final pitchSlider = tester
            .getSemantics(find.bySemanticsLabel('Speech pitch'))
            .getSemanticsData();
        expect(pitchSlider.flagsCollection.isSlider, isTrue);
        expect(pitchSlider.value, '1.00');

        final volumeSlider = tester
            .getSemantics(find.bySemanticsLabel('Speech volume'))
            .getSemanticsData();
        expect(volumeSlider.flagsCollection.isSlider, isTrue);
        expect(volumeSlider.value, '100%');

        await scrollAndTap(tester, find.text('Test Voice'));
        expect(speechGateway.focusCalls, [false]);
      } finally {
        handle.dispose();
      }
    },
  );

  testWidgets(
    'shows accessible BackButton wired to onExit and dismisses dialog before exit',
    (WidgetTester tester) async {
      final handle = tester.ensureSemantics();
      try {
        // Standalone screen without onExit omits BackButton.
        await pumpSettings(tester);
        expect(find.byType(BackButton), findsNothing);

        var exitCount = 0;
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              sharedPreferencesProvider.overrideWithValue(prefs),
              speechGatewayProvider.overrideWithValue(speechGateway),
              availableSpeechVoicesProvider.overrideWith(
                (ref) async => const <AvailableSpeechVoice>[],
              ),
            ],
            child: MaterialApp(
              theme: AppTheme.lightTheme,
              home: SettingsScreen(onExit: () => exitCount++),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final backButton = find.byType(BackButton);
        expect(backButton, findsOneWidget);
        final backSize = tester.getSize(backButton);
        expect(
          backSize.width,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );
        expect(
          backSize.height,
          greaterThanOrEqualTo(AppSpacing.minTouchTargetSize),
        );
        expect(tester.getSemantics(backButton).label, contains('Back'));

        await tester.tap(backButton);
        await tester.pumpAndSettle();
        expect(exitCount, 1);

        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
        expect(exitCount, 2);

        await scrollAndTap(tester, find.text('Reset to Defaults'));
        expect(find.text('Reset settings to defaults?'), findsOneWidget);

        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
        expect(find.text('Reset settings to defaults?'), findsNothing);
        expect(exitCount, 2);
      } finally {
        handle.dispose();
      }
    },
  );

  testWidgets(
    'configures and clears backend pairing credential securely in Settings',
    (WidgetTester tester) async {
      final credentialStore = MemorySecureCredentialStore();
      final fakeAuthRepo = _FakeSettingsAuthRepository();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            sharedPreferencesProvider.overrideWithValue(prefs),
            speechGatewayProvider.overrideWithValue(speechGateway),
            availableSpeechVoicesProvider.overrideWith(
              (ref) async => const <AvailableSpeechVoice>[],
            ),
            secureCredentialStoreProvider.overrideWithValue(credentialStore),
            authRepositoryProvider.overrideWithValue(fakeAuthRepo),
          ],
          child: MaterialApp(
            theme: AppTheme.lightTheme,
            home: const SettingsScreen(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Backend Authentication'), findsOneWidget);
      expect(find.text('Status: Not paired'), findsOneWidget);

      await scrollAndTap(tester, find.text('Set Pairing Credential'));
      expect(find.text('Backend Pairing Credential'), findsOneWidget);

      // Invalid credential shows inline error and does not persist.
      final dialogField = find.descendant(
        of: find.byType(AlertDialog),
        matching: find.byType(TextField),
      );
      await tester.enterText(dialogField, 'wrong-credential');
      await tester.tap(find.text('Verify & Save'));
      await tester.pumpAndSettle();
      expect(find.text('Invalid pairing credential.'), findsOneWidget);
      expect(await credentialStore.readPairingCredential(), isNull);

      // Valid credential persists in secure store and transitions UI status.
      await tester.enterText(dialogField, 'super-secret-pairing-key');
      await tester.tap(find.text('Verify & Save'));
      await tester.pumpAndSettle();

      expect(find.text('Backend Pairing Credential'), findsNothing);
      expect(
        await credentialStore.readPairingCredential(),
        'super-secret-pairing-key',
      );
      expect(find.text('super-secret-pairing-key'), findsNothing);
      expect(find.text('Status: Paired (active session)'), findsOneWidget);
      expect(find.text('Update Pairing Credential'), findsOneWidget);
      expect(find.text('Clear Pairing Credential'), findsOneWidget);

      // Clear pairing credential removes it from secure storage.
      await scrollAndTap(tester, find.text('Clear Pairing Credential'));
      expect(find.text('Clear pairing credential?'), findsOneWidget);
      await tester.tap(find.text('Clear'));
      await tester.pumpAndSettle();

      expect(await credentialStore.readPairingCredential(), isNull);
      expect(find.text('Status: Not paired'), findsOneWidget);
    },
  );

  testWidgets(
    'displays, validates, saves, and clears custom backend URL without losing edits on rebuild',
    (WidgetTester tester) async {
      final container = await pumpSettings(tester);

      expect(find.text('Backend Connection'), findsOneWidget);
      expect(find.text('Effective URL: http://10.0.2.2:8000'), findsOneWidget);

      final urlField = find.widgetWithText(TextField, 'Custom backend URL');
      expect(urlField, findsOneWidget);

      // Unsaved edits must survive unrelated provider rebuilds (e.g. theme change).
      await tester.enterText(urlField, 'http://127.0.0.1:8000/');
      await tester.pump();
      await scrollAndTap(tester, find.text('Dark'));
      expect(container.read(themeModeProvider), ThemeMode.dark);
      expect(
        tester.widget<TextField>(urlField).controller?.text,
        'http://127.0.0.1:8000/',
      );

      // Saving valid URL normalizes trailing slash, persists, and updates apiConfigProvider.
      await scrollAndTap(tester, find.text('Save URL'));
      expect(find.text('Backend URL saved.'), findsOneWidget);
      expect(
        container.read(appSettingsProvider).customApiBaseUrl,
        'http://127.0.0.1:8000',
      );
      expect(
        container.read(apiConfigProvider).normalizedBaseUrl,
        'http://127.0.0.1:8000',
      );
      expect(find.text('Effective URL: http://127.0.0.1:8000'), findsOneWidget);
      expect(
        prefs.getString('settings.custom_api_base_url'),
        'http://127.0.0.1:8000',
      );

      // Invalid URL shows inline validation error and preserves last valid override.
      await tester.enterText(urlField, 'ftp://invalid-host');
      await tester.pump();
      await scrollAndTap(tester, find.text('Save URL'));
      expect(
        find.textContaining('Enter a valid HTTP or HTTPS backend URL'),
        findsOneWidget,
      );
      expect(
        container.read(appSettingsProvider).customApiBaseUrl,
        'http://127.0.0.1:8000',
      );

      // Clearing removes custom override and restores default configured URL.
      await scrollAndTap(tester, find.text('Clear URL'));
      expect(find.text('Backend URL restored to default.'), findsOneWidget);
      expect(container.read(appSettingsProvider).customApiBaseUrl, isNull);
      expect(
        container.read(apiConfigProvider).normalizedBaseUrl,
        'http://10.0.2.2:8000',
      );
      expect(find.text('Effective URL: http://10.0.2.2:8000'), findsOneWidget);
      expect(tester.widget<TextField>(urlField).controller?.text, isEmpty);
      expect(prefs.getString('settings.custom_api_base_url'), isNull);
    },
  );
}

class _FakeSettingsAuthRepository implements AuthRepository {
  @override
  Future<AuthSessionToken> createSession({
    required String pairingCredential,
    String? deviceId,
  }) async {
    if (pairingCredential != 'super-secret-pairing-key') {
      throw const HttpApiException(
        statusCode: 401,
        errorCode: 'unauthorized',
        message: 'Invalid pairing credential.',
      );
    }
    return AuthSessionToken(
      token: 'jwt-session-token',
      expiresAt: DateTime.now().toUtc().add(const Duration(minutes: 15)),
    );
  }
}
