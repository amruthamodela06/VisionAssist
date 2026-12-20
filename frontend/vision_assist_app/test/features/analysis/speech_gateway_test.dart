import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:vision_assist_app/features/analysis/data/speech_gateway.dart';

class _RecordingFlutterTts extends FlutterTts {
  final List<({String text, bool focus})> recordedSpeaks = [];

  @override
  Future<dynamic> speak(String text, {bool focus = false}) async {
    recordedSpeaks.add((text: text, focus: focus));
    return 1;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel('flutter_tts');

  group('selectPreferredEnglishVoice', () {
    test('prefers installed offline en-IN voice with highest quality', () {
      final selected = selectPreferredEnglishVoice(<Map<String, String>>[
        {
          'name': 'en-in-network',
          'locale': 'en-IN',
          'quality': 'very high',
          'network_required': '1',
          'features': '',
        },
        {
          'name': 'en-in-missing',
          'locale': 'en-IN',
          'quality': 'very high',
          'network_required': '0',
          'features': 'notInstalled',
        },
        {
          'name': 'en-us-high',
          'locale': 'en-US',
          'quality': 'very high',
          'network_required': '0',
          'features': '',
        },
        {
          'name': 'en-in-low',
          'locale': 'en-IN',
          'quality': 'low',
          'network_required': '0',
          'features': '',
        },
        {
          'name': 'en-in-high',
          'locale': 'en-IN',
          'quality': 'high',
          'network_required': '0',
          'features': '',
        },
      ]);

      expect(selected, {'name': 'en-in-high', 'locale': 'en-IN'});
    });

    test('falls back to installed en-US or en-GB offline voice', () {
      final selected = selectPreferredEnglishVoice(<Map<String, String>>[
        {
          'name': 'hi-in-offline',
          'locale': 'hi-IN',
          'quality': 'high',
          'network_required': '0',
          'features': '',
        },
        {
          'name': 'en-gb-normal',
          'locale': 'en-GB',
          'quality': 'normal',
          'network_required': '0',
          'features': '',
        },
        {
          'name': 'en-us-high',
          'locale': 'en-US',
          'quality': 'high',
          'network_required': '0',
          'features': '',
        },
      ]);

      expect(selected, {'name': 'en-us-high', 'locale': 'en-US'});
    });

    test('returns null when no installed offline English voice exists', () {
      final selected = selectPreferredEnglishVoice(<Map<String, String>>[
        {
          'name': 'fr-fr',
          'locale': 'fr-FR',
          'quality': 'high',
          'network_required': '0',
          'features': '',
        },
        {
          'name': 'en-in-uninstalled',
          'locale': 'en-IN',
          'quality': 'high',
          'network_required': '0',
          'features': 'notInstalled',
        },
      ]);

      expect(selected, isNull);
    });

    test('prefers requested installed offline voice when available and falls back safely', () {
      const voices = <Map<String, String>>[
        {
          'name': 'en-in-high',
          'locale': 'en-IN',
          'quality': 'high',
          'network_required': '0',
          'features': '',
        },
        {
          'name': 'en-gb-custom',
          'locale': 'en-GB',
          'quality': 'normal',
          'network_required': '0',
          'features': '',
        },
      ];

      expect(
        selectPreferredEnglishVoice(voices, preferredVoiceName: 'en-gb-custom'),
        {'name': 'en-gb-custom', 'locale': 'en-GB'},
      );
      expect(
        selectPreferredEnglishVoice(
          voices,
          preferredVoiceName: 'missing-voice',
        ),
        {'name': 'en-in-high', 'locale': 'en-IN'},
      );
    });

    test(
      'lists deduplicated installed offline English voices in priority order',
      () {
        final voices = listAvailableOfflineEnglishVoices(<Map<String, String>>[
          {
            'name': 'fr-fr',
            'locale': 'fr-FR',
            'quality': 'very high',
            'network_required': '0',
            'features': '',
          },
          {
            'name': 'en-us-high',
            'locale': 'en-US',
            'quality': 'high',
            'network_required': '0',
            'features': '',
          },
          {
            'name': 'en-in-high',
            'locale': 'en-IN',
            'quality': 'high',
            'network_required': '0',
            'features': '',
          },
          {
            'name': 'en-in-high',
            'locale': 'en-IN',
            'quality': 'high',
            'network_required': '0',
            'features': '',
          },
          {
            'name': 'en-in-network',
            'locale': 'en-IN',
            'quality': 'very high',
            'network_required': '1',
            'features': '',
          },
        ]);

        expect(voices, const [
          AvailableSpeechVoice(name: 'en-in-high', locale: 'en-IN'),
          AvailableSpeechVoice(name: 'en-us-high', locale: 'en-US'),
        ]);
      },
    );
  });

  group('FlutterTtsSpeechGateway', () {
    late List<MethodCall> methodCalls;

    setUp(() {
      methodCalls = <MethodCall>[];
    });

    tearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
    });

    test(
      'configures preferred engine voice, audio properties, and handlers',
      () async {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, (call) async {
              methodCalls.add(call);
              return switch (call.method) {
                'getDefaultEngine' => 'com.google.android.tts',
                'isLanguageAvailable' => true,
                'isLanguageInstalled' => call.arguments == 'en-IN',
                'setLanguage' => 1,
                'getVoices' => <Map<String, String>>[
                  {
                    'name': 'en-in-x-ene-local',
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
                _ => 1,
              };
            });

        var started = 0;
        var completed = 0;
        var cancelled = 0;
        var errored = 0;

        final gateway = FlutterTtsSpeechGateway();
        await gateway.speak(
          'A bus is parked near the curb.',
          onStart: () => started++,
          onComplete: () => completed++,
          onCancel: () => cancelled++,
          onError: () => errored++,
        );

        expect(
          methodCalls.map((c) => c.method),
          containsAllInOrder([
            'getDefaultEngine',
            'isLanguageAvailable',
            'isLanguageInstalled',
            'setLanguage',
            'getVoices',
            'setVoice',
            'setSpeechRate',
            'setPitch',
            'setVolume',
            'speak',
          ]),
        );

        Future<void> dispatch(String method, [Object? arguments]) {
          return TestDefaultBinaryMessengerBinding
              .instance
              .defaultBinaryMessenger
              .handlePlatformMessage(
                channel.name,
                channel.codec.encodeMethodCall(MethodCall(method, arguments)),
                (_) {},
              );
        }

        await dispatch('speak.onStart');
        await dispatch('speak.onContinue');
        await dispatch('speak.onCancel');
        await dispatch('speak.onComplete');
        await dispatch('speak.onError', 'synth error');

        expect(started, 2);
        expect(cancelled, 1);
        expect(completed, 1);
        expect(errored, 1);
      },
    );

    test('throws SpeechException when setLanguage returns failure', () async {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            return switch (call.method) {
              'isLanguageAvailable' => true,
              'isLanguageInstalled' => true,
              'setLanguage' => 0,
              _ => null,
            };
          });

      final gateway = FlutterTtsSpeechGateway();
      await expectLater(
        () => gateway.speak('Hello', onComplete: () {}, onError: () {}),
        throwsA(isA<SpeechException>()),
      );
    });

    test(
      'honors explicit requestAudioFocus override over SpeechSettings default',
      () async {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, (call) async {
              methodCalls.add(call);
              return switch (call.method) {
                'isLanguageAvailable' => true,
                'isLanguageInstalled' => true,
                'setLanguage' => 1,
                'getVoices' => <Map<String, String>>[],
                'setSpeechRate' => 1,
                'setPitch' => 1,
                'setVolume' => 1,
                'speak' => 1,
                _ => 1,
              };
            });

        final recordingTts = _RecordingFlutterTts();
        final gateway = FlutterTtsSpeechGateway(tts: recordingTts);
        await gateway.speak(
          'Live update',
          requestAudioFocus: false,
          onComplete: () {},
          onError: () {},
        );
        await gateway.speak('Manual replay', onComplete: () {}, onError: () {});

        expect(recordingTts.recordedSpeaks, [
          (text: 'Live update', focus: false),
          (text: 'Manual replay', focus: true),
        ]);
      },
    );
  });

  group('FlutterTtsSpeechGateway callback isolation', () {
    late List<MethodCall> methodCalls;
    late int speakResult;
    late FlutterTtsSpeechGateway gateway;

    setUp(() {
      methodCalls = <MethodCall>[];
      speakResult = 1;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            methodCalls.add(call);
            return switch (call.method) {
              'isLanguageAvailable' => true,
              'isLanguageInstalled' => true,
              'getVoices' => <Map<String, String>>[],
              'speak' => speakResult,
              _ => 1,
            };
          });
      gateway = FlutterTtsSpeechGateway();
    });

    tearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
    });

    Future<void> dispatch(String method, [Object? arguments]) {
      return TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .handlePlatformMessage(
            channel.name,
            channel.codec.encodeMethodCall(MethodCall(method, arguments)),
            (_) {},
          );
    }

    Future<_UtteranceEvents> speak(String text) async {
      final events = _UtteranceEvents();
      await gateway.speak(
        text,
        onStart: () => events.log.add('start'),
        onComplete: () => events.log.add('complete'),
        onCancel: () => events.log.add('cancel'),
        onError: () => events.log.add('error'),
      );
      return events;
    }

    test('late onCancel from an interrupted utterance is ignored', () async {
      final first = await speak('First description');
      await dispatch('speak.onStart');
      await gateway.stop();

      final second = await speak('Second description');
      await dispatch('speak.onCancel'); // Late stop event of the first one.
      await dispatch('speak.onStart');
      await dispatch('speak.onComplete');

      expect(first.log, ['start']);
      expect(second.log, ['start', 'complete']);
    });

    test('late onError from an interrupted utterance is ignored', () async {
      final first = await speak('First description');
      await dispatch('speak.onStart');

      final second = await speak('Second description');
      await dispatch('speak.onError', 'Error from TextToSpeech (speak) - -2');
      await dispatch('speak.onStart');
      await dispatch('speak.onComplete');

      expect(first.log, ['start']);
      expect(second.log, ['start', 'complete']);
    });

    test(
      'late onComplete already in flight for the previous utterance is ignored',
      () async {
        final first = await speak('First description');
        await dispatch('speak.onStart');

        final second = await speak('Second description');
        await dispatch('speak.onComplete'); // First finished just before.
        await dispatch('speak.onStart');
        await dispatch('speak.onCancel');

        expect(first.log, ['start']);
        expect(second.log, ['start', 'cancel']);
      },
    );

    test(
      'ignores start and stop of an utterance flushed before it started',
      () async {
        final first = await speak('First description');
        final second = await speak('Second description');

        // The engine began the first utterance, then the flush stopped it.
        await dispatch('speak.onStart');
        await dispatch('speak.onCancel');
        await dispatch('speak.onStart');
        await dispatch('speak.onComplete');

        expect(first.log, isEmpty);
        expect(second.log, ['start', 'complete']);
      },
    );

    test(
      'ignores the stop of an utterance flushed without ever starting',
      () async {
        final first = await speak('First description');
        final second = await speak('Second description');

        await dispatch('speak.onCancel'); // Android: onStop(interrupted=false).
        await dispatch('speak.onStart');
        await dispatch('speak.onError', 'synthesis failed');

        expect(first.log, isEmpty);
        expect(second.log, ['start', 'error']);
      },
    );

    test('isolates several rapid replays in order', () async {
      final first = await speak('One');
      await dispatch('speak.onStart');
      final second = await speak('Two');
      final third = await speak('Three');

      await dispatch('speak.onCancel'); // First stopped.
      await dispatch('speak.onCancel'); // Second flushed before starting.
      await dispatch('speak.onStart');
      await dispatch('speak.onComplete');

      expect(first.log, ['start']);
      expect(second.log, isEmpty);
      expect(third.log, ['start', 'complete']);
    });

    test(
      'delivers every event of consecutive utterances that finished in turn',
      () async {
        final first = await speak('First description');
        await dispatch('speak.onStart');
        await dispatch('speak.onComplete');

        final second = await speak('Second description');
        await dispatch('speak.onStart');
        await dispatch('speak.onCancel');

        final third = await speak('Third description');
        await dispatch('speak.onStart');
        await dispatch('speak.onError', 'synthesis failed');

        expect(first.log, ['start', 'complete']);
        expect(second.log, ['start', 'cancel']);
        expect(third.log, ['start', 'error']);
      },
    );

    test('pause ends the utterance and resume starts a fresh one', () async {
      final first = await speak('Long description');
      await dispatch('speak.onStart');
      await dispatch('speak.onPause');

      final resumed = await speak('Long description');
      await dispatch('speak.onContinue');
      await dispatch('speak.onComplete');

      expect(first.log, ['start']);
      expect(resumed.log, ['start', 'complete']);
    });

    test(
      'recovers when the engine drops the stop event of a replaced utterance',
      () async {
        final first = await speak('First description');
        await dispatch('speak.onStart');

        final second = await speak('Second description');
        // No terminal event for the first one: the second start must not be
        // swallowed, or speech would stay stuck in "starting".
        await dispatch('speak.onStart');
        await dispatch('speak.onComplete');

        expect(first.log, ['start']);
        expect(second.log, ['start', 'complete']);
      },
    );

    test('keeps delivering events to the playing utterance when a replay fails '
        'to queue', () async {
      final first = await speak('First description');
      await dispatch('speak.onStart');

      speakResult = 0;
      final second = _UtteranceEvents();
      await expectLater(
        () => gateway.speak(
          'Second description',
          onStart: () => second.log.add('start'),
          onComplete: () => second.log.add('complete'),
          onError: () => second.log.add('error'),
        ),
        throwsA(isA<SpeechException>()),
      );
      await dispatch('speak.onComplete');

      expect(first.log, ['start', 'complete']);
      expect(second.log, isEmpty);
    });

    test('configures the engine and its handlers only once', () async {
      await speak('First description');
      await speak('Second description');

      expect(methodCalls.where((c) => c.method == 'setLanguage'), hasLength(1));
      expect(methodCalls.where((c) => c.method == 'speak'), hasLength(2));
    });
  });

  group('FlutterTtsSpeechGateway English locale fallback', () {
    late List<MethodCall> methodCalls;

    tearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
    });

    /// Mocks an engine that supports only [supportedLocales] (as reported by
    /// isLanguageAvailable and setLanguage).
    void mockEngine({
      required Set<String> supportedLocales,
      List<Map<String, String>> voices = const [],
      List<String> languages = const [],
    }) {
      methodCalls = <MethodCall>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (call) async {
            methodCalls.add(call);
            return switch (call.method) {
              'isLanguageAvailable' => supportedLocales.contains(
                call.arguments,
              ),
              'isLanguageInstalled' => supportedLocales.contains(
                call.arguments,
              ),
              'setLanguage' =>
                supportedLocales.contains(call.arguments) ? 1 : 0,
              'getVoices' => voices,
              'getLanguages' => languages,
              _ => 1,
            };
          });
    }

    List<Object?> languagesSet() => [
      for (final call in methodCalls)
        if (call.method == 'setLanguage') call.arguments,
    ];

    Future<void> speakOnce() => FlutterTtsSpeechGateway().speak(
      'Hello',
      onComplete: () {},
      onError: () {},
    );

    test(
      'uses an installed en-AU voice when no preferred locale exists',
      () async {
        mockEngine(
          supportedLocales: {'en-AU'},
          voices: const [
            {
              'name': 'en-au-x-afh-local',
              'locale': 'en-AU',
              'quality': 'high',
              'network_required': '0',
              'features': '',
            },
          ],
        );

        await speakOnce();

        expect(languagesSet(), ['en-AU']);
        expect(methodCalls.map((c) => c.method), contains('speak'));
      },
    );

    test('uses a bare "en" language reported by the engine', () async {
      mockEngine(supportedLocales: {'en'}, languages: const ['fr-FR', 'en']);

      await speakOnce();

      expect(languagesSet(), ['en']);
    });

    test('normalizes underscore locales such as en_CA', () async {
      mockEngine(supportedLocales: {'en-CA'}, languages: const ['en_CA']);

      await speakOnce();

      expect(languagesSet(), ['en-CA']);
    });

    test('skips fallback locales the engine rejects', () async {
      mockEngine(
        supportedLocales: {'en-NZ'},
        languages: const ['en-AU', 'en-NZ'],
      );

      await speakOnce();

      expect(languagesSet(), ['en-NZ']);
    });

    test('keeps the configured preference order ahead of fallbacks', () async {
      mockEngine(
        supportedLocales: {'en-AU', 'en-US', 'en-GB'},
        languages: const ['en-AU', 'en-GB', 'en-US'],
      );

      await speakOnce();

      // en-IN is unavailable, so the next preferred locale wins; the
      // engine's language list is not consulted.
      expect(languagesSet(), ['en-US']);
      expect(methodCalls.map((c) => c.method), isNot(contains('getLanguages')));
    });

    test(
      'honors custom preferred locales before other English locales',
      () async {
        mockEngine(
          supportedLocales: {'en-AU', 'en-IE'},
          languages: const ['en-AU', 'en-IE'],
        );

        await FlutterTtsSpeechGateway(
          settings: const SpeechSettings(preferredLocales: ['en-IE']),
        ).speak('Hello', onComplete: () {}, onError: () {});

        expect(languagesSet(), ['en-IE']);
      },
    );

    test('still reports missing English when none is installed', () async {
      mockEngine(
        supportedLocales: {'fr-FR', 'hi-IN'},
        languages: const ['fr-FR', 'hi-IN'],
      );

      await expectLater(
        speakOnce,
        throwsA(
          isA<SpeechException>().having(
            (e) => e.message,
            'message',
            contains('English speech is not installed'),
          ),
        ),
      );
      expect(languagesSet(), isEmpty);
    });

    test(
      'reports speech unavailable when English exists but is rejected',
      () async {
        methodCalls = <MethodCall>[];
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, (call) async {
              methodCalls.add(call);
              return switch (call.method) {
                'isLanguageAvailable' => call.arguments == 'en-AU',
                'isLanguageInstalled' => true,
                'setLanguage' => 0,
                'getVoices' => <Map<String, String>>[],
                'getLanguages' => ['en-AU'],
                _ => 1,
              };
            });

        await expectLater(
          speakOnce,
          throwsA(
            isA<SpeechException>().having(
              (e) => e.message,
              'message',
              contains('Speech is not available'),
            ),
          ),
        );
        expect(languagesSet(), ['en-AU']);
      },
    );
  });
}

/// Records which callbacks one utterance received, in order.
class _UtteranceEvents {
  final List<String> log = <String>[];
}
