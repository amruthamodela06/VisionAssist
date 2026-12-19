import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/app/app.dart';
import 'package:vision_assist_app/core/config/api_config.dart';
import 'package:vision_assist_app/core/network/dio_client.dart';
import 'package:vision_assist_app/features/analysis/providers/analysis_providers.dart';
import 'package:vision_assist_app/features/analysis/providers/speech_controller.dart';
import 'package:vision_assist_app/features/history/data/history_image_store.dart';
import 'package:vision_assist_app/features/history/providers/analysis_history_providers.dart';
import 'package:vision_assist_app/features/image_acquisition/providers/image_acquisition_providers.dart';
import 'package:vision_assist_app/features/settings/providers/settings_providers.dart';

import '../image_acquisition/fakes.dart';
import 'analysis_fixtures.dart';

typedef _Reply = ResponseBody Function();

/// Answers each request with the next reply. Everything above HTTP is real.
class _BackendAdapter implements HttpClientAdapter {
  _BackendAdapter(this._replies);

  final List<_Reply> _replies;
  final List<String> requests = [];

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    requests.add('${options.method} ${options.path}');
    await requestStream?.drain<void>();
    return _replies.removeAt(0)();
  }

  @override
  void close({bool force = false}) {}
}

ResponseBody _json(
  Map<String, dynamic> body, {
  int statusCode = 200,
  Map<String, List<String>> headers = const {},
}) {
  return ResponseBody.fromString(
    jsonEncode(body),
    statusCode,
    headers: {
      Headers.contentTypeHeader: [Headers.jsonContentType],
      ...headers,
    },
  );
}

/// Runs the app from the home screen to the results, using the real router,
/// file checks, repository, and response parsing.
void main() {
  late Directory tempDir;
  late Directory historyDir;
  late FakeGalleryGateway gallery;
  late FakeSpeechGateway speech;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('visionassist_flow_test_');
    historyDir = Directory(
      '${tempDir.path}${Platform.pathSeparator}history_images',
    );
    final image = File('${tempDir.path}${Platform.pathSeparator}photo.jpg')
      ..writeAsBytesSync([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]);
    gallery = FakeGalleryGateway()..path = image.path;
    speech = FakeSpeechGateway();
  });

  tearDown(() {
    try {
      tempDir.deleteSync(recursive: true);
    } on FileSystemException {
      // Windows can briefly lock the image while the preview is loading it.
    }
  });

  /// Waits for real file access, which does not advance with `pump` alone.
  Future<void> waitFor(WidgetTester tester, Finder finder) async {
    for (var i = 0; i < 200 && finder.evaluate().isEmpty; i++) {
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 10)),
      );
      await tester.pump(const Duration(milliseconds: 20));
    }
    expect(finder, findsOneWidget);
  }

  Future<void> tapButton(WidgetTester tester, String label) async {
    await tester.ensureVisible(find.text(label));
    await tester.pump(const Duration(milliseconds: 400));
    await tester.tap(find.text(label));
    await tester.pump();
  }

  Future<_BackendAdapter> submitImage(
    WidgetTester tester,
    List<_Reply> replies,
  ) async {
    const config = ApiConfig();
    final adapter = _BackendAdapter(replies);
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          hasCompletedOnboardingProvider.overrideWithValue(true),
          apiConfigProvider.overrideWithValue(config),
          dioProvider.overrideWithValue(
            DioClientFactory.create(config, httpClientAdapter: adapter),
          ),
          galleryGatewayProvider.overrideWithValue(gallery),
          speechGatewayProvider.overrideWithValue(speech),
          historyImageStoreProvider.overrideWithValue(
            LocalHistoryImageStore(directoryResolver: () async => historyDir),
          ),
        ],
        child: const VisionAssistApp(),
      ),
    );
    await tester.pumpAndSettle();
    await tapButton(tester, 'Choose from Gallery');
    await waitFor(tester, find.text('Analyze Image'));
    await tapButton(tester, 'Analyze Image');
    return adapter;
  }

  testWidgets('goes from a gallery image to spoken results', (tester) async {
    final adapter = await submitImage(tester, [() => _json(successJson())]);
    await waitFor(tester, find.text('Objects (2)'));
    expect(adapter.requests, ['POST /analyze']);

    await tapButton(tester, 'Play Description');
    await tester.pump();
    expect(speech.calls.last, startsWith('speak: An electric transit bus'));
  });

  testWidgets('shows partial results when one module fails', (tester) async {
    await submitImage(tester, [
      () => _json(withModule(successJson(), 'depth_estimation')),
    ]);
    await waitFor(tester, find.text('Some details are missing'));
    expect(find.text('Objects (2)'), findsOneWidget);
    expect(find.text('Relative depth'), findsNothing);
  });

  testWidgets('explains a busy server and succeeds on retry', (tester) async {
    final adapter = await submitImage(tester, [
      () => _json(
        {
          'request_id': 'req-busy',
          'status': 'error',
          'error_code': 'service_busy',
          'message': 'Analysis service is currently busy.',
        },
        statusCode: 503,
        headers: {
          'retry-after': ['5'],
        },
      ),
      () => _json(successJson()),
    ]);
    await waitFor(tester, find.textContaining('Wait about 5 seconds'));

    await tapButton(tester, 'Try Again');
    await waitFor(tester, find.text('Objects (2)'));
    expect(adapter.requests, hasLength(2));
  });

  testWidgets('keeps the image after a network failure', (tester) async {
    await submitImage(tester, [
      () => throw const SocketException('Connection refused'),
    ]);
    await waitFor(tester, find.text('Analysis failed'));
    expect(find.text('Try Again'), findsOneWidget);
    expect(find.text('Discard Image'), findsOneWidget);
  });
}
