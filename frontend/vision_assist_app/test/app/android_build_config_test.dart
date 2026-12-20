// Guards the Android release settings reviewed in RISK-007 (#92).
@TestOn('vm')
library;

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

/// Google Play's current target API level for new apps and updates.
/// https://developer.android.com/google/play/requirements/target-sdk
const playRequiredTargetSdk = 36;

void main() {
  // `flutter test` runs from the package root.
  final appGradle = File('android/app/build.gradle.kts').readAsStringSync();
  final gradleProperties = File('android/gradle.properties').readAsStringSync();

  int intSetting(String name) {
    final match = RegExp(
      '^\\s*$name\\s*=\\s*(\\S+)\\s*\$',
      multiLine: true,
    ).firstMatch(appGradle);
    expect(match, isNotNull, reason: '$name is not set in build.gradle.kts');
    final value = int.tryParse(match!.group(1)!);
    expect(
      value,
      isNotNull,
      reason:
          '$name must be a fixed number, not "${match.group(1)}", so builds '
          'do not depend on the local Flutter SDK defaults',
    );
    return value!;
  }

  String? property(String name) => RegExp(
    '^${RegExp.escape(name)}=(.*)\$',
    multiLine: true,
  ).firstMatch(gradleProperties)?.group(1)?.trim();

  test('pins minSdk and targetSdk instead of Flutter SDK defaults', () {
    final minSdk = intSetting('minSdk');
    final targetSdk = intSetting('targetSdk');
    final compileSdk = intSetting('compileSdk');

    expect(targetSdk, greaterThanOrEqualTo(playRequiredTargetSdk));
    expect(compileSdk, greaterThanOrEqualTo(targetSdk));
    // The highest minSdk among the app's Android plugins.
    expect(minSdk, greaterThanOrEqualTo(24));
    expect(minSdk, lessThan(targetSdk));
  });

  test('uses a final application id rather than a template placeholder', () {
    final match = RegExp(r'applicationId\s*=\s*"([^"]+)"')
        .firstMatch(appGradle);
    expect(match, isNotNull);
    final applicationId = match!.group(1)!;

    expect(applicationId, isNot(startsWith('com.example')));
    expect(
      applicationId,
      matches(RegExp(r'^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$')),
    );
    expect(appGradle, contains('namespace = "$applicationId"'));
    expect(
      appGradle,
      isNot(contains('TODO: Specify your own unique Application ID')),
    );
  });

  test('keeps the AGP 9 opt-outs explicit until the migration is done', () {
    // Each flag must be set deliberately: when a flag is missing, Flutter
    // tooling rewrites the file during `flutter build`.
    expect(property('android.newDsl'), anyOf('true', 'false'));
    expect(property('android.builtInKotlin'), anyOf('true', 'false'));

    // Built-in Kotlin rejects modules that apply the Kotlin Gradle plugin.
    if (property('android.builtInKotlin') == 'true') {
      expect(
        File('android/settings.gradle.kts').readAsStringSync(),
        isNot(contains('org.jetbrains.kotlin.android')),
      );
    }
  });
}
