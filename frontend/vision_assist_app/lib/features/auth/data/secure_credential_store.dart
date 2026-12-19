import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Secure persistence boundary for operator/device pairing credentials.
///
/// Implementations must never fall back to plaintext `SharedPreferences`.
abstract interface class SecureCredentialStore {
  Future<String?> readPairingCredential();

  Future<void> writePairingCredential(String credential);

  Future<void> deletePairingCredential();
}

/// Android Keystore-backed [SecureCredentialStore] using a dedicated MethodChannel.
///
/// On platforms without the native plugin handler (such as host `flutter test`),
/// falls back to non-persistent in-memory storage rather than plaintext disk.
class MethodChannelSecureCredentialStore implements SecureCredentialStore {
  MethodChannelSecureCredentialStore({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel(_channelName);

  static const String _channelName =
      'com.visionassist.vision_assist_app/secure_storage';
  static const String _pairingKey = 'backend.pairing_credential';

  final MethodChannel _channel;
  final Map<String, String> _inMemoryFallback = <String, String>{};

  bool get _supportsNativeSecureStorage =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  @override
  Future<String?> readPairingCredential() async {
    if (!_supportsNativeSecureStorage) {
      return _inMemoryFallback[_pairingKey];
    }
    try {
      final raw = await _channel.invokeMethod<String>('read', <String, String>{
        'key': _pairingKey,
      });
      final trimmed = raw?.trim();
      return (trimmed == null || trimmed.isEmpty) ? null : trimmed;
    } on MissingPluginException {
      return _inMemoryFallback[_pairingKey];
    } on PlatformException {
      return null;
    }
  }

  @override
  Future<void> writePairingCredential(String credential) async {
    final trimmed = credential.trim();
    if (trimmed.isEmpty) {
      await deletePairingCredential();
      return;
    }
    if (!_supportsNativeSecureStorage) {
      _inMemoryFallback[_pairingKey] = trimmed;
      return;
    }
    try {
      await _channel.invokeMethod<void>('write', <String, String>{
        'key': _pairingKey,
        'value': trimmed,
      });
    } on MissingPluginException {
      _inMemoryFallback[_pairingKey] = trimmed;
    }
  }

  @override
  Future<void> deletePairingCredential() async {
    _inMemoryFallback.remove(_pairingKey);
    if (!_supportsNativeSecureStorage) {
      return;
    }
    try {
      await _channel.invokeMethod<void>('delete', <String, String>{
        'key': _pairingKey,
      });
    } on MissingPluginException {
      // Non-native test host already cleared the in-memory store.
    }
  }
}

/// Deterministic in-memory [SecureCredentialStore] for unit and widget tests.
class MemorySecureCredentialStore implements SecureCredentialStore {
  String? _credential;

  @override
  Future<String?> readPairingCredential() async => _credential;

  @override
  Future<void> writePairingCredential(String credential) async {
    final trimmed = credential.trim();
    _credential = trimmed.isEmpty ? null : trimmed;
  }

  @override
  Future<void> deletePairingCredential() async {
    _credential = null;
  }
}
