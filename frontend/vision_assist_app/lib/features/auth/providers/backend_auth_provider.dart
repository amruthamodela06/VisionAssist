import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../analysis/providers/analysis_providers.dart';
import '../data/auth_repository.dart';
import '../data/secure_credential_store.dart';

/// Provides persistent secure credential storage (Android Keystore on device).
final secureCredentialStoreProvider = Provider<SecureCredentialStore>((ref) {
  return MethodChannelSecureCredentialStore();
});

/// Provides [AuthRepository] bound to the active [apiConfigProvider] and [dioProvider].
final authRepositoryProvider = Provider<AuthRepository>((ref) {
  final config = ref.watch(apiConfigProvider);
  final dio = ref.watch(dioProvider);
  return DioAuthRepository(config: config, dio: dio);
});

/// Reactive authentication and pairing status exposed to Settings and controllers.
///
/// Raw pairing secrets and Bearer access tokens are never stored on state.
class BackendAuthState {
  const BackendAuthState({
    this.isInitialized = false,
    this.hasPairingCredential = false,
    this.hasActiveSession = false,
    this.isAuthenticating = false,
    this.errorMessage,
  });

  final bool isInitialized;
  final bool hasPairingCredential;
  final bool hasActiveSession;
  final bool isAuthenticating;
  final String? errorMessage;

  BackendAuthState copyWith({
    bool? isInitialized,
    bool? hasPairingCredential,
    bool? hasActiveSession,
    bool? isAuthenticating,
    String? errorMessage,
    bool clearError = false,
  }) {
    return BackendAuthState(
      isInitialized: isInitialized ?? this.isInitialized,
      hasPairingCredential: hasPairingCredential ?? this.hasPairingCredential,
      hasActiveSession: hasActiveSession ?? this.hasActiveSession,
      isAuthenticating: isAuthenticating ?? this.isAuthenticating,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
    );
  }
}

/// Manages runtime pairing credential lifecycle and short-lived Bearer tokens.
final backendAuthProvider =
    NotifierProvider<BackendAuthController, BackendAuthState>(
      BackendAuthController.new,
    );

class BackendAuthController extends Notifier<BackendAuthState> {
  AuthSessionToken? _cachedToken;
  Future<String?>? _refreshInFlight;
  int _generation = 0;

  SecureCredentialStore get _store => ref.read(secureCredentialStoreProvider);
  AuthRepository get _repository => ref.read(authRepositoryProvider);

  @override
  BackendAuthState build() {
    ref.watch(apiConfigProvider);
    ref.watch(authRepositoryProvider);
    _cachedToken = null;
    _refreshInFlight = null;
    final generation = ++_generation;
    unawaited(_restoreStatus(generation));
    return const BackendAuthState();
  }

  Future<void> _restoreStatus(int generation) async {
    final stored = await _store.readPairingCredential();
    if (!ref.mounted || generation != _generation) {
      return;
    }
    state = state.copyWith(
      isInitialized: true,
      hasPairingCredential: stored != null && stored.trim().isNotEmpty,
      hasActiveSession: _cachedToken != null && !_cachedToken!.isExpiringSoon(),
    );
  }

  /// Returns a valid short-lived Bearer access token, refreshing when needed.
  ///
  /// Returns `null` only when no pairing credential has been configured.
  /// Coalesces concurrent refreshes into a single `POST /auth/session` request.
  Future<String?> getValidAccessToken({bool forceRefresh = false}) async {
    final existing = _cachedToken;
    if (!forceRefresh && existing != null && !existing.isExpiringSoon()) {
      return existing.token;
    }

    final inFlight = _refreshInFlight;
    if (inFlight != null) {
      return inFlight;
    }

    final generation = _generation;
    final future = _refreshTokenLocked(generation);
    _refreshInFlight = future;
    try {
      return await future;
    } finally {
      if (identical(_refreshInFlight, future)) {
        _refreshInFlight = null;
      }
    }
  }

  Future<String?> _refreshTokenLocked(int generation) async {
    final credential = await _store.readPairingCredential();
    if (credential == null || credential.trim().isEmpty) {
      _cachedToken = null;
      if (ref.mounted && generation == _generation) {
        state = state.copyWith(
          isInitialized: true,
          hasPairingCredential: false,
          hasActiveSession: false,
          isAuthenticating: false,
          clearError: true,
        );
      }
      return null;
    }

    if (ref.mounted && generation == _generation) {
      state = state.copyWith(
        isInitialized: true,
        hasPairingCredential: true,
        isAuthenticating: true,
        clearError: true,
      );
    }

    try {
      final minted = await _repository.createSession(
        pairingCredential: credential,
      );
      if (!ref.mounted || generation != _generation) {
        return null;
      }
      _cachedToken = minted;
      state = state.copyWith(
        isInitialized: true,
        hasPairingCredential: true,
        hasActiveSession: true,
        isAuthenticating: false,
        clearError: true,
      );
      return minted.token;
    } catch (exc) {
      _cachedToken = null;
      if (ref.mounted && generation == _generation) {
        state = state.copyWith(
          isInitialized: true,
          hasPairingCredential: true,
          hasActiveSession: false,
          isAuthenticating: false,
          errorMessage: 'Backend authentication failed. Check pairing credential in Settings.',
        );
      }
      rethrow;
    }
  }

  /// Verifies [rawCredential] against `POST /auth/session`, then persists it
  /// in secure storage and caches the short-lived token in memory.
  Future<void> configurePairingCredential(String rawCredential) async {
    final trimmed = rawCredential.trim();
    if (trimmed.isEmpty) {
      throw const FormatException('Pairing credential cannot be empty.');
    }

    final generation = ++_generation;
    _refreshInFlight = null;
    _cachedToken = null;

    state = state.copyWith(
      isInitialized: true,
      isAuthenticating: true,
      clearError: true,
    );

    try {
      final minted = await _repository.createSession(
        pairingCredential: trimmed,
      );
      await _store.writePairingCredential(trimmed);
      if (!ref.mounted || generation != _generation) {
        return;
      }
      _cachedToken = minted;
      state = state.copyWith(
        isInitialized: true,
        hasPairingCredential: true,
        hasActiveSession: true,
        isAuthenticating: false,
        clearError: true,
      );
    } catch (_) {
      if (ref.mounted && generation == _generation) {
        state = state.copyWith(
          isInitialized: true,
          isAuthenticating: false,
          hasActiveSession: false,
          errorMessage: 'Could not pair with backend. Verify credential and server connection.',
        );
      }
      rethrow;
    }
  }

  /// Clears both the persisted pairing credential and any cached session token.
  Future<void> clearPairingCredential() async {
    final generation = ++_generation;
    _refreshInFlight = null;
    _cachedToken = null;
    await _store.deletePairingCredential();
    if (!ref.mounted || generation != _generation) {
      return;
    }
    state = const BackendAuthState(
      isInitialized: true,
      hasPairingCredential: false,
      hasActiveSession: false,
      isAuthenticating: false,
    );
  }
}
