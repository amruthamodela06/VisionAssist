import 'package:dio/dio.dart';

import '../../../core/config/api_config.dart';
import '../../../core/errors/api_exceptions.dart';
import '../../../core/network/dio_client.dart';
import '../../../shared/models/error_response.dart';

/// Short-lived in-memory Bearer access token minted by `POST /auth/session`.
class AuthSessionToken {
  const AuthSessionToken({required this.token, required this.expiresAt});

  final String token;
  final DateTime expiresAt;

  /// Refreshes proactively 30 seconds prior to expiry to avoid interrupting
  /// periodic Live Assistance captures or single-shot uploads.
  bool isExpiringSoon({
    DateTime? now,
    Duration leeway = const Duration(seconds: 30),
  }) {
    final current = (now ?? DateTime.now()).toUtc();
    return !current.add(leeway).isBefore(expiresAt.toUtc());
  }

  @override
  String toString() =>
      'AuthSessionToken(expiresAt: ${expiresAt.toUtc().toIso8601String()})';
}

/// Boundary for exchanging a runtime pairing credential for a session token.
abstract interface class AuthRepository {
  Future<AuthSessionToken> createSession({
    required String pairingCredential,
    String? deviceId,
  });
}

/// Dio-backed [AuthRepository] communicating with `POST /auth/session`.
class DioAuthRepository implements AuthRepository {
  DioAuthRepository({required ApiConfig config, Dio? dio})
    : _config = config,
      _dio = dio ?? DioClientFactory.create(config);

  static const String sessionEndpoint = '/auth/session';

  final ApiConfig _config;
  final Dio _dio;

  @override
  Future<AuthSessionToken> createSession({
    required String pairingCredential,
    String? deviceId,
  }) async {
    final trimmedCredential = pairingCredential.trim();
    if (trimmedCredential.isEmpty) {
      throw const RequestValidationException(
        errorCode: 'missing_pairing_credential',
        message: 'Enter a backend pairing credential first.',
      );
    }

    try {
      final response = await _dio.post<dynamic>(
        _config.endpointUri(sessionEndpoint).toString(),
        data: <String, dynamic>{
          'pairing_credential': trimmedCredential,
          if (deviceId != null && deviceId.trim().isNotEmpty)
            'device_id': deviceId.trim(),
        },
        options: Options(
          headers: const <String, dynamic>{'Content-Type': 'application/json'},
        ),
      );
      final data = response.data;
      if (data is! Map) {
        throw const InvalidResponseException();
      }
      final rawToken = data['access_token'];
      final rawType = data['token_type'];
      final rawExpiresIn = data['expires_in'];
      if (rawToken is! String ||
          rawToken.trim().isEmpty ||
          rawType is! String ||
          rawType.toLowerCase() != 'bearer' ||
          rawExpiresIn is! int ||
          rawExpiresIn <= 0) {
        throw const InvalidResponseException();
      }
      return AuthSessionToken(
        token: rawToken.trim(),
        expiresAt: DateTime.now().toUtc().add(Duration(seconds: rawExpiresIn)),
      );
    } on ApiException {
      rethrow;
    } on DioException catch (exc) {
      throw _mapDioException(exc);
    } on FormatException {
      throw const InvalidResponseException();
    } on TypeError {
      throw const InvalidResponseException();
    } catch (_) {
      throw const NetworkConnectionException();
    }
  }

  ApiException _mapDioException(DioException exc) {
    final requestId = exc.response?.headers.value('x-request-id')?.trim();
    switch (exc.type) {
      case DioExceptionType.connectionTimeout:
      case DioExceptionType.sendTimeout:
        return RequestTimeoutException(
          message:
              'Timed out while authenticating with the VisionAssist server.',
          timeoutType: RequestTimeoutType.send,
          requestId: requestId,
        );
      case DioExceptionType.receiveTimeout:
      case DioExceptionType.transformTimeout:
        return RequestTimeoutException(
          message: 'Timed out waiting for authentication response.',
          timeoutType: RequestTimeoutType.receive,
          requestId: requestId,
        );
      case DioExceptionType.connectionError:
        return NetworkConnectionException(requestId: requestId);
      case DioExceptionType.badCertificate:
        return NetworkConnectionException(
          message: 'Secure connection to the server failed.',
          requestId: requestId,
        );
      case DioExceptionType.cancel:
        return RequestCancelledException(requestId: requestId);
      case DioExceptionType.badResponse:
        final statusCode = exc.response?.statusCode ?? 500;
        final retryAfter = _extractRetryAfter(exc.response?.headers);
        final data = exc.response?.data;
        if (data is Map) {
          try {
            final err = ErrorResponse.fromJson(Map<String, dynamic>.from(data));
            return HttpApiException(
              statusCode: statusCode,
              errorCode: err.errorCode,
              message: err.message,
              requestId: err.requestId ?? requestId,
              retryAfter: retryAfter,
            );
          } on FormatException {
            // Fall through.
          } on TypeError {
            // Fall through.
          }
        }
        return HttpApiException(
          statusCode: statusCode,
          errorCode: statusCode == 401 ? 'unauthorized' : 'http_error',
          message: statusCode == 401
              ? 'Authentication credentials were rejected by the server.'
              : 'Authentication request failed with status $statusCode.',
          requestId: requestId,
          retryAfter: retryAfter,
        );
      case DioExceptionType.unknown:
        return NetworkConnectionException(requestId: requestId);
    }
  }

  Duration? _extractRetryAfter(Headers? headers) {
    final raw = headers?.value('retry-after')?.trim();
    if (raw == null || raw.isEmpty) return null;
    final seconds = int.tryParse(raw);
    if (seconds == null || seconds < 0) return null;
    return Duration(seconds: seconds);
  }
}
