import 'dart:io';

import 'package:dio/dio.dart';

import '../../../core/config/api_config.dart';
import '../../../core/errors/api_exceptions.dart';
import '../../../shared/models/analyze_response.dart';
import '../../../shared/models/error_response.dart';
import '../../../shared/models/health_response.dart';
import '../../../shared/models/image_input.dart';
import 'analysis_repository.dart';

typedef AccessTokenProvider = Future<String?> Function({bool forceRefresh});

/// Dio-backed [AnalysisRepository] communicating with the VisionAssist FastAPI backend.
class DioAnalysisRepository implements AnalysisRepository {
  DioAnalysisRepository({
    required this._dio,
    required this._config,
    this.tokenProvider,
  });

  final Dio _dio;
  final ApiConfig _config;
  final AccessTokenProvider? tokenProvider;

  @override
  Future<HealthResponse> checkHealth() async {
    try {
      final response = await _dio.get<dynamic>(_config.healthEndpoint);
      final json = _requireJsonMap(
        response.data,
        statusCode: response.statusCode,
        requestId: _extractRequestId(response.headers),
      );
      return HealthResponse.fromJson(json);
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

  @override
  Future<AnalyzeResponse> analyzeImage(
    ImageInput input, {
    CancelToken? cancelToken,
  }) async {
    // Checked before validation, because the image may already be deleted.
    if (cancelToken?.isCancelled ?? false) {
      throw const RequestCancelledException();
    }

    final resolvedMimeType = await _validateImageInput(
      input,
      cancelToken: cancelToken,
    );

    try {
      final accessToken = tokenProvider == null ? null : await tokenProvider!();
      if (cancelToken?.isCancelled ?? false) {
        throw const RequestCancelledException();
      }
      return await _executeAnalyzeRequest(
        input: input,
        resolvedMimeType: resolvedMimeType,
        accessToken: accessToken,
        cancelToken: cancelToken,
        allowUnauthorizedRetry: tokenProvider != null,
      );
    } on ApiException {
      rethrow;
    } on DioException catch (exc) {
      throw _mapDioException(exc, cancelToken: cancelToken);
    } on FileSystemException catch (exc) {
      if (cancelToken?.isCancelled ?? false) {
        throw const RequestCancelledException();
      }
      throw _mapFileSystemException(exc);
    } on FormatException {
      throw const InvalidResponseException();
    } on TypeError {
      throw const InvalidResponseException();
    } catch (_) {
      throw const NetworkConnectionException();
    }
  }

  Future<AnalyzeResponse> _executeAnalyzeRequest({
    required ImageInput input,
    required String resolvedMimeType,
    required String? accessToken,
    required bool allowUnauthorizedRetry,
    CancelToken? cancelToken,
  }) async {
    final formData = await _buildFormData(
      input,
      resolvedMimeType: resolvedMimeType,
      cancelToken: cancelToken,
    );

    try {
      final options = (accessToken != null && accessToken.isNotEmpty)
          ? Options(
              headers: <String, dynamic>{
                'Authorization': 'Bearer $accessToken',
              },
            )
          : null;
      final response = await _dio.post<dynamic>(
        _config.analyzeEndpoint,
        data: formData,
        options: options,
        cancelToken: cancelToken,
      );
      final json = _requireJsonMap(
        response.data,
        statusCode: response.statusCode,
        requestId: _extractRequestId(response.headers),
      );
      return AnalyzeResponse.fromJson(json);
    } on DioException catch (exc) {
      if (allowUnauthorizedRetry &&
          exc.response?.statusCode == 401 &&
          !(cancelToken?.isCancelled ?? false) &&
          tokenProvider != null) {
        final refreshedToken = await tokenProvider!(forceRefresh: true);
        if (cancelToken?.isCancelled ?? false) {
          throw const RequestCancelledException();
        }
        if (refreshedToken != null && refreshedToken.isNotEmpty) {
          return _executeAnalyzeRequest(
            input: input,
            resolvedMimeType: resolvedMimeType,
            accessToken: refreshedToken,
            cancelToken: cancelToken,
            allowUnauthorizedRetry: false,
          );
        }
      }
      throw _mapDioException(exc, cancelToken: cancelToken);
    }
  }

  Future<FormData> _buildFormData(
    ImageInput input, {
    required String resolvedMimeType,
    CancelToken? cancelToken,
  }) async {
    final MultipartFile multipartFile;
    try {
      multipartFile = await MultipartFile.fromFile(
        input.filePath,
        filename: input.fileName,
        contentType: DioMediaType.parse(resolvedMimeType),
      );
    } on FileSystemException catch (exc) {
      if (cancelToken?.isCancelled ?? false) {
        throw const RequestCancelledException();
      }
      throw _mapFileSystemException(exc);
    }
    return FormData.fromMap(<String, dynamic>{
      _config.analyzeFileField: multipartFile,
    });
  }

  Future<String> _validateImageInput(
    ImageInput input, {
    CancelToken? cancelToken,
  }) async {
    if (input.filePath.trim().isEmpty || input.fileName.trim().isEmpty) {
      throw const RequestValidationException(
        errorCode: 'invalid_image_input',
        message: 'Image file path and name are required.',
      );
    }

    final declaredSize = input.sizeBytes;
    if (declaredSize != null && declaredSize <= 0) {
      throw const RequestValidationException(
        errorCode: 'empty_file',
        message: 'Selected image file is empty.',
      );
    }

    final file = File(input.filePath);
    final int actualLength;
    try {
      if (!await file.exists()) {
        if (cancelToken?.isCancelled ?? false) {
          throw const RequestCancelledException();
        }
        throw const RequestValidationException(
          errorCode: 'missing_file',
          message: 'Selected image file does not exist.',
        );
      }

      actualLength = await file.length();
    } on FileSystemException catch (exc) {
      if (cancelToken?.isCancelled ?? false) {
        throw const RequestCancelledException();
      }
      throw _mapFileSystemException(exc);
    }
    if (actualLength <= 0) {
      throw const RequestValidationException(
        errorCode: 'empty_file',
        message: 'Selected image file is empty.',
      );
    }

    final effectiveSize = declaredSize ?? actualLength;
    if (effectiveSize > _config.maxUploadSizeBytes ||
        actualLength > _config.maxUploadSizeBytes) {
      final maxMb = _config.maxUploadSizeBytes ~/ (1024 * 1024);
      throw RequestValidationException(
        errorCode: 'payload_too_large',
        message:
            'Selected image exceeds the maximum allowed size of $maxMb MB.',
      );
    }

    final width = input.width;
    final height = input.height;
    if ((width != null && width <= 0) || (height != null && height <= 0)) {
      throw const RequestValidationException(
        errorCode: 'invalid_image',
        message: 'Selected image has invalid dimensions.',
      );
    }
    if ((width != null && width > _config.maxImageWidth) ||
        (height != null && height > _config.maxImageHeight) ||
        (width != null &&
            height != null &&
            width * height > _config.maxImagePixels)) {
      throw RequestValidationException(
        errorCode: 'image_dimensions_exceeded',
        message:
            'Selected image exceeds maximum allowed dimensions (${_config.maxImageWidth}x${_config.maxImageHeight}) or pixel limit (${_config.maxImagePixels} pixels).',
      );
    }

    final rawMime = input.mimeType?.split(';').first.trim().toLowerCase();
    if (rawMime != null && rawMime.isNotEmpty) {
      if (!_config.allowedMimeTypes.contains(rawMime)) {
        throw const RequestValidationException(
          errorCode: 'unsupported_media_type',
          message: 'Unsupported image format. Allowed formats: JPEG, JPG, PNG, WebP.',
        );
      }
      return rawMime;
    }

    final inferred =
        _inferMimeTypeFromName(input.fileName) ??
        _inferMimeTypeFromName(input.filePath);
    if (inferred == null || !_config.allowedMimeTypes.contains(inferred)) {
      throw const RequestValidationException(
        errorCode: 'unsupported_media_type',
        message:
            'Unsupported image format. Allowed formats: JPEG, JPG, PNG, WebP.',
      );
    }
    return inferred;
  }

  String? _inferMimeTypeFromName(String name) {
    final lower = name.trim().toLowerCase();
    if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
      return 'image/jpeg';
    }
    if (lower.endsWith('.png')) {
      return 'image/png';
    }
    if (lower.endsWith('.webp')) {
      return 'image/webp';
    }
    return null;
  }

  Map<String, dynamic> _requireJsonMap(
    dynamic data, {
    int? statusCode,
    String? requestId,
  }) {
    if (data is Map<String, dynamic>) {
      return data;
    }
    if (data is Map) {
      return Map<String, dynamic>.from(data);
    }
    throw InvalidResponseException(
      statusCode: statusCode,
      requestId: requestId,
    );
  }

  ApiException _mapDioException(DioException exc, {CancelToken? cancelToken}) {
    final requestId = _extractRequestId(exc.response?.headers);
    switch (exc.type) {
      case DioExceptionType.connectionTimeout:
        return RequestTimeoutException(
          message: 'Timed out while connecting to the VisionAssist server.',
          timeoutType: RequestTimeoutType.connect,
          requestId: requestId,
        );
      case DioExceptionType.sendTimeout:
        return RequestTimeoutException(
          message: 'Timed out while uploading the image to the server.',
          timeoutType: RequestTimeoutType.send,
          requestId: requestId,
        );
      case DioExceptionType.receiveTimeout:
      case DioExceptionType.transformTimeout:
        return RequestTimeoutException(
          message: 'Timed out while waiting for scene analysis.',
          timeoutType: RequestTimeoutType.receive,
          requestId: requestId,
        );
      case DioExceptionType.connectionError:
        return NetworkConnectionException(requestId: requestId);
      case DioExceptionType.badResponse:
        return _mapBadResponse(exc.response);
      case DioExceptionType.badCertificate:
        return NetworkConnectionException(
          message: 'Secure connection to the server failed.',
          requestId: requestId,
        );
      case DioExceptionType.cancel:
        return RequestCancelledException(requestId: requestId);
      case DioExceptionType.unknown:
        if (exc.error is FileSystemException) {
          if (cancelToken?.isCancelled ?? false) {
            return RequestCancelledException(requestId: requestId);
          }
          return _mapFileSystemException(exc.error! as FileSystemException);
        }
        if (exc.error is FormatException || exc.response != null) {
          return InvalidResponseException(
            statusCode: exc.response?.statusCode,
            requestId: requestId,
          );
        }
        return NetworkConnectionException(requestId: requestId);
    }
  }

  RequestValidationException _mapFileSystemException(FileSystemException exc) {
    final detail = exc.osError?.message ?? exc.message;
    final sanitizedDetail = detail.trim();
    return RequestValidationException(
      errorCode: 'unreadable_file',
      message: sanitizedDetail.isEmpty
          ? 'Selected image file could not be read.'
          : 'Selected image file could not be read ($sanitizedDetail).',
    );
  }

  HttpApiException _mapBadResponse(Response<dynamic>? response) {
    final statusCode = response?.statusCode ?? 500;
    final headerRequestId = _extractRequestId(response?.headers);
    final retryAfter = _extractRetryAfter(response?.headers);
    final data = response?.data;

    if (data is Map) {
      try {
        final errorPayload = ErrorResponse.fromJson(
          Map<String, dynamic>.from(data),
        );
        return HttpApiException(
          statusCode: statusCode,
          errorCode: errorPayload.errorCode,
          message: errorPayload.message,
          requestId: errorPayload.requestId ?? headerRequestId,
          retryAfter: retryAfter,
        );
      } on FormatException {
        // Fall through to safe default message below.
      } on TypeError {
        // Fall through to safe default message below.
      }
    }

    return HttpApiException(
      statusCode: statusCode,
      errorCode: _defaultErrorCodeForStatus(statusCode),
      message: _defaultMessageForStatus(statusCode),
      requestId: headerRequestId,
      retryAfter: retryAfter,
    );
  }

  String? _extractRequestId(Headers? headers) {
    return headers?.value('x-request-id')?.trim();
  }

  Duration? _extractRetryAfter(Headers? headers) {
    final raw = headers?.value('retry-after')?.trim();
    if (raw == null || raw.isEmpty) {
      return null;
    }
    final seconds = int.tryParse(raw);
    if (seconds == null || seconds < 0) {
      return null;
    }
    return Duration(seconds: seconds);
  }

  String _defaultErrorCodeForStatus(int statusCode) {
    return switch (statusCode) {
      400 => 'bad_request',
      401 => 'unauthorized',
      403 => 'forbidden',
      413 => 'payload_too_large',
      415 => 'unsupported_media_type',
      429 => 'rate_limit_exceeded',
      503 => 'service_busy',
      >= 500 => 'internal_server_error',
      _ => 'http_error',
    };
  }

  String _defaultMessageForStatus(int statusCode) {
    return switch (statusCode) {
      400 => 'Invalid image request.',
      401 => 'Backend authentication failed. Check your pairing credential in Settings.',
      403 => 'Access to this backend endpoint was denied.',
      413 => 'Uploaded image exceeds the maximum allowed size.',
      415 => 'Unsupported image media type.',
      429 => 'Too many requests. Please wait before retrying.',
      503 => 'Analysis service is currently busy. Please retry shortly.',
      >= 500 => 'The VisionAssist server encountered an unexpected error.',
      _ => 'Request failed with HTTP status $statusCode.',
    };
  }
}
