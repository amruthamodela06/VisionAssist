import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../analysis/providers/analysis_providers.dart';
import '../data/camera_access_coordinator.dart';
import '../data/camera_gateway.dart';
import '../data/gallery_gateway.dart';
import '../data/image_file_service.dart';

/// Provides access to the device camera.
final cameraGatewayProvider = Provider<CameraGateway>((ref) {
  return const PluginCameraGateway();
});

/// Grants the camera to one screen at a time across the whole app.
///
/// Camera screens open sessions through this coordinator instead of calling
/// [CameraGateway.open] directly.
final cameraAccessCoordinatorProvider = Provider<CameraAccessCoordinator>((
  ref,
) {
  return CameraAccessCoordinator(ref.watch(cameraGatewayProvider));
});

/// Provides access to the device gallery.
final galleryGatewayProvider = Provider<GalleryGateway>((ref) {
  return PluginGalleryGateway();
});

/// Provides image validation using the shared API limits.
final imageFileServiceProvider = Provider<ImageFileService>((ref) {
  return ImageFileService(ref.watch(apiConfigProvider));
});
