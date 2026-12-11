import 'package:material_ui/material_ui.dart';

/// Minimal Phase 6 foundation home screen placeholder.
class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  void _onCameraPlaceholderPressed(BuildContext context) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(
          content: Text(
            'Camera analysis will be available in a future update.',
          ),
        ),
      );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;
    final textTheme = theme.textTheme;

    return Scaffold(
      appBar: AppBar(title: const Text('VisionAssist')),
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 480),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(24),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Icon(
                            Icons.visibility_outlined,
                            size: 40,
                            color: colorScheme.primary,
                            semanticLabel: 'VisionAssist icon',
                          ),
                          const SizedBox(height: 16),
                          Text(
                            'VisionAssist',
                            style: textTheme.headlineMedium?.copyWith(
                              fontWeight: FontWeight.w700,
                              color: colorScheme.onSurface,
                            ),
                          ),
                          const SizedBox(height: 12),
                          Text(
                            'AI-powered visual assistance designed to help you understand your surroundings through clear, spoken scene descriptions.',
                            style: textTheme.bodyLarge?.copyWith(
                              color: colorScheme.onSurfaceVariant,
                              height: 1.5,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 24),
                  Semantics(
                    button: true,
                    label: 'Start camera analysis placeholder',
                    child: FilledButton.icon(
                      onPressed: () => _onCameraPlaceholderPressed(context),
                      icon: const Icon(Icons.camera_alt_outlined),
                      label: const Text('Start Camera Analysis'),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
