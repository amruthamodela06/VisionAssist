import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/constants/app_spacing.dart';
import '../../shared/models/image_input.dart';
import '../../shared/widgets/app_scaffold.dart';
import '../../shared/widgets/app_section_card.dart';
import '../../shared/widgets/empty_state_view.dart';
import '../../shared/widgets/primary_action_button.dart';
import '../../shared/widgets/secondary_action_button.dart';
import 'domain/analysis_history_entry.dart';
import 'providers/analysis_history_providers.dart';

/// Displays locally saved single-shot analyses so users can reopen or manage
/// previous results cleanly.
class HistoryScreen extends ConsumerWidget {
  const HistoryScreen({
    super.key,
    required this.onOpenEntry,
    required this.onStartNewAnalysis,
    this.onExit,
    this.canPop,
  });

  /// Invoked when the user selects a saved history item to inspect or replay.
  final ValueChanged<AnalysisHistoryEntry> onOpenEntry;

  /// Invoked from the empty state to start a new analysis.
  final VoidCallback onStartNewAnalysis;

  /// Optional exit callback used by the AppBar back button and root back navigation.
  final VoidCallback? onExit;

  /// Optional route-level hint indicating whether a previous route can be popped.
  final bool? canPop;

  Widget _wrapWithExitNavigation(BuildContext context, Widget child) {
    final exitCallback = onExit;
    if (exitCallback == null) {
      return child;
    }
    final allowsPop = canPop ?? (Navigator.maybeOf(context)?.canPop() ?? false);
    return PopScope<Object?>(
      canPop: allowsPop,
      onPopInvokedWithResult: (bool didPop, Object? _) {
        if (!didPop) {
          exitCallback();
        }
      },
      child: child,
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final entries = ref.watch(analysisHistoryProvider);
    final controller = ref.read(analysisHistoryProvider.notifier);

    final leadingButton = onExit == null ? null : BackButton(onPressed: onExit);

    if (entries.isEmpty) {
      return _wrapWithExitNavigation(
        context,
        AppScaffold(
          title: 'Analysis History',
          leading: leadingButton,
          scrollable: false,
          body: EmptyStateView(
            title: 'No saved analyses yet',
            description:
                'Completed Camera Analysis and Gallery results appear here so '
                'you can review details and replay spoken descriptions anytime.',
            icon: Icons.history_outlined,
            actionLabel: 'Start an Analysis',
            actionIcon: Icons.camera_alt_outlined,
            onAction: onStartNewAnalysis,
          ),
        ),
      );
    }

    const gap = SizedBox(height: AppSpacing.md);

    return _wrapWithExitNavigation(
      context,
      AppScaffold(
        title: 'Analysis History',
        leading: leadingButton,
        body: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Semantics(
              container: true,
              child: Text(
                'Showing ${entries.length} saved '
                '${entries.length == 1 ? 'analysis' : 'analyses'}.',
                style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),
            ),
            gap,
            for (var i = 0; i < entries.length; i++) ...[
              _HistoryEntryCard(
                entry: entries[i],
                onOpen: () => onOpenEntry(entries[i]),
                onDelete: () => _deleteEntry(context, controller, entries[i]),
              ),
              if (i < entries.length - 1) gap,
            ],
            const SizedBox(height: AppSpacing.lg),
            SecondaryActionButton(
              label: 'Clear All History',
              icon: Icons.delete_sweep_outlined,
              semanticHint: 'Removes every saved analysis from this device',
              onPressed: () => _confirmClearAll(context, controller),
            ),
          ],
        ),
      ),
    );
  }

  Future<void> _deleteEntry(
    BuildContext context,
    AnalysisHistoryController controller,
    AnalysisHistoryEntry entry,
  ) async {
    final messenger = ScaffoldMessenger.of(context);
    try {
      await controller.deleteEntry(entry.id);
    } catch (_) {
      if (!context.mounted) return;
      messenger
        ..hideCurrentSnackBar()
        ..showSnackBar(
          const SnackBar(
            content: Text('Could not remove analysis from history.'),
          ),
        );
      return;
    }
    if (!context.mounted) return;
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(content: Text('Removed analysis from history.')),
      );
  }

  Future<void> _confirmClearAll(
    BuildContext context,
    AnalysisHistoryController controller,
  ) async {
    final messenger = ScaffoldMessenger.of(context);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          scrollable: true,
          title: const Text('Clear all history?'),
          content: const Text(
            'This permanently removes all saved scene descriptions and '
            'analysis summaries stored in history on this device.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('Cancel'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                minimumSize: const Size(0, AppSpacing.minTouchTargetSize),
              ),
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('Clear All'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !context.mounted) return;
    try {
      await controller.clearAll();
    } catch (_) {
      if (!context.mounted) return;
      messenger
        ..hideCurrentSnackBar()
        ..showSnackBar(
          const SnackBar(content: Text('Could not clear analysis history.')),
        );
      return;
    }
    if (!context.mounted) return;
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(
        const SnackBar(content: Text('Analysis history cleared.')),
      );
  }
}

class _HistoryEntryCard extends StatelessWidget {
  const _HistoryEntryCard({
    required this.entry,
    required this.onOpen,
    required this.onDelete,
  });

  final AnalysisHistoryEntry entry;
  final VoidCallback onOpen;
  final VoidCallback onDelete;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final timestampLabel = _formatTimestamp(entry.createdAt.toLocal());
    final icon = switch (entry.source) {
      ImageSourceType.camera => Icons.camera_alt_outlined,
      ImageSourceType.gallery => Icons.photo_library_outlined,
    };

    return AppSectionCard(
      icon: icon,
      title: entry.sourceLabel,
      subtitle: timestampLabel,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            entry.previewDescription,
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodyLarge?.copyWith(height: 1.45),
          ),
          const SizedBox(height: AppSpacing.md),
          PrimaryActionButton(
            label: 'View Results',
            icon: Icons.open_in_new,
            semanticHint:
                'Opens full analysis details and speech controls for '
                '${entry.sourceLabel} analysis from $timestampLabel',
            onPressed: onOpen,
          ),
          const SizedBox(height: AppSpacing.sm),
          SecondaryActionButton(
            label: 'Delete',
            icon: Icons.delete_outline,
            semanticHint:
                'Deletes ${entry.sourceLabel} analysis from $timestampLabel',
            onPressed: onDelete,
          ),
        ],
      ),
    );
  }

  static String _formatTimestamp(DateTime dt) {
    const months = <String>[
      'Jan',
      'Feb',
      'Mar',
      'Apr',
      'May',
      'Jun',
      'Jul',
      'Aug',
      'Sep',
      'Oct',
      'Nov',
      'Dec',
    ];
    final month = months[dt.month - 1];
    final hour12 = dt.hour % 12 == 0 ? 12 : dt.hour % 12;
    final minute = dt.minute.toString().padLeft(2, '0');
    final period = dt.hour >= 12 ? 'PM' : 'AM';
    return '$month ${dt.day}, ${dt.year} • $hour12:$minute $period';
  }
}
