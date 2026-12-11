import 'package:material_ui/material_ui.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/app/app.dart';

void main() {
  testWidgets('VisionAssistApp renders HomeScreen placeholder', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const ProviderScope(child: VisionAssistApp()));
    await tester.pumpAndSettle();

    expect(find.text('VisionAssist'), findsWidgets);
    expect(find.text('Start Camera Analysis'), findsOneWidget);
    expect(find.byIcon(Icons.camera_alt_outlined), findsOneWidget);
  });
}
