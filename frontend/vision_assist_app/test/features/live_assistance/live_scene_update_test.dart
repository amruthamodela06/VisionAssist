import 'package:flutter_test/flutter_test.dart';

import 'package:vision_assist_app/features/live_assistance/live_scene_update.dart';

import 'live_scene_fixtures.dart';

void main() {
  LiveSceneUpdate update({
    String? description,
    List<String> objects = const [],
    List<String> near = const [],
    List<String> texts = const [],
    bool detectionFailed = false,
  }) {
    return LiveSceneUpdate.fromResponse(
      sceneResponse(
        description: description,
        objects: objects,
        near: near,
        texts: texts,
        detectionFailed: detectionFailed,
      ),
    );
  }

  group('first announcement', () {
    test('uses at most two sentences of the description', () {
      expect(
        update(
          description: 'A bus is parked. Two people walk by. Trees are green.',
        ).announcementSince(null),
        'A bus is parked. Two people walk by.',
      );
    });

    test('drops a sentence that was cut off', () {
      expect(
        update(
          description: 'A bus is parked. Two people are',
        ).announcementSince(null),
        'A bus is parked.',
      );
    });

    test('falls back to detected objects without reading text aloud', () {
      final text = update(
        objects: ['bus'],
        near: ['person'],
        texts: ['EMT MADRID'],
      ).announcementSince(null)!;

      expect(text, contains('There is a bus'));
      expect(text, contains('A person appears relatively close'));
      expect(text, isNot(contains('EMT')));
      expect(text, isNot(matches(RegExp(r'\d|%|confidence'))));
    });

    test('stays silent when nothing useful was found', () {
      expect(update().announcementSince(null), isNull);
      expect(update(texts: ['EXIT']).announcementSince(null), isNull);
    });
  });

  group('unsuitable sentences', () {
    const unsuitable = [
      'A person stands 3 meters away.',
      'A chair is 2.5 m from the camera.',
      'A car is a few feet to the left.',
      'The door is a foot away.',
      'The path is clear.',
      'It is safe to cross the street.',
      'There are no obstacles in front of you.',
      'You can walk forward.',
      'The bus was detected with 87% confidence.',
      'The bus has a score of 0.36.',
      'The box is at [12, 40].',
      'A sign says welcome.',
      'A bus has "cero emisiones" on its side.',
      'The shop called Blue Lagoon is open.',
      'An EMT vehicle is parked.',
    ];

    for (final sentence in unsuitable) {
      test('removes: $sentence', () {
        final result = update(
          description: '$sentence A tree stands in a park.',
          texts: ['blue lagoon', 'EMT'],
        );
        expect(
          result.announcementSince(null),
          'A tree stands in a park.',
        );
      });
    }

    test('keeps ordinary sentences with similar words', () {
      const description =
          'A stop sign stands near two parking meters. A man rests his feet.';
      expect(
        update(description: description, texts: ['STOP']).announcementSince(
          null,
        ),
        description,
      );
    });
  });

  group('changes', () {
    // Two Moondream replies for the same photo.
    const first =
        'A blue bus is parked at the curb next to two people walking.';
    const reworded =
        'The scene depicts a city street with two individuals walking towards '
        'the camera in front of an electric bus.';

    test('ignores new wording for the same objects', () {
      final spoken = update(description: first, objects: ['bus', 'person']);
      final next = update(description: reworded, objects: ['person', 'bus']);

      expect(next.announcementSince(spoken), isNull);
    });

    test('ignores small count changes, far objects, and missing objects', () {
      final spoken = update(objects: ['person', 'bus'], near: ['dog']);

      expect(
        update(objects: ['person', 'person', 'dog']).announcementSince(spoken),
        isNull,
      );
    });

    test('announces a new object before the description', () {
      final spoken = update(description: first, objects: ['bus']);

      expect(
        update(
          description: reworded,
          objects: ['bus', 'umbrella'],
        ).announcementSince(spoken),
        'An umbrella is now visible. $reworded',
      );
    });

    test('puts closer objects first and mentions each label once', () {
      final spoken = update(objects: ['person']);

      expect(
        update(
          objects: ['bus', 'bus', 'bus', 'cat'],
          near: ['person', 'dog'],
        ).announcementSince(spoken),
        'A person now appears relatively close. '
        'A dog now appears relatively close.',
      );
    });

    test('announces a group', () {
      final spoken = update(objects: ['person']);

      expect(
        update(
          objects: ['person', 'person', 'person'],
        ).announcementSince(spoken),
        'Several people are now visible.',
      );
    });

    test('announces a completely different description', () {
      const hallway = 'A hallway leads to a closed wooden door.';
      final spoken = update(description: first);

      expect(
        update(description: hallway).announcementSince(spoken),
        hallway,
      );
    });

    test('announces an object again after two updates without it', () {
      final spoken = update(objects: ['person', 'bus']);
      final without = update(objects: ['bus']);
      final returned = update(objects: ['bus', 'person']);

      expect(returned.announcementSince(spoken, recent: [without]), isNull);
      expect(
        returned.announcementSince(spoken, recent: [without, spoken]),
        isNull,
      );
      expect(
        returned.announcementSince(spoken, recent: [without, without]),
        'A person is now visible.',
      );
    });

    test('reports whether object detection ran', () {
      expect(update().hasDetections, isTrue);
      expect(update(detectionFailed: true).hasDetections, isFalse);
    });
  });
}
