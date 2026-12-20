import 'dart:async';

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_access_coordinator.dart';
import 'package:vision_assist_app/features/image_acquisition/data/camera_gateway.dart';

class _Session implements CameraSession {
  _Session(this._gateway, this.id);

  final _RecordingGateway _gateway;
  final int id;
  int disposeCalls = 0;
  int captureCalls = 0;

  /// When set, [dispose] waits for it before the camera counts as closed.
  Completer<void>? disposeGate;
  Object? disposeError;

  @override
  Widget buildPreview() => const SizedBox();

  @override
  Future<String> capture() async {
    captureCalls++;
    return '/fake/$id.jpg';
  }

  @override
  Future<void> dispose() async {
    disposeCalls++;
    _gateway.log.add('dispose-start #$id');
    await disposeGate?.future;
    _gateway.openSessions--;
    _gateway.log.add('dispose-end #$id');
    final error = disposeError;
    if (error != null) throw error;
  }
}

class _RecordingGateway implements CameraGateway {
  final List<String> log = <String>[];
  final List<_Session> sessions = <_Session>[];
  int openSessions = 0;
  int maxOpenSessions = 0;
  Object? openError;

  /// When set, [open] waits for it before returning.
  Completer<void>? openGate;

  @override
  Future<bool> hasAccess() async => true;

  @override
  Future<CameraAccess> requestAccess() async => CameraAccess.granted;

  @override
  Future<void> openSettings() async {}

  @override
  Future<CameraSession> open({
    CameraQuality quality = CameraQuality.high,
  }) async {
    final id = sessions.length + 1;
    log.add('open #$id');
    await openGate?.future;
    final error = openError;
    if (error != null) {
      openError = null;
      throw error;
    }
    openSessions++;
    if (openSessions > maxOpenSessions) maxOpenSessions = openSessions;
    final session = _Session(this, id);
    sessions.add(session);
    return session;
  }
}

void main() {
  late _RecordingGateway gateway;
  late CameraAccessCoordinator coordinator;
  final ownerA = Object();
  final ownerB = Object();

  setUp(() {
    gateway = _RecordingGateway();
    coordinator = CameraAccessCoordinator(gateway);
  });

  test('opens through the gateway and releases on dispose', () async {
    final session = await coordinator.open(
      owner: ownerA,
      quality: CameraQuality.liveBalanced,
    );

    expect(gateway.openSessions, 1);
    expect(coordinator.activeOwner, same(ownerA));

    await session.dispose();

    expect(gateway.sessions.single.disposeCalls, 1);
    expect(gateway.openSessions, 0);
    expect(coordinator.activeOwner, isNull);
  });

  test('starts releasing immediately and only once', () async {
    final session = await coordinator.open(owner: ownerA);
    gateway.sessions.single.disposeGate = Completer<void>();

    final first = session.dispose();
    // The camera starts closing synchronously, before any await.
    expect(gateway.sessions.single.disposeCalls, 1);

    final second = session.dispose();
    gateway.sessions.single.disposeGate!.complete();
    await Future.wait([first, second]);

    expect(gateway.sessions.single.disposeCalls, 1);
  });

  test('opening for another owner releases the previous session first and '
      'notifies that owner', () async {
    var preemptedA = 0;
    var preemptedB = 0;
    await coordinator.open(owner: ownerA, onPreempted: () => preemptedA++);

    await coordinator.open(owner: ownerB, onPreempted: () => preemptedB++);

    expect(gateway.log, [
      'open #1',
      'dispose-start #1',
      'dispose-end #1',
      'open #2',
    ]);
    expect(gateway.maxOpenSessions, 1);
    expect(preemptedA, 1);
    expect(preemptedB, 0);
    expect(coordinator.activeOwner, same(ownerB));
  });

  test('reopening for the same owner does not report preemption', () async {
    var preempted = 0;
    await coordinator.open(owner: ownerA, onPreempted: () => preempted++);

    await coordinator.open(owner: ownerA, onPreempted: () => preempted++);

    expect(preempted, 0);
    expect(gateway.sessions.first.disposeCalls, 1);
    expect(gateway.maxOpenSessions, 1);
  });

  test('waits for a release in progress before opening again', () async {
    final first = await coordinator.open(owner: ownerA);
    gateway.sessions.single.disposeGate = Completer<void>();
    unawaited(first.dispose());

    final opening = coordinator.open(owner: ownerB);
    await pumpEventQueue();
    expect(gateway.log, ['open #1', 'dispose-start #1']);

    gateway.sessions.single.disposeGate!.complete();
    await opening;

    expect(gateway.log, [
      'open #1',
      'dispose-start #1',
      'dispose-end #1',
      'open #2',
    ]);
    expect(gateway.maxOpenSessions, 1);
  });

  test('runs concurrent opens one at a time', () async {
    var preemptedA = 0;
    gateway.openGate = Completer<void>();

    final openingA = coordinator.open(
      owner: ownerA,
      onPreempted: () => preemptedA++,
    );
    final openingB = coordinator.open(owner: ownerB);
    await pumpEventQueue();
    // The second open waits until the first one has finished.
    expect(gateway.log, ['open #1']);

    gateway.openGate!.complete();
    final sessionA = await openingA;
    await openingB;

    expect(gateway.log, [
      'open #1',
      'dispose-start #1',
      'dispose-end #1',
      'open #2',
    ]);
    expect(gateway.maxOpenSessions, 1);
    expect(preemptedA, 1);
    expect(coordinator.activeOwner, same(ownerB));

    // The preempted owner's own dispose is a harmless no-op.
    await sessionA.dispose();
    expect(gateway.sessions.first.disposeCalls, 1);
    expect(gateway.openSessions, 1);
  });

  test('reports open failures without blocking later opens', () async {
    gateway.openError = const CameraGatewayException('busy');

    await expectLater(
      coordinator.open(owner: ownerA),
      throwsA(isA<CameraGatewayException>()),
    );
    expect(coordinator.activeOwner, isNull);

    await coordinator.open(owner: ownerA);
    expect(gateway.openSessions, 1);
  });

  test('ignores dispose errors and still opens the next session', () async {
    final first = await coordinator.open(owner: ownerA);
    gateway.sessions.single.disposeError = StateError('already closed');

    await first.dispose();
    await coordinator.open(owner: ownerB);

    expect(gateway.openSessions, 1);
    expect(coordinator.activeOwner, same(ownerB));
  });

  test('refuses to capture from a released session', () async {
    final first = await coordinator.open(owner: ownerA);
    await coordinator.open(owner: ownerB);

    expect(first.capture, throwsA(isA<CameraGatewayException>()));
    expect(gateway.sessions.first.captureCalls, 0);
  });
}
