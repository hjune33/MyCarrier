import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:naecarrier/main.dart';
import 'package:naecarrier/api_service.dart';
import 'package:naecarrier/capture_device_types.dart';
import 'package:naecarrier/guided_capture_gate.dart';

Map<String, dynamic> ready({
  String signature = '0000000000000000',
  bool acceptable = true,
}) => {
  'acceptable': acceptable,
  'signature': signature,
  'source_sha256': '1' * 64,
  'normalized_box': [.1, .1, .9, .9],
  'message': acceptable ? '잠시 유지해주세요.' : '흐려요. 다시 촬영해주세요.',
};

class SyntheticCamera extends CameraDevice {
  bool enabled = true;
  int count = 0;
  @override
  bool get active => enabled;
  @override
  Widget preview() => const ColoredBox(color: Colors.indigo);
  @override
  Future<void> open() async {
    enabled = true;
  }

  @override
  Future<CameraFrame> frame() async {
    final pixel = base64Decode(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aSTkAAAAASUVORK5CYII=',
    );
    return CameraFrame(Uint8List.fromList([...pixel, count++ % 255]), 640, 640);
  }

  @override
  void stop() {
    enabled = false;
    notifyListeners();
  }
}

void main() {
  test('Three fresh stable observations spanning 900ms trigger capture', () {
    final gate = GuidedCaptureGate();
    expect(gate.observe(ready(), 0), false);
    expect(gate.observe(ready(), 450), false);
    expect(gate.observe(ready(), 900), true);
  });
  test('Blur, movement and gaps reset the stability window', () {
    final gate = GuidedCaptureGate();
    gate.observe(ready(), 0);
    gate.observe(ready(), 600);
    expect(gate.observe(ready(acceptable: false), 1200), false);
    expect(gate.observe(ready(), 1800), false);
    expect(
      gate.observe({
        ...ready(),
        'normalized_box': [.3, .3, .9, .9],
      }, 2400),
      false,
    );
    expect(gate.stable, 1);
    expect(
      gate.observe({
        ...ready(),
        'normalized_box': [.3, .3, .9, .9],
      }, 5000),
      false,
    );
    expect(gate.stable, 1);
  });
  test('Next view waits for cooldown and scene change or explicit direction confirmation', () {
    final gate = GuidedCaptureGate();
    gate.next('0000000000000000', 1000);
    expect(gate.observe(ready(signature: 'ffffffffffffffff'), 2000), false);
    expect(gate.observe(ready(), 3100), false);
    expect(gate.stable, 0);
    gate.directionConfirmed = true;
    expect(gate.observe(ready(), 3200), false);
    expect(gate.observe(ready(), 3800), false);
    expect(gate.observe(ready(), 4400), true);
  });
  test('Changed view can capture automatically without a manual shutter', () {
    final gate = GuidedCaptureGate();
    gate.next('0000000000000000', 0);
    expect(gate.observe(ready(signature: 'ffffffffffffffff'), 2100), false);
    expect(gate.observe(ready(signature: 'ffffffffffffffff'), 2700), false);
    expect(gate.observe(ready(signature: 'ffffffffffffffff'), 3300), true);
  });
  test('Five-photo submission rejects incomplete or unconfirmed capture before HTTP', () async {
    var calls = 0;
    ApiService.client = MockClient((r) async {
      calls++;
      return http.Response('{}', 200);
    });
    expect(
      () => ApiService.registerGuided('', '', [], [], true),
      throwsA(isA<ApiError>()),
    );
    expect(calls, 0);
  });
  testWidgets(
    'Camera startup failure replaces waiting status with a retry action',
    (tester) async {
      final camera = SyntheticCamera()..enabled = false;
      await tester.pumpWidget(
        MaterialApp(
          home: GuidedRegistrationScreen(
            camera: camera,
            startup: CameraStartup(Future.error(StateError('권한 응답이 없어요.'))),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('카메라를 연결하지 못했어요. 권한을 확인한 뒤 다시 연결해주세요.'), findsOneWidget);
      expect(find.text('카메라 다시 연결'), findsOneWidget);
      expect(find.byType(CircularProgressIndicator), findsNothing);
      await tester.pumpWidget(const SizedBox());
    },
  );
  testWidgets('Low-quality frame shows retake guidance without progressing', (
    tester,
  ) async {
    var now = 0;
    ApiService.client = MockClient(
      (r) async => http.Response(
        jsonEncode(ready(acceptable: false)),
        200,
        headers: {'content-type': 'application/json; charset=utf-8'},
      ),
    );
    final camera = SyntheticCamera();
    await tester.pumpWidget(
      MaterialApp(
        home: GuidedRegistrationScreen(
          camera: camera,
          startup: CameraStartup(Future.value()),
          milliseconds: () => now,
        ),
      ),
    );
    for (var i = 0; i < 5; i++) {
      now += 650;
      await tester.pump(const Duration(milliseconds: 650));
      await tester.pump();
    }
    expect(find.text('정면을 찍어주세요'), findsOneWidget);
    expect(
      find.text('흐려요. 다시 촬영해주세요.'),
      findsOneWidget,
      reason: tester
          .widgetList<Text>(find.byType(Text))
          .map((w) => w.data)
          .join(' | '),
    );
    expect(find.text('0/5 촬영 완료'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
    expect(camera.active, false);
  });
  testWidgets(
    'Synthetic automatic flow captures five directions, reviews and submits once',
    (tester) async {
      var now = 0, submissions = 0;
      Map<String, dynamic>? registered;
      ApiService.client = MockClient((r) async {
        if (r.url.path == '/registration/guided/check') {
          final signature = (now ~/ 4000).isEven
              ? '0000000000000000'
              : 'ffffffffffffffff';
          return http.Response(
            jsonEncode(ready(signature: signature)),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        if (r.url.path == '/register/guided') {
          submissions++;
          final body = latin1.decode(r.bodyBytes);
          expect(RegExp('name="files"').allMatches(body).length, 5);
          expect(body, contains('name="views_confirmed"\r\n\r\ntrue'));
          return http.Response(
            '{"success":true,"carrier_id":1,"image_count":5}',
            200,
          );
        }
        return http.Response('{}', 200);
      });
      final camera = SyntheticCamera();
      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (context) => Scaffold(
              body: TextButton(
                onPressed: () async {
                  registered = await Navigator.push<Map<String, dynamic>>(
                    context,
                    MaterialPageRoute(
                      builder: (_) => GuidedRegistrationScreen(
                        camera: camera,
                        startup: CameraStartup(Future.value()),
                        milliseconds: () => now,
                      ),
                    ),
                  );
                },
                child: const Text('시작'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('시작'));
      await tester.pumpAndSettle();
      for (var i = 0; i < 55; i++) {
        now += 650;
        await tester.pump(const Duration(milliseconds: 650));
        await tester.pump();
      }
      expect(
        find.text('5/5 촬영 완료'),
        findsOneWidget,
        reason: tester
            .widgetList<Text>(find.byType(Text))
            .map((w) => w.data)
            .join(' | '),
      );
      expect(find.text('촬영한 사진을 확인해주세요'), findsOneWidget);
      for (final label in guidedLabels) {
        expect(find.text(label), findsOneWidget);
      }
      expect(camera.active, false);
      expect(submissions, 0);
      final button = find.widgetWithText(FilledButton, '이 5장으로 등록');
      await tester.ensureVisible(button);
      expect(tester.widget<FilledButton>(button).onPressed, isNull);
      await tester.ensureVisible(find.byType(CheckboxListTile));
      await tester.tap(find.byType(CheckboxListTile));
      await tester.pump();
      expect(tester.widget<FilledButton>(button).onPressed, isNotNull);
      await tester.ensureVisible(button);
      await tester.tap(button);
      await tester.pumpAndSettle();
      expect(submissions, 1);
      expect(registered?['image_count'], 5);
      await tester.pumpWidget(const SizedBox());
    },
  );
}
