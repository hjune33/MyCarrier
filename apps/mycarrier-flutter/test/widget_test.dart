import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:naecarrier/main.dart';
import 'package:naecarrier/api_service.dart';

void main() {
  setUp(() {
    ApiService.csrf = '';
    ApiService.expired.value = false;
    AppState.carrierCount.value = 0;
    ApiService.client = MockClient((r) async {
      if (r.url.path == '/demo/session') {
        return http.Response(
          jsonEncode({'authenticated': true, 'csrf_token': 'test-csrf'}),
          200,
        );
      }
      if (r.url.path == '/carriers' ||
          r.url.path == '/notifications' ||
          r.url.path == '/arrivals') {
        return http.Response('[]', 200);
      }
      if (r.url.path == '/flight') {
        return http.Response('{"success":false}', 200);
      }
      return http.Response('{}', 200);
    });
  });
  test('Camera return and notification links select only known tabs', () {
    expect(
      initialTabForLocation(Uri.parse('https://demo.invalid/#/confirm')),
      4,
    );
    expect(
      initialTabForLocation(Uri.parse('https://demo.invalid/#/notifications')),
      3,
    );
    expect(initialTabForLocation(Uri.parse('https://demo.invalid/#/other')), 0);
  });
  testWidgets('Camera return tab survives the asynchronous login check', (
    tester,
  ) async {
    await tester.pumpWidget(const NaeCarrierApp(initialTab: 4));
    await tester.pumpAndSettle();
    expect(find.text('캐리어 확인'), findsOneWidget);
    expect(find.text('사진 올려서 확인'), findsOneWidget);
    expect(find.text('내 항공편'), findsNothing);
    await tester.pumpWidget(const SizedBox());
  });
  testWidgets('Original five tabs and branded home survive authentication', (
    tester,
  ) async {
    await tester.pumpWidget(const NaeCarrierApp());
    await tester.pumpAndSettle();
    for (final label in ['홈', '등록', '항공편', '알림', '확인']) {
      expect(find.text(label), findsOneWidget);
    }
    expect(find.text('내캐리어'), findsOneWidget);
    expect(find.text('여행의 끝까지, 내 캐리어를 지켜드려요'), findsOneWidget);
    await tester.tap(find.text('등록'));
    await tester.pumpAndSettle();
    expect(find.text('사진 5장 선택'), findsOneWidget);
    for (final label in guidedLabels) {
      expect(find.text(label), findsOneWidget);
    }
    expect(find.text('0/5장 준비됨'), findsOneWidget);
    expect(find.text('영상 등록 · 5방향 자동 촬영'), findsOneWidget);
    final register = tester.widget<FilledButton>(
      find.widgetWithText(FilledButton, '등록하기'),
    );
    expect(register.onPressed, isNull);
    await tester.tap(find.text('확인'));
    await tester.pumpAndSettle();
    expect(find.text('사진 올려서 확인'), findsOneWidget);
    expect(find.text('실시간 카메라'), findsNothing);
    expect(find.text('카메라 연결'), findsNothing);
    await tester.pumpWidget(const SizedBox());
  });
  testWidgets(
    'Expired session returns to login and does not show protected home',
    (tester) async {
      await tester.pumpWidget(const NaeCarrierApp());
      await tester.pumpAndSettle();
      ApiService.expired.value = true;
      await tester.pumpAndSettle();
      expect(find.text('데모 접속'), findsOneWidget);
      expect(find.text('내 항공편'), findsNothing);
      await tester.pumpWidget(const SizedBox());
    },
  );
  testWidgets(
    'ROI proposal requires explicit confirmation and preserves original source coordinates',
    (tester) async {
      final pixel =
          'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aSTkAAAAASUVORK5CYII=';
      Map<String, dynamic>? selected;
      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (context) => Scaffold(
              body: TextButton(
                onPressed: () async {
                  selected = await Navigator.push(
                    context,
                    MaterialPageRoute<Map<String, dynamic>>(
                      builder: (_) => RoiEditor(
                        proposal: {
                          'width': 400,
                          'height': 400,
                          'source_sha256': 'a' * 64,
                          'preview': 'data:image/png;base64,$pixel',
                          'candidates': [
                            {
                              'box': [40, 50, 300, 350],
                            },
                          ],
                        },
                      ),
                    ),
                  );
                },
                child: const Text('편집'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('편집'));
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(find.text('이 영역으로 사용'), 200);
      expect(
        tester
            .widget<FilledButton>(
              find.widgetWithText(FilledButton, '이 영역으로 사용'),
            )
            .onPressed,
        isNull,
      );
      await tester.scrollUntilVisible(find.text('탐지된 캐리어 선택'), -200);
      await tester.tap(find.byType(DropdownButtonFormField<int>));
      await tester.pumpAndSettle();
      await tester.tap(find.text('후보 1').last);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(find.text('이 영역으로 사용'), 200);
      await tester.tap(find.text('이 영역으로 사용'));
      await tester.pumpAndSettle();
      expect(selected, {
        'source_sha256': 'a' * 64,
        'box': [40.0, 50.0, 300.0, 350.0],
      });
    },
  );
  test('HTTP rejection is not reported as successful registration', () async {
    ApiService.client = MockClient(
      (r) async => http.Response(
        jsonEncode({'detail': '보호된 평가용 사진입니다.', 'reason': 'protected_image'}),
        422,
        headers: {'content-type': 'application/json; charset=utf-8'},
      ),
    );
    await expectLater(
      ApiService.getCarriers(),
      throwsA(isA<ApiError>().having((e) => e.status, 'status', 422)),
    );
  });
  test('Unauthorized response expires the current UI session', () async {
    ApiService.client = MockClient(
      (r) async => http.Response(
        '{"detail":"로그인해주세요."}',
        401,
        headers: {'content-type': 'application/json; charset=utf-8'},
      ),
    );
    await expectLater(ApiService.getCarriers(), throwsA(isA<ApiError>()));
    expect(ApiService.expired.value, isTrue);
  });
  test(
    'Five-photo API sends five files and the ordered registration views',
    () async {
      var called = false;
      ApiService.client = MockClient((request) async {
        called = true;
        expect(request.url.path, '/register');
        final body = latin1.decode(request.bodyBytes);
        expect(RegExp('name="files"').allMatches(body).length, 5);
        expect(body, contains('["front","side","back","top","bottom"]'));
        return http.Response('{"success":true,"image_count":5}', 200);
      });
      final result = await ApiService.registerImages(
        '',
        [
          for (var i = 0; i < 5; i++)
            (name: 'view-$i.png', bytes: Uint8List.fromList([i])),
        ],
        [
          for (var i = 0; i < 5; i++)
            {
              'source_sha256': '1' * 64,
              'box': [1, 1, 40, 40],
            },
        ],
      );
      expect(called, true);
      expect(result['image_count'], 5);
    },
  );
  test('Photo API rejects incomplete five-photo registration before network access', () async {
    var called = false;
    ApiService.client = MockClient((r) async {
      called = true;
      return http.Response('{}', 200);
    });
    expect(
      () => ApiService.registerImages('', [], []),
      throwsA(isA<ApiError>()),
    );
    expect(called, isFalse);
  });
  testWidgets(
    'Discovery banner stays inside the original app and repeated event does not create another banner',
    (tester) async {
      final rows = <Map<String, dynamic>>[];
      ApiService.client = MockClient(
        (r) async => http.Response(
          jsonEncode(r.url.path == '/notifications' ? rows : []),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      );
      await tester.pumpWidget(const MaterialApp(home: HomeShell()));
      await tester.pumpAndSettle();
      rows.add({
        'event_id': 1,
        'carrier_id': 1,
        'is_stale': false,
        'created_at': DateTime.now().toUtc().toIso8601String(),
      });
      await tester.pump(const Duration(seconds: 2));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      expect(find.text('유사한 캐리어 후보를 발견했어요'), findsOneWidget);
      expect(
        tester.getSize(find.byType(SnackBar)).width,
        lessThanOrEqualTo(390),
      );
      expect(
        tester.getBottomLeft(find.byType(SnackBar)).dy,
        lessThan(tester.getTopLeft(find.byIcon(Icons.home_outlined)).dy),
      );
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpAndSettle();
      expect(find.text('유사한 캐리어 후보를 발견했어요'), findsNothing);
      await tester.pumpWidget(const SizedBox());
    },
  );
}
