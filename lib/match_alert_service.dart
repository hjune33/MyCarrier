// ============================================================
//  match_alert_service.dart  —  "내 캐리어 찾음" 폰 알림 (안드로이드/iOS)
//
//  방식: 앱이 몇 초마다 서버 GET /notifications 를 확인하고,
//        새 매칭 알림이 생기면 폰 상단 알림을 띄운다. (Firebase 없이 동작)
//
//  · 캐리어 1개당 알림은 1번만: 수취대 카메라가 같은 캐리어를 여러 번 잡아도 한 번만 울림.
//    (알림 탭에서 '전체 삭제'하면 다시 받을 수 있음)
//  · 앱을 켜기 전에 쌓여 있던 알림은 울리지 않음 (켠 뒤 새로 생긴 것만).
//  · 앱이 화면에 있거나 백그라운드에 있을 때 동작. 앱을 완전히 종료하면 오지 않음.
//    → 완전 종료 상태에서도 받으려면 나중에 Firebase(FCM) 로 바꿔야 함.
//  · 로그인하면 내 계정 캐리어 알림만 울림 (서버 알림 목록은 전체 공용이라 앱에서 거름).
//    로그아웃하면 확인을 멈추고, 다시 로그인하면 그 계정 기준으로 새로 시작.
//  · 웹에서는 아무것도 하지 않음.
// ============================================================
import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';

import 'api_service.dart';

class MatchAlertService {
  static const pollInterval = Duration(seconds: 5);

  static final _plugin = FlutterLocalNotificationsPlugin();
  static Timer? _timer;
  static bool _busy = false;

  /// 지금까지 본 서버 알림 id. null = 아직 첫 조회 전(기준선 없음).
  static Set<int>? _seenIds;

  /// 이미 폰 알림을 띄운 캐리어 id (캐리어당 1번).
  static final Set<int> _alertedCarriers = {};

  static const _androidDetails = AndroidNotificationDetails(
    'carrier_found',
    '캐리어 도착 알림',
    channelDescription: '수취대 카메라가 내 캐리어를 찾으면 알려줍니다.',
    importance: Importance.max,
    priority: Priority.high,
  );
  static const _details = NotificationDetails(
    android: _androidDetails,
    iOS: DarwinNotificationDetails(),
  );

  /// 앱 시작 시 1번 호출. [onTap]: 사용자가 알림을 눌렀을 때 (예: 알림 탭으로 이동)
  static Future<void> start({VoidCallback? onTap}) async {
    if (kIsWeb || _timer != null) return;
    try {
      await _plugin.initialize(
        settings: const InitializationSettings(
          android: AndroidInitializationSettings('@mipmap/ic_launcher'),
          iOS: DarwinInitializationSettings(),
        ),
        onDidReceiveNotificationResponse: (_) => onTap?.call(),
      );
      // 안드로이드 13+ 는 알림 권한을 실행 중에 물어봐야 함 (iOS 는 initialize 에서 물어봄)
      await _plugin
          .resolvePlatformSpecificImplementation<
              AndroidFlutterLocalNotificationsPlugin>()
          ?.requestNotificationsPermission();
      final launch = await _plugin.getNotificationAppLaunchDetails();
      if (launch?.didNotificationLaunchApp ?? false) onTap?.call();
    } catch (e) {
      debugPrint('알림 초기화 실패: $e');
      return;
    }
    await _poll();
    _timer = Timer.periodic(pollInterval, (_) => _poll());
  }

  /// 로그아웃 시 호출: 확인을 멈추고 기록을 비움 (다음 로그인 때 새 기준선)
  static void stop() {
    _timer?.cancel();
    _timer = null;
    _seenIds = null;
    _alertedCarriers.clear();
  }

  static Future<void> _poll() async {
    if (_busy) return;
    _busy = true;
    try {
      final list = await ApiService.getNotifications()
          .timeout(const Duration(seconds: 8));
      // 로그인했으면 내 캐리어 id 만 (GET /carriers?account_id=...)
      Set<int>? mine;
      if (ApiService.accountId != null) {
        final carriers = await ApiService.getCarriers()
            .timeout(const Duration(seconds: 8));
        mine = {
          for (final c in carriers) ((c as Map)['carrier_id'] as num).toInt()
        };
      }
      final ids = <int>{};
      final carriersInList = <int>{};
      final fresh = <Map<String, dynamic>>[];
      for (final raw in list) {
        final n = Map<String, dynamic>.from(raw as Map);
        final id = (n['noti_id'] as num).toInt();
        ids.add(id);
        carriersInList.add((n['carrier_id'] as num).toInt());
        if (_seenIds != null && !_seenIds!.contains(id)) fresh.add(n);
      }
      _seenIds = ids;
      // 알림 목록을 지운 캐리어는 다음에 다시 알림을 받을 수 있게
      _alertedCarriers.retainAll(carriersInList);

      // 오래된 것부터 (서버는 최신순)
      for (final n in fresh.reversed) {
        final carrierId = (n['carrier_id'] as num).toInt();
        if (mine != null && !mine.contains(carrierId)) continue; // 남의 캐리어
        if (!_alertedCarriers.add(carrierId)) continue;
        final sim = (n['similarity'] as num?)?.toDouble();
        await _plugin.show(
          id: carrierId,
          title: '🧳 내 캐리어가 나왔어요!',
          body: '수취대 카메라가 캐리어 #$carrierId 를 찾았어요'
              '${sim != null ? ' (유사도 ${(sim * 100).toStringAsFixed(1)}%)' : ''}. '
              '수취대를 확인해 주세요.',
          notificationDetails: _details,
        );
      }
    } catch (_) {
      // 서버가 잠깐 안 될 때는 조용히 다음 주기에 재시도
    } finally {
      _busy = false;
    }
  }
}
