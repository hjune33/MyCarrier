// api_service.dart — 백엔드(FastAPI) 연결 담당
// lib/ 폴더 안에 두고, main.dart에서  import 'api_service.dart';  로 불러씀.

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

class ApiService {
  // baseUrl 자동 결정:
  //   · 배포(클라우드 웹) → 웹앱이 열린 그 주소 그대로 (백엔드가 같이 서빙)
  //   · 로컬 개발        → http://127.0.0.1:8000
  // ※ 안드로이드 에뮬레이터로 로컬 테스트 시에만 아래를 10.0.2.2:8000 로 바꾸기
  static final String baseUrl = _resolveBaseUrl();

  static String _resolveBaseUrl() {
    final host = Uri.base.host;
    if (host.isEmpty || host == 'localhost' || host == '127.0.0.1') {
      return 'http://127.0.0.1:8000';   // 로컬 개발
    }
    return Uri.base.origin;             // 배포: 같은 오리진 (예: https://xxx.hf.space)
  }

  /// 편명 → 수취대/도착시간 조회
  static Future<Map<String, dynamic>> getFlight(String flightNo) async {
    final res = await http.get(Uri.parse('$baseUrl/flight?flight_no=$flightNo'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  /// 현재 도착 편명 목록 (편명 몰라도 골라서 조회)
  static Future<List<dynamic>> getArrivals() async {
    final res = await http.get(Uri.parse('$baseUrl/arrivals'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>;
  }

  /// 캐리어 등록 — 사진 여러 장 (bytes, 웹·모바일 공통)
  static Future<Map<String, dynamic>> registerImages(
      String flightNo, List<({String name, Uint8List bytes})> files) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/register'));
    req.fields['flight_no'] = flightNo;
    for (final f in files) {
      req.files.add(http.MultipartFile.fromBytes('files', f.bytes, filename: f.name));
    }
    final streamed = await req.send().timeout(const Duration(seconds: 90));
    final res = await http.Response.fromStream(streamed);
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  /// 캐리어 등록 — 영상 1개 (bytes)
  static Future<Map<String, dynamic>> registerVideo(
      String flightNo, String name, Uint8List bytes) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/register_video'));
    req.fields['flight_no'] = flightNo;
    req.files.add(http.MultipartFile.fromBytes('file', bytes, filename: name));
    final streamed = await req.send().timeout(const Duration(seconds: 120));
    final res = await http.Response.fromStream(streamed);
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  /// 매칭 — 벨트 사진 1장 → 내 캐리어 맞는지 판정
  static Future<Map<String, dynamic>> matchImage(
      String name, Uint8List bytes) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/match'));
    req.files.add(http.MultipartFile.fromBytes('file', bytes, filename: name));
    final streamed = await req.send().timeout(const Duration(seconds: 90));
    final res = await http.Response.fromStream(streamed);
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  /// 알림 목록 (매칭 성공 기록)
  static Future<List<dynamic>> getNotifications() async {
    final res = await http.get(Uri.parse('$baseUrl/notifications'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>;
  }

  /// 알림 전체 삭제
  static Future<void> clearNotifications() async {
    await http.delete(Uri.parse('$baseUrl/notifications'));
  }

  /// 등록된 캐리어 목록
  static Future<List<dynamic>> getCarriers() async {
    final res = await http.get(Uri.parse('$baseUrl/carriers'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>;
  }

  /// 캐리어 1개 삭제
  static Future<void> deleteCarrier(int carrierId) async {
    await http.delete(Uri.parse('$baseUrl/carriers/$carrierId'));
  }

  /// 전체 삭제 (테스트 정리용)
  static Future<void> deleteAllCarriers() async {
    await http.delete(Uri.parse('$baseUrl/carriers'));
  }
}
