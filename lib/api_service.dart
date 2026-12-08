// api_service.dart — 백엔드(FastAPI) 연결 담당
import 'dart:async';
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

class ApiService {
  static final String baseUrl = _resolveBaseUrl();
  static int? accountId; // 로그인하면 설정됨 (유저별 캐리어 구분용)

  // 빌드 시 서버 주소 지정 (모바일 앱은 이걸로 배포 서버 주소를 넣음):
  //   flutter build apk --dart-define=API_BASE_URL=https://xxx.hf.space
  static const String _envBaseUrl = String.fromEnvironment('API_BASE_URL');

  static String _resolveBaseUrl() {
    if (_envBaseUrl.isNotEmpty) return _envBaseUrl;

    // 모바일 앱(안드로이드/iOS): Uri.base가 웹 주소가 아니므로 따로 처리
    if (!kIsWeb) {
      // 안드로이드 에뮬레이터에서 맥의 localhost = 10.0.2.2
      if (defaultTargetPlatform == TargetPlatform.android) {
        return 'http://10.0.2.2:8000';
      }
      return 'http://127.0.0.1:8000';   // iOS 시뮬레이터
    }

    final host = Uri.base.host;
    if (host.isEmpty || host == 'localhost' || host == '127.0.0.1') {
      return 'http://127.0.0.1:8000';
    }
    return Uri.base.origin;
  }

  // ---------- 인증 ----------
  static Future<Map<String, dynamic>> signup(String username, String password) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/signup'));
    req.fields['username'] = username;
    req.fields['password'] = password;
    final res = await http.Response.fromStream(await req.send());
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  static Future<Map<String, dynamic>> login(String username, String password) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/login'));
    req.fields['username'] = username;
    req.fields['password'] = password;
    final res = await http.Response.fromStream(await req.send());
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  // ---------- 항공편 ----------
  static Future<Map<String, dynamic>> getFlight(String flightNo) async {
    final res = await http.get(Uri.parse('$baseUrl/flight?flight_no=$flightNo'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  static Future<List<dynamic>> getArrivals() async {
    final res = await http.get(Uri.parse('$baseUrl/arrivals'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>;
  }

  // ---------- 등록 ----------
  static Future<Map<String, dynamic>> registerImages(
      String flightNo, List<({String name, Uint8List bytes})> files) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/register'));
    req.fields['flight_no'] = flightNo;
    if (accountId != null) req.fields['account_id'] = accountId.toString();
    for (final f in files) {
      req.files.add(http.MultipartFile.fromBytes('files', f.bytes, filename: f.name));
    }
    final streamed = await req.send().timeout(const Duration(seconds: 90));
    final res = await http.Response.fromStream(streamed);
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  static Future<Map<String, dynamic>> registerVideo(
      String flightNo, String name, Uint8List bytes) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/register_video'));
    req.fields['flight_no'] = flightNo;
    if (accountId != null) req.fields['account_id'] = accountId.toString();
    req.files.add(http.MultipartFile.fromBytes('file', bytes, filename: name));
    final streamed = await req.send().timeout(const Duration(seconds: 120));
    final res = await http.Response.fromStream(streamed);
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  // ---------- 매칭 ----------
  static Future<Map<String, dynamic>> matchImage(String name, Uint8List bytes) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/match'));
    if (accountId != null) req.fields['account_id'] = accountId.toString();
    req.files.add(http.MultipartFile.fromBytes('file', bytes, filename: name));
    final streamed = await req.send().timeout(const Duration(seconds: 90));
    final res = await http.Response.fromStream(streamed);
    return jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
  }

  // ---------- 알림 ----------
  static Future<List<dynamic>> getNotifications() async {
    final res = await http.get(Uri.parse('$baseUrl/notifications'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>;
  }

  static Future<void> clearNotifications() async {
    await http.delete(Uri.parse('$baseUrl/notifications'));
  }

  // ---------- 캐리어 목록/삭제 ----------
  static Future<List<dynamic>> getCarriers() async {
    final q = accountId != null ? '?account_id=$accountId' : '';
    final res = await http.get(Uri.parse('$baseUrl/carriers$q'));
    return jsonDecode(utf8.decode(res.bodyBytes)) as List<dynamic>;
  }

  static Future<void> deleteCarrier(int carrierId) async {
    await http.delete(Uri.parse('$baseUrl/carriers/$carrierId'));
  }

  static Future<void> deleteAllCarriers() async {
    await http.delete(Uri.parse('$baseUrl/carriers'));
  }
}
