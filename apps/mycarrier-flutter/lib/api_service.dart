import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

class ApiError implements Exception {
  final String message;
  final int status;
  ApiError(this.message, this.status);
  @override
  String toString() => message;
}

/// The browser uses the same HTTPS origin and HttpOnly cookie as the model API.
class ApiService {
  static http.Client client = http.Client();
  static String csrf = '';
  static final expired = ValueNotifier(false);
  static final String baseUrl = resolveBaseUrl(Uri.base, kIsWeb);

  static String resolveBaseUrl(Uri page, bool web) {
    const configured = String.fromEnvironment('API_BASE_URL');
    if (configured.isNotEmpty) {
      final uri = Uri.parse(configured);
      if (web && uri.origin != page.origin) {
        throw StateError('웹앱과 API는 같은 HTTPS 주소를 사용해야 합니다.');
      }
      return configured.replaceAll(RegExp(r'/$'), '');
    }
    if (web && page.hasAuthority) return page.origin;
    return defaultTargetPlatform == TargetPlatform.android
        ? 'http://10.0.2.2:8033'
        : 'http://127.0.0.1:8033';
  }

  static Uri uri(String path, [Map<String, String>? query]) =>
      Uri.parse('$baseUrl$path').replace(queryParameters: query);

  static dynamic decode(http.Response response) {
    dynamic value;
    try {
      value = jsonDecode(utf8.decode(response.bodyBytes));
    } catch (_) {
      throw ApiError('서버 응답을 읽지 못했어요. 다시 시도해주세요.', response.statusCode);
    }
    if (response.statusCode == 401) expired.value = true;
    if (response.statusCode < 200 ||
        response.statusCode >= 300 ||
        value is Map && value['success'] == false) {
      final message = value is Map ? value['detail'] ?? value['message'] : null;
      throw ApiError(
        message is String ? message : '요청을 처리하지 못했어요. 잠시 후 다시 시도해주세요.',
        response.statusCode,
      );
    }
    return value;
  }

  static Future<dynamic> get(String path, [Map<String, String>? query]) async =>
      decode(
        await client.get(uri(path, query)).timeout(const Duration(seconds: 15)),
      );
  static Future<Map<String, dynamic>> session() async {
    final data = Map<String, dynamic>.from(await get('/demo/session'));
    csrf = data['csrf_token'] ?? '';
    expired.value = data['authenticated'] != true;
    return data;
  }

  static Future<void> login(String password) async {
    decode(
      await client
          .post(
            uri('/demo/login'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'password': password}),
          )
          .timeout(const Duration(seconds: 15)),
    );
    await session();
  }

  static Future<void> logout() async {
    decode(
      await client
          .post(uri('/demo/logout'), headers: {'X-CSRF-Token': csrf})
          .timeout(const Duration(seconds: 15)),
    );
    csrf = '';
    expired.value = true;
  }

  static Future<Map<String, dynamic>> upload(
    String path,
    List<({String name, Uint8List bytes})> files, {
    Map<String, String> fields = const {},
  }) async {
    final request = http.MultipartRequest('POST', uri(path));
    request.headers['X-CSRF-Token'] = csrf;
    request.fields.addAll(fields);
    for (final file in files) {
      if (file.bytes.length > 12 * 1024 * 1024) {
        throw ApiError('사진은 한 장에 12MB 이내로 선택해주세요.', 413);
      }
      request.files.add(
        http.MultipartFile.fromBytes(
          ['/register', '/register/guided'].contains(path) ? 'files' : 'file',
          file.bytes,
          filename: file.name,
        ),
      );
    }
    final response = await client
        .send(request)
        .then(http.Response.fromStream)
        .timeout(const Duration(seconds: 45));
    return Map<String, dynamic>.from(decode(response));
  }

  static Future<Map<String, dynamic>> proposals(String name, Uint8List bytes) =>
      upload('/roi/proposals', [(name: name, bytes: bytes)]);

  static Future<Map<String, dynamic>> checkGuided(
    Uint8List bytes,
    List<double>? region, {
    Future<void>? cancel,
  }) async {
    final abort = Completer<void>();
    cancel?.then((_) {
      if (!abort.isCompleted) abort.complete();
    });
    final request = http.AbortableMultipartRequest(
      'POST',
      uri('/registration/guided/check'),
      abortTrigger: abort.future,
    );
    request.headers['X-CSRF-Token'] = csrf;
    request.files.add(
      http.MultipartFile.fromBytes('file', bytes, filename: 'capture.jpg'),
    );
    if (region != null) request.fields['region'] = jsonEncode(region);
    final timer = Timer(const Duration(seconds: 6), () {
      if (!abort.isCompleted) abort.complete();
    });
    try {
      final response = await client
          .send(request)
          .then(http.Response.fromStream);
      return Map<String, dynamic>.from(decode(response));
    } on http.RequestAbortedException {
      throw ApiError('연결이 늦어 촬영을 보류했어요. 네트워크를 확인해주세요.', 408);
    } finally {
      timer.cancel();
    }
  }

  static Future<Map<String, dynamic>> registerGuided(
    String name,
    String flightNo,
    List<Uint8List> photos,
    List<List<double>?> regions,
    bool confirmed,
  ) {
    if (photos.length != 5 || regions.length != 5 || !confirmed) {
      throw ApiError('같은 캐리어의 다섯 방향 촬영과 확인이 필요해요.', 422);
    }
    return upload(
      '/register/guided',
      [for (var i = 0; i < 5; i++) (name: 'view-$i.jpg', bytes: photos[i])],
      fields: {
        'display_name': name,
        'flight_no': flightNo,
        'regions': jsonEncode(regions),
        'views_confirmed': 'true',
      },
    );
  }

  static Future<Map<String, dynamic>> registerImages(
    String flightNo,
    List<({String name, Uint8List bytes})> files,
    List<Map<String, dynamic>> rois, {
    String name = '',
  }) {
    if (files.length != 5 || rois.length != 5) {
      throw ApiError('정면·측면·후면·상단·하단 사진 5장과 영역 확인이 필요해요.', 422);
    }
    return upload(
      '/register',
      files,
      fields: {
        'flight_no': flightNo,
        'display_name': name,
        'different_angles_confirmed': 'true',
        'rois': jsonEncode(rois),
        'views': jsonEncode(['front', 'side', 'back', 'top', 'bottom']),
      },
    );
  }

  static Future<Map<String, dynamic>> matchImage(
    String name,
    Uint8List bytes,
    Map<String, dynamic> roi, {
    int? target,
  }) => upload(
    '/search',
    [(name: name, bytes: bytes)],
    fields: {
      'roi': jsonEncode(roi),
      if (target != null) 'target_carrier_id': '$target',
    },
  );
  static Future<Map<String, dynamic>> getFlight(String flightNo) async =>
      Map<String, dynamic>.from(await get('/flight', {'flight_no': flightNo}));
  static Future<List<dynamic>> getArrivals() async =>
      List<dynamic>.from(await get('/arrivals'));
  static Future<List<dynamic>> getCarriers() async =>
      List<dynamic>.from(await get('/carriers'));
  static Future<List<dynamic>> getNotifications() async =>
      List<dynamic>.from(await get('/notifications'));
  static Future<Uint8List> savedPhoto(int carrierId, String view) async {
    final response = await client
        .get(uri('/carriers/$carrierId/photos/$view', {'preview': 'true'}))
        .timeout(const Duration(seconds: 15));
    if (response.statusCode != 200) decode(response);
    return response.bodyBytes;
  }

  static Future<void> deleteCarrier(int id) async => decode(
    await client
        .delete(uri('/carriers/$id'), headers: {'X-CSRF-Token': csrf})
        .timeout(const Duration(seconds: 15)),
  );
}
