// ============================================================
//  camera_web_embed.dart  —  Flutter 웹 앱 "안에" 카메라 페이지 끼워넣기
//  · /static/carrier-camera.html 을 iframe으로 임베드 (allow: camera)
//  · 등록 완료되면 postMessage 받아서 자동으로 pop (앱으로 복귀)
//
//  ⚠️ 웹 전용 파일! 모바일(android/ios) 빌드에는 넣지 마세요.
//     (dart:html / dart:ui_web 은 웹에서만 컴파일됨)
//
//  [연결] 등록 화면의 "카메라로 촬영 등록" 버튼에서:
//     final r = await Navigator.of(context).push<Map>(
//       MaterialPageRoute(builder: (_) => const CameraWebEmbed()));
//     if (r != null && r['type'] == 'carrier-registered') { /* 목록 새로고침 등 */ }
//
//  ※ Flutter 3.10 미만이면 아래 'dart:ui_web' 를 'dart:ui' 로 바꾸세요.
// ============================================================
import 'dart:html' as html;
import 'dart:ui_web' as ui_web;
import 'package:flutter/material.dart';
import 'api_service.dart';

class CameraWebEmbed extends StatefulWidget {
  /// 카메라 페이지 주소 (같은 서버면 상대경로 그대로)
  final String src;
  const CameraWebEmbed({super.key, this.src = '/carrier-camera.html'});

  @override
  State<CameraWebEmbed> createState() => _CameraWebEmbedState();
}

class _CameraWebEmbedState extends State<CameraWebEmbed> {
  static int _seq = 0;
  late final String _viewType;
  late final html.IFrameElement _iframe;
  html.EventListener? _onMessage;

  @override
  void initState() {
    super.initState();
    _viewType = 'carrier-cam-${_seq++}';

    var _src = widget.src;
    if (ApiService.accountId != null) {
      _src += (_src.contains('?') ? '&' : '?') + 'account_id=' + ApiService.accountId.toString();
    }
    _iframe = html.IFrameElement()
      ..src = _src
      ..allow = 'camera;microphone' // ★ iframe 안에서 카메라 허용
      ..style.border = 'none'
      ..style.width = '100%'
      ..style.height = '100%';

    // iframe 등록
    ui_web.platformViewRegistry
        .registerViewFactory(_viewType, (int _) => _iframe);

    // 카메라 페이지 → 앱 으로 오는 신호 수신
    _onMessage = (event) {
      if (event is! html.MessageEvent) return;
      final data = event.data;
      if (data is Map) {
        if (data['type'] == 'carrier-registered') {
          if (mounted) Navigator.of(context).pop(data); // 등록완료 → 복귀
        } else if (data['type'] == 'carrier-camera-close') {
          if (mounted) Navigator.of(context).maybePop(); // 닫기
        }
      }
    };
    html.window.addEventListener('message', _onMessage!);
  }

  @override
  void dispose() {
    if (_onMessage != null) {
      html.window.removeEventListener('message', _onMessage!);
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(
        child: HtmlElementView(viewType: _viewType),
      ),
    );
  }
}
