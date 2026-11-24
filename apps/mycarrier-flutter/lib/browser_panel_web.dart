import 'dart:js_interop';

import 'package:flutter/widgets.dart';
import 'package:web/web.dart' as web;

/// Only the existing notification viewer is embedded in the main app.
class BrowserPanel extends StatefulWidget {
  final String mode;
  const BrowserPanel({super.key, required this.mode});
  @override
  State<BrowserPanel> createState() => _BrowserPanelState();
}

class _BrowserPanelState extends State<BrowserPanel> {
  web.HTMLIFrameElement? frame;
  @override
  void dispose() {
    frame?.contentWindow?.postMessage(
      'mycarrier-stop'.toJS,
      web.window.location.origin.toJS,
    );
    frame?.src = 'about:blank';
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => HtmlElementView.fromTagName(
    tagName: 'iframe',
    onElementCreated: (element) {
      final iframe = element as web.HTMLIFrameElement;
      frame = iframe;
      iframe.title = '실시간 알림 연결';
      iframe.style.border = '0';
      iframe.style.width = '100%';
      iframe.style.height = '100%';
      iframe.allow = "camera 'none'; microphone 'none'";
      iframe.src = '/static/flutter-camera.html?mode=viewer';
    },
  );
}
