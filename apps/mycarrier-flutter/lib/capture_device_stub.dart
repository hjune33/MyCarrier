import 'package:flutter/widgets.dart';

import 'capture_device_types.dart';

CameraDevice createCaptureDevice() => _UnavailableCamera();

class _UnavailableCamera extends CameraDevice {
  @override
  bool get active => false;
  @override
  Widget preview() => const Center(child: Text('자동 촬영은 HTTPS 웹에서 사용할 수 있어요.'));
  @override
  Future<void> open() async => throw StateError('자동 촬영은 HTTPS 웹에서 사용할 수 있어요.');
  @override
  Future<CameraFrame> frame() async => throw StateError('카메라가 연결되지 않았어요.');
  @override
  void stop() {}
}
