import 'dart:typed_data';

import 'package:flutter/widgets.dart';

class CameraFrame {
  final Uint8List bytes;
  final int width, height;
  const CameraFrame(this.bytes, this.width, this.height);
}

/// Camera permission must start in the tap handler, before the route mounts.
/// Preserve even an immediate failure as data until the screen can display it.
class CameraStartup {
  final Future<Object?> result;
  CameraStartup(Future<void> operation)
    : result = operation.then<Object?>(
        (_) => null,
        onError: (Object error) => error,
      );
}

abstract class CameraDevice extends ChangeNotifier {
  bool get active;
  Widget preview();
  Future<void> open();
  Future<CameraFrame> frame();
  void stop();
  @override
  void dispose() {
    stop();
    super.dispose();
  }
}
