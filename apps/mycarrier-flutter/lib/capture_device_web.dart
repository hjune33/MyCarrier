import 'dart:async';
import 'dart:js_interop';
import 'dart:math' as math;
import 'dart:ui_web' as ui_web;

import 'package:flutter/widgets.dart';
import 'package:web/web.dart' as web;

import 'capture_device_types.dart';

CameraDevice createCaptureDevice() => _BrowserCamera();
int _nextCamera = 0;

class _BrowserCamera extends CameraDevice {
  final video = web.HTMLVideoElement();
  late final String viewType = 'mycarrier-guided-camera-${_nextCamera++}';
  web.MediaStream? stream;
  int generation = 0;
  bool disposed = false;
  double lastVideoTime = -1;
  late final JSFunction visibility;
  late final JSFunction pageHide;

  _BrowserCamera() {
    video.muted = true;
    video.autoplay = true;
    video.playsInline = true;
    video.style.width = '100%';
    video.style.height = '100%';
    video.style.objectFit = 'contain';
    video.setAttribute('aria-label', '캐리어 등록용 후면 카메라');
    ui_web.platformViewRegistry.registerViewFactory(viewType, (_) => video);
    visibility = ((web.Event _) {
      if (web.document.hidden && stream != null) stop();
    }).toJS;
    web.document.addEventListener('visibilitychange', visibility);
    pageHide = ((web.Event _) {
      stop();
    }).toJS;
    web.window.addEventListener('pagehide', pageHide);
  }

  @override
  bool get active => stream != null && stream!.active;
  @override
  Widget preview() => HtmlElementView(viewType: viewType);

  void closeStream(web.MediaStream value) {
    for (final track in value.getTracks().toDart) {
      track.stop();
    }
  }

  @override
  Future<void> open() async {
    if (!web.window.isSecureContext) {
      throw StateError('카메라는 HTTPS 주소에서 열어주세요.');
    }
    stop();
    final ticket = ++generation;
    try {
      // Called immediately by the registration button, in the top-level page.
      final pending = web.window.navigator.mediaDevices
          .getUserMedia(
            web.MediaStreamConstraints(
              audio: false.toJS,
              video: {
                'facingMode': {'ideal': 'environment'},
                'width': {'ideal': 1280},
                'height': {'ideal': 960},
              }.jsify()!,
            ),
          )
          .toDart
          .then((value) {
            if (disposed || ticket != generation || web.document.hidden) {
              closeStream(value);
              throw StateError('화면으로 돌아와 카메라를 다시 연결해주세요.');
            }
            return value;
          });
      final acquired = await pending.timeout(
        const Duration(seconds: 20),
        onTimeout: () {
          if (ticket == generation) generation++;
          throw StateError('권한 응답을 기다리다 중단했어요. 카메라 권한을 확인한 뒤 다시 연결해주세요.');
        },
      );
      stream = acquired;
      lastVideoTime = -1;
      video.srcObject = acquired;
      await video.play().toDart.timeout(const Duration(seconds: 8));
      if (disposed || ticket != generation) throw StateError('카메라 연결이 중단됐어요.');
      notifyListeners();
    } catch (error) {
      if (ticket == generation) stop();
      final text = error.toString();
      if (text.contains('NotAllowed') || text.contains('PermissionDenied')) {
        throw StateError('카메라 권한을 허용해주세요. 아이폰 설정 → 앱 → Chrome → 카메라도 확인해주세요.');
      }
      if (text.contains('NotReadable') || text.contains('TrackStart')) {
        throw StateError('다른 촬영 앱을 닫고 카메라를 다시 연결해주세요.');
      }
      if (text.contains('NotFound') || text.contains('DevicesNotFound')) {
        throw StateError('사용할 카메라를 찾지 못했어요. 카메라가 있는 휴대폰에서 열어주세요.');
      }
      rethrow;
    }
  }

  @override
  Future<CameraFrame> frame() async {
    if (!active || video.videoWidth == 0 || video.videoHeight == 0) {
      throw StateError('카메라 미리보기를 준비하고 있어요.');
    }
    final ticket = generation;
    if (video.currentTime <= lastVideoTime) {
      throw StateError('새 카메라 프레임을 기다리고 있어요.');
    }
    lastVideoTime = video.currentTime;
    final scale = math.min(
      1.0,
      1280 / math.max(video.videoWidth, video.videoHeight),
    );
    final width = (video.videoWidth * scale).round();
    final height = (video.videoHeight * scale).round();
    final canvas = web.HTMLCanvasElement()
      ..width = width
      ..height = height;
    canvas.context2D.drawImage(
      video,
      0,
      0,
      width.toDouble(),
      height.toDouble(),
    );
    final encoded = Completer<web.Blob>();
    canvas.toBlob(
      ((web.Blob? value) {
        if (value == null) {
          encoded.completeError(StateError('촬영 이미지를 만들지 못했어요.'));
        } else {
          encoded.complete(value);
        }
      }).toJS,
      'image/jpeg',
      .85.toJS,
    );
    final blob = await encoded.future.timeout(const Duration(seconds: 3));
    if (blob.size > 1024 * 1024) {
      throw StateError('사진이 너무 커요. 화면을 단순하게 조정해주세요.');
    }
    final buffer = await blob.arrayBuffer().toDart;
    if (ticket != generation || !active) {
      throw StateError('촬영이 중단됐어요. 다시 연결해주세요.');
    }
    return CameraFrame(buffer.toDart.asUint8List(), width, height);
  }

  @override
  void stop() {
    generation++;
    if (stream != null) closeStream(stream!);
    stream = null;
    video.srcObject = null;
    if (!disposed) notifyListeners();
  }

  @override
  void dispose() {
    disposed = true;
    web.document.removeEventListener('visibilitychange', visibility);
    web.window.removeEventListener('pagehide', pageHide);
    super.dispose();
  }
}
