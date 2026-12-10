// ============================================================
//  camera_native_capture.dart  —  안드로이드/iOS 앱용 캐리어 촬영 등록
//  · 웹은 camera_web_embed.dart(서버의 carrier-camera.html, AI 자동촬영)를 쓰고,
//    폰 앱에서는 이 파일이 대신 쓰인다 (main.dart의 조건부 import).
//    → 폰 앱은 http 서버 페이지에서 브라우저 카메라를 쓸 수 없고,
//      dart:html 은 모바일에서 컴파일되지 않기 때문.
//  · 정면 → 측면 → 후면 3컷을 폰 기본 카메라로 찍어서 웹과 같은 POST /register 로 보낸다.
//  · 결과는 웹 버전과 같은 형식으로 pop:
//      {'type': 'carrier-registered', 'carrier_id': ...}
// ============================================================
import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'api_service.dart';

const _kBlue = Color(0xFF2563EB);
const _kGreen = Color(0xFF16A34A);
const _shotNames = ['정면', '측면', '후면'];

/// main.dart 는 웹/모바일 구분 없이 CameraWebEmbed() 를 쓴다.
/// 모바일에서는 이 클래스가 그 자리에 들어간다. (src 는 웹 전용이라 무시)
class CameraWebEmbed extends StatefulWidget {
  final String src;
  const CameraWebEmbed({super.key, this.src = '/carrier-camera.html'});

  @override
  State<CameraWebEmbed> createState() => _NativeCaptureState();
}

class _NativeCaptureState extends State<CameraWebEmbed> {
  final _picker = ImagePicker();
  final List<({String name, Uint8List bytes})> _shots = [];
  bool _sending = false;
  String? _error;

  Future<void> _take() async {
    final XFile? x;
    try {
      x = await _picker.pickImage(
          source: ImageSource.camera, maxWidth: 1600, imageQuality: 90);
    } catch (e) {
      setState(() => _error = '카메라를 열 수 없어요. 앱 설정에서 카메라 권한을 확인해 주세요.');
      return;
    }
    if (x == null) return;
    final bytes = await x.readAsBytes();
    setState(() {
      _error = null;
      _shots.add((name: '${_shots.length}_${_shotNames[_shots.length]}.jpg', bytes: bytes));
    });
    if (_shots.length == _shotNames.length) await _submit();
  }

  Future<void> _submit() async {
    setState(() {
      _sending = true;
      _error = null;
    });
    try {
      final d = await ApiService.registerImages('', _shots);
      if (!mounted) return;
      if (d['success'] == true) {
        Navigator.of(context).pop(<String, dynamic>{
          ...d,
          'type': 'carrier-registered',
          'carrier_id': d['carrier_id'],
        });
        return;
      }
      final problems = (d['problems'] as List?)?.join('\n') ?? '';
      setState(() {
        _sending = false;
        _shots.clear();
        _error = '${d['message'] ?? '등록 실패'}\n$problems'.trim();
      });
    } on TimeoutException {
      setState(() {
        _sending = false;
        _error = '응답이 너무 오래 걸려요. 잠시 후 다시 시도해 주세요.';
      });
    } catch (_) {
      setState(() {
        _sending = false;
        _error = '서버 연결 실패 — 인터넷 연결과 서버 주소를 확인해 주세요.';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final done = _shots.length;
    final next = done < _shotNames.length ? _shotNames[done] : null;
    return Scaffold(
      appBar: AppBar(title: const Text('캐리어 촬영 등록')),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Text('정면 → 측면 → 후면 순서로 3장을 찍어주세요.\n'
                  '캐리어를 닫고 손잡이는 접은 상태로, 캐리어만 화면에 꽉 차게 찍으면 인식이 좋아요.',
                  style: TextStyle(fontSize: 13, color: Colors.black54)),
              const SizedBox(height: 20),
              Row(
                children: [
                  for (var i = 0; i < _shotNames.length; i++)
                    Expanded(
                      child: Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 4),
                        child: _slot(i),
                      ),
                    ),
                ],
              ),
              const SizedBox(height: 24),
              if (_sending)
                const Center(
                    child: Column(children: [
                  CircularProgressIndicator(),
                  SizedBox(height: 12),
                  Text('등록 중... (최대 1분 정도 걸릴 수 있어요)'),
                ]))
              else if (next != null)
                ElevatedButton.icon(
                  onPressed: _take,
                  icon: const Icon(Icons.camera_alt),
                  label: Text('$next 촬영하기 (${done + 1}/3)'),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _kBlue,
                    foregroundColor: Colors.white,
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    textStyle: const TextStyle(
                        fontSize: 16, fontWeight: FontWeight.bold),
                  ),
                ),
              if (done > 0 && !_sending) ...[
                const SizedBox(height: 8),
                TextButton(
                  onPressed: () => setState(() => _shots.removeLast()),
                  child: const Text('마지막 사진 다시 찍기'),
                ),
              ],
              if (_error != null) ...[
                const SizedBox(height: 12),
                Text(_error!, style: const TextStyle(color: Colors.red)),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _slot(int i) {
    final has = i < _shots.length;
    return Column(
      children: [
        AspectRatio(
          aspectRatio: 3 / 4,
          child: Container(
            clipBehavior: Clip.antiAlias,
            decoration: BoxDecoration(
              color: const Color(0xFFF1F4F9),
              borderRadius: BorderRadius.circular(10),
              border: Border.all(
                  color: has ? _kGreen : const Color(0xFFE5E8EF), width: 2),
            ),
            child: has
                ? Image.memory(_shots[i].bytes, fit: BoxFit.cover)
                : const Icon(Icons.luggage, color: Colors.black26, size: 32),
          ),
        ),
        const SizedBox(height: 6),
        Text(_shotNames[i],
            style: TextStyle(
                fontSize: 12,
                fontWeight: FontWeight.w600,
                color: has ? _kGreen : Colors.black54)),
      ],
    );
  }
}
