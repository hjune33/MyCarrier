import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import 'api_service.dart';

import 'package:image_picker/image_picker.dart' hide CameraDevice;

import 'dart:math' as math;

import 'browser_panel.dart';
import 'capture_device.dart';
import 'guided_capture_gate.dart';
part 'carrier_screens.dart';
part 'roi_editor.dart';
part 'guided_registration_screen.dart';

void main() {
  // Flutter can normalize its route before the async login check finishes.
  // Capture the return tab while the original page URL is still available.
  runApp(NaeCarrierApp(initialTab: initialTabForLocation(Uri.base)));
}

int initialTabForLocation(Uri location) => switch (location.fragment) {
  'confirm' || '/confirm' => 4,
  'notifications' || '/notifications' => 3,
  _ => 0,
};

// ===== 앱 공유 상태 =====
class AppState {
  static final ValueNotifier<String?> flightNo = ValueNotifier(null);
  static final ValueNotifier<int> carrierCount = ValueNotifier(0);
}

// ===== 색상 테마 =====
const kNavy = Color(0xFF1E2A44);
const kBlue = Color(0xFF2563EB);
const kBg = Color(0xFFF4F6FA);
const kGreen = Color(0xFF16A34A);
const kCardBorder = Color(0xFFE5E8EF);

class NaeCarrierApp extends StatelessWidget {
  final int initialTab;
  const NaeCarrierApp({super.key, this.initialTab = 0});
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: '내캐리어',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        scaffoldBackgroundColor: kBg,
        primaryColor: kBlue,
        colorScheme: ColorScheme.fromSeed(seedColor: kBlue),
      ),
      home: DemoGate(initialTab: initialTab),
    );
  }
}

// ===== 하단 탭 (현황 탭 제거 → 5개) =====
class HomeShell extends StatefulWidget {
  final int initialTab;
  const HomeShell({super.key, this.initialTab = 0});
  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  final messenger = GlobalKey<ScaffoldMessengerState>();
  Timer? notificationTimer;
  bool polling = false, initializedNotifications = false;
  final seenNotifications = <int>{};
  late int _index;

  @override
  void initState() {
    super.initState();
    _index = widget.initialTab;
    ApiService.getCarriers()
        .then((list) {
          if (mounted) AppState.carrierCount.value = list.length;
        })
        .catchError((Object _) {});
    pollNotifications();
    notificationTimer = Timer.periodic(
      const Duration(seconds: 2),
      (_) => pollNotifications(),
    );
  }

  Future<void> pollNotifications() async {
    if (polling) return;
    polling = true;
    try {
      final rows = await ApiService.getNotifications();
      if (!mounted) return;
      for (final event in rows.reversed) {
        final id = event['event_id'] as int;
        if (!seenNotifications.add(id)) continue;
        final created = DateTime.tryParse(event['created_at'] ?? '');
        final age = created == null
            ? null
            : DateTime.now().difference(created).inMilliseconds;
        if (initializedNotifications &&
            event['is_stale'] != true &&
            age != null &&
            age >= -5000 &&
            age <= 5000) {
          messenger.currentState?.showSnackBar(
            SnackBar(
              content: const Text('유사한 캐리어 후보를 발견했어요'),
              behavior: SnackBarBehavior.floating,
              persist: false,
              backgroundColor: kNavy,
              action: SnackBarAction(label: '알림 확인', onPressed: () => _goTo(3)),
            ),
          );
        }
      }
      initializedNotifications = true;
    } catch (_) {
      // A 401 is handled by DemoGate. Never invent a discovery.
    } finally {
      polling = false;
    }
  }

  @override
  void dispose() {
    notificationTimer?.cancel();
    super.dispose();
  }

  void _goTo(int i) => setState(() => _index = i);

  @override
  Widget build(BuildContext context) {
    final pages = [
      HomeScreen(onNavigate: _goTo), // 0 홈
      const RegisterCarrierScreen(), // 1 등록
      const FlightScreen(), // 2 항공편(등록+현황 통합)
      const NotificationScreen(), // 3 알림
      const DetectCompareScreen(), // 4 확인
    ];
    return Scaffold(
      backgroundColor: const Color(0xFFDDE1E8),
      body: Center(
        child: Container(
          width: math.min(390, MediaQuery.sizeOf(context).width),
          constraints: BoxConstraints(
            maxHeight: MediaQuery.sizeOf(context).width <= 430
                ? double.infinity
                : 844,
          ),
          decoration: BoxDecoration(
            color: kBg,
            borderRadius: BorderRadius.circular(
              MediaQuery.sizeOf(context).width <= 430 ? 0 : 32,
            ),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withValues(alpha: 0.12),
                blurRadius: 30,
                offset: const Offset(0, 10),
              ),
            ],
          ),
          clipBehavior: Clip.antiAlias,
          child: ScaffoldMessenger(
            key: messenger,
            child: Scaffold(
              backgroundColor: kBg,
              body: pages[_index],
              bottomNavigationBar: SafeArea(
                top: false,
                child: _buildBottomNav(),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildBottomNav() {
    final items = [
      (Icons.home_outlined, '홈'),
      (Icons.add_box_outlined, '등록'),
      (Icons.flight_outlined, '항공편'),
      (Icons.notifications_outlined, '알림'),
      (Icons.verified_outlined, '확인'),
    ];
    return Container(
      padding: const EdgeInsets.symmetric(vertical: 8),
      decoration: const BoxDecoration(
        color: Colors.white,
        border: Border(top: BorderSide(color: kCardBorder)),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceAround,
        children: List.generate(items.length, (i) {
          final selected = i == _index;
          return GestureDetector(
            onTap: () => _goTo(i),
            behavior: HitTestBehavior.opaque,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  items[i].$1,
                  color: selected ? kBlue : Colors.grey,
                  size: 22,
                ),
                const SizedBox(height: 4),
                Text(
                  items[i].$2,
                  style: TextStyle(
                    fontSize: 10,
                    color: selected ? kBlue : Colors.grey,
                    fontWeight: selected ? FontWeight.bold : FontWeight.normal,
                  ),
                ),
              ],
            ),
          );
        }),
      ),
    );
  }
}

// ===================================================
// 0. 홈
// ===================================================
class HomeScreen extends StatelessWidget {
  final void Function(int) onNavigate;
  const HomeScreen({super.key, required this.onNavigate});

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          padding: const EdgeInsets.fromLTRB(20, 56, 20, 20),
          decoration: const BoxDecoration(
            color: kNavy,
            borderRadius: BorderRadius.vertical(bottom: Radius.circular(24)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: const [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    '내캐리어',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 22,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  Icon(Icons.luggage, color: Colors.white),
                ],
              ),
              SizedBox(height: 6),
              Text(
                '여행의 끝까지, 내 캐리어를 지켜드려요',
                style: TextStyle(color: Colors.white70, fontSize: 13),
              ),
            ],
          ),
        ),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                // 내 항공편
                const Text(
                  '내 항공편',
                  style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                ),
                const SizedBox(height: 10),
                ValueListenableBuilder<String?>(
                  valueListenable: AppState.flightNo,
                  builder: (_, flight, _) {
                    if (flight == null) {
                      return _tappableCard(
                        onTap: () => onNavigate(2),
                        child: Row(
                          children: const [
                            Icon(Icons.flight_takeoff, color: kBlue),
                            SizedBox(width: 12),
                            Expanded(
                              child: Text(
                                '아직 등록한 항공편이 없어요.\n탭해서 항공편을 등록하세요.',
                                style: TextStyle(fontSize: 13),
                              ),
                            ),
                            Icon(Icons.chevron_right, color: Colors.grey),
                          ],
                        ),
                      );
                    }
                    return _FlightLiveCard(
                      flightNo: flight,
                      onTap: () => onNavigate(2),
                    );
                  },
                ),
                const SizedBox(height: 20),

                // 내 캐리어 (등록할 때마다 카드가 하나씩 쌓임)
                const Text(
                  '내 캐리어',
                  style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                ),
                const SizedBox(height: 10),
                ValueListenableBuilder<int>(
                  valueListenable: AppState.carrierCount,
                  builder: (context, count, _) {
                    if (count == 0) {
                      return _tappableCard(
                        onTap: () => onNavigate(1),
                        child: Row(
                          children: const [
                            Icon(Icons.luggage, color: Colors.grey),
                            SizedBox(width: 12),
                            Expanded(
                              child: Text(
                                '등록한 캐리어가 없어요.\n탭해서 등록하세요.',
                                style: TextStyle(fontSize: 13),
                              ),
                            ),
                            Icon(Icons.chevron_right, color: Colors.grey),
                          ],
                        ),
                      );
                    }
                    return FutureBuilder<List<dynamic>>(
                      future: ApiService.getCarriers(),
                      builder: (ctx, snap) {
                        if (snap.hasError) {
                          return const Text('등록 목록을 불러오지 못했어요.');
                        }
                        if (!snap.hasData) {
                          return const Padding(
                            padding: EdgeInsets.all(12),
                            child: Center(child: CircularProgressIndicator()),
                          );
                        }
                        final list = snap.data!;
                        return Column(
                          children: [
                            for (int i = 0; i < list.length; i++)
                              Padding(
                                padding: const EdgeInsets.only(bottom: 10),
                                child: carrierCard(
                                  list[i],
                                  label: carrierLabel(list.length, i),
                                  onDelete: () async {
                                    await ApiService.deleteCarrier(
                                      list[i]['carrier_id'],
                                    );
                                    final left = await ApiService.getCarriers();
                                    AppState.carrierCount.value = left.length;
                                  },
                                ),
                              ),
                          ],
                        );
                      },
                    );
                  },
                ),
                const SizedBox(height: 16),

                const Text(
                  '바로가기',
                  style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    _quickBtn(Icons.add_box, '캐리어\n등록', () => onNavigate(1)),
                    const SizedBox(width: 10),
                    _quickBtn(Icons.flight, '항공편\n등록', () => onNavigate(2)),
                    const SizedBox(width: 10),
                    _quickBtn(
                      Icons.luggage,
                      '내\n캐리어',
                      () => showCarriers(context),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _tappableCard({required Widget child, required VoidCallback onTap}) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: kCardBorder),
        ),
        child: child,
      ),
    );
  }

  Widget _quickBtn(IconData icon, String label, VoidCallback onTap) {
    return Expanded(
      child: GestureDetector(
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 18),
          decoration: BoxDecoration(
            color: Colors.white,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: kCardBorder),
          ),
          child: Column(
            children: [
              Icon(icon, color: kBlue, size: 28),
              const SizedBox(height: 8),
              Text(
                label,
                textAlign: TextAlign.center,
                style: const TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// 캐리어 번호 라벨: 1개면 그냥 "캐리어", 여러 개면 "캐리어 #1,#2…"
//  목록은 최신순(DESC)이라, 먼저 등록한 게 #1이 되도록 (total - i) 로 계산.
String carrierLabel(int total, int indexInList) =>
    total <= 1 ? '캐리어' : '캐리어 #${total - indexInList}';

// 캐리어 한 개 카드 (썸네일 + 색상 + 삭제)
// label: 표시할 이름(예: "캐리어", "캐리어 #2"). 없으면 기존 방식.
Widget carrierCard(dynamic c, {VoidCallback? onDelete, String? label}) {
  return Container(
    padding: const EdgeInsets.all(12),
    decoration: BoxDecoration(
      color: Colors.white,
      borderRadius: BorderRadius.circular(14),
      border: Border.all(color: kCardBorder),
    ),
    child: Row(
      children: [
        carrierThumb(c['thumbnail'], size: 56),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                c['display_name']?.toString().isNotEmpty == true
                    ? c['display_name']
                    : label ?? '캐리어',
                style: const TextStyle(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 6),
              if (c['color_name'] != null)
                colorChip(c['color_name'], c['color_hex'])
              else
                Text(
                  c['live_compatible'] == true
                      ? '사진 ${c['image_count'] ?? 2}장 · 검색 가능'
                      : '원사진으로 영역을 지정해 다시 등록하세요',
                  style: const TextStyle(fontSize: 11, color: Colors.black54),
                ),
              if (c['image_count'] == 5)
                Builder(
                  builder: (context) => TextButton(
                    onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                        builder: (_) => SavedGuidedPhotosScreen(
                          carrierId: c['carrier_id'] as int,
                        ),
                      ),
                    ),
                    child: const Text('촬영 사진 5장 보기'),
                  ),
                ),
            ],
          ),
        ),
        if (onDelete != null)
          IconButton(
            icon: const Icon(Icons.delete_outline, color: Colors.grey),
            onPressed: onDelete,
          ),
      ],
    ),
  );
}

// ===== 홈: 등록 항공편 실시간 수취대 카드 =====
class _FlightLiveCard extends StatefulWidget {
  final String flightNo;
  final VoidCallback onTap;
  const _FlightLiveCard({required this.flightNo, required this.onTap});
  @override
  State<_FlightLiveCard> createState() => _FlightLiveCardState();
}

class _FlightLiveCardState extends State<_FlightLiveCard> {
  Map<String, dynamic>? _d;
  bool _loading = true;
  bool _fail = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void didUpdateWidget(_FlightLiveCard old) {
    super.didUpdateWidget(old);
    if (old.flightNo != widget.flightNo) _load();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _fail = false;
    });
    try {
      final d = await ApiService.getFlight(widget.flightNo);
      setState(() {
        _loading = false;
        _d = (d['success'] == true) ? d : null;
      });
    } catch (e) {
      setState(() {
        _loading = false;
        _fail = true;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final belt = _d?['belt_no'];
    return GestureDetector(
      onTap: widget.onTap,
      child: Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: kNavy,
          borderRadius: BorderRadius.circular(16),
        ),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    widget.flightNo,
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  if (_d?['origin'] != null)
                    Text(
                      '${_d!['origin']}',
                      style: const TextStyle(
                        color: Colors.white70,
                        fontSize: 12,
                      ),
                    ),
                  if (_d?['bag_status'] != null)
                    Padding(
                      padding: const EdgeInsets.only(top: 3),
                      child: Text(
                        '${_d!['bag_status']}',
                        style: const TextStyle(
                          color: Color(0xFF7FE3B0),
                          fontSize: 11,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                ],
              ),
            ),
            const SizedBox(width: 10),
            if (_loading)
              const SizedBox(
                width: 18,
                height: 18,
                child: CircularProgressIndicator(
                  strokeWidth: 2,
                  color: Colors.white70,
                ),
              )
            else if (_fail)
              const Text(
                '백엔드 꺼짐?',
                style: TextStyle(color: Colors.white54, fontSize: 12),
              )
            else if (belt != null)
              Column(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  const Text(
                    '수취대',
                    style: TextStyle(color: Colors.white70, fontSize: 11),
                  ),
                  Text(
                    '$belt',
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 28,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              )
            else
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 6,
                ),
                decoration: BoxDecoration(
                  color: Colors.white.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: const Text(
                  '수취대 아직 미배정',
                  style: TextStyle(color: Colors.white, fontSize: 12),
                ),
              ),
            const SizedBox(width: 6),
            GestureDetector(
              onTap: _load,
              child: const Icon(Icons.refresh, color: Colors.white54, size: 18),
            ),
          ],
        ),
      ),
    );
  }
}

// ===== 썸네일 / 색상 =====
Widget carrierThumb(String? dataUrl, {double size = 120}) {
  if (dataUrl == null || !dataUrl.contains(',')) {
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: const Color(0xFFEDF0F5),
        borderRadius: BorderRadius.circular(10),
      ),
      child: const Icon(Icons.luggage, color: Colors.grey),
    );
  }
  final bytes = base64Decode(dataUrl.split(',').last);
  return ClipRRect(
    borderRadius: BorderRadius.circular(10),
    child: Image.memory(bytes, width: size, height: size, fit: BoxFit.cover),
  );
}

Color hexColor(String? hex) {
  if (hex == null || !hex.startsWith('#') || hex.length != 7) {
    return Colors.grey;
  }
  return Color(int.parse(hex.substring(1), radix: 16) + 0xFF000000);
}

Widget colorChip(String? name, String? hex, {double dot = 14}) {
  return Row(
    mainAxisSize: MainAxisSize.min,
    children: [
      Container(
        width: dot,
        height: dot,
        decoration: BoxDecoration(
          color: hexColor(hex),
          shape: BoxShape.circle,
          border: Border.all(color: kCardBorder),
        ),
      ),
      const SizedBox(width: 6),
      Text(name ?? '-', style: const TextStyle(fontSize: 13)),
    ],
  );
}

// 내 캐리어 목록 (바텀시트) + 삭제
void showCarriers(BuildContext context) {
  showModalBottomSheet(
    context: context,
    isScrollControlled: true,
    backgroundColor: Colors.white,
    shape: const RoundedRectangleBorder(
      borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
    ),
    builder: (_) => const _CarrierListSheet(),
  );
}

class _CarrierListSheet extends StatefulWidget {
  const _CarrierListSheet();
  @override
  State<_CarrierListSheet> createState() => _CarrierListSheetState();
}

class _CarrierListSheetState extends State<_CarrierListSheet> {
  late Future<List<dynamic>> _future;

  @override
  void initState() {
    super.initState();
    _future = ApiService.getCarriers();
  }

  Future<void> _reload() async {
    final left = await ApiService.getCarriers();
    AppState.carrierCount.value = left.length;
    setState(() => _future = Future.value(left));
  }

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.6,
      maxChildSize: 0.9,
      builder: (context, scroll) => FutureBuilder<List<dynamic>>(
        future: _future,
        builder: (context, snap) {
          if (snap.hasError) {
            return const Center(child: Text('등록 목록을 불러오지 못했어요. 다시 열어주세요.'));
          }
          if (!snap.hasData) {
            return const Center(
              child: Padding(
                padding: EdgeInsets.all(40),
                child: CircularProgressIndicator(),
              ),
            );
          }
          final list = snap.data!;
          return ListView(
            controller: scroll,
            padding: const EdgeInsets.all(20),
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    '내 캐리어 (${list.length})',
                    style: const TextStyle(
                      fontSize: 18,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              if (list.isEmpty)
                const Padding(
                  padding: EdgeInsets.all(20),
                  child: Text('아직 등록된 캐리어가 없어요.'),
                ),
              for (int i = 0; i < list.length; i++)
                Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: carrierCard(
                    list[i],
                    label: carrierLabel(list.length, i),
                    onDelete: () async {
                      final yes = await showDialog<bool>(
                        context: context,
                        builder: (ctx) => AlertDialog(
                          title: const Text('등록을 삭제할까요?'),
                          content: const Text('삭제 후에는 사진 2장으로 다시 등록해야 해요.'),
                          actions: [
                            TextButton(
                              onPressed: () => Navigator.pop(ctx, false),
                              child: const Text('취소'),
                            ),
                            TextButton(
                              onPressed: () => Navigator.pop(ctx, true),
                              child: const Text('삭제'),
                            ),
                          ],
                        ),
                      );
                      if (yes != true) return;
                      try {
                        await ApiService.deleteCarrier(list[i]['carrier_id']);
                        await _reload();
                      } catch (e) {
                        if (context.mounted) {
                          ScaffoldMessenger.of(context)
                              .showSnackBar(SnackBar(content: Text('$e')));
                        }
                      }
                    },
                  ),
                ),
            ],
          );
        },
      ),
    );
  }
}

// ===== 공통 위젯 =====
Widget topBar(String title) {
  return Container(
    padding: const EdgeInsets.fromLTRB(20, 56, 20, 16),
    color: kBg, // 배경색과 동일 → 흰 칸으로 분리돼 보이지 않게
    child: Row(
      children: [
        Expanded(
          child: Text(
            title,
            style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold),
          ),
        ),
        IconButton(
          tooltip: '데모 나가기',
          icon: const Icon(Icons.logout, size: 20, color: Colors.grey),
          onPressed: () async {
            try {
              await ApiService.logout();
            } catch (_) {}
          },
        ),
      ],
    ),
  );
}

// ===================================================
// 1. 캐리어 등록 (편명 없이, 품질 피드백)
// ===================================================
// ===================================================
// 2. 항공편 (등록 + 현황 통합)
// ===================================================
class FlightScreen extends StatefulWidget {
  const FlightScreen({super.key});
  @override
  State<FlightScreen> createState() => _FlightScreenState();
}

class _FlightScreenState extends State<FlightScreen> {
  final _ctrl = TextEditingController();
  Map<String, dynamic>? _data;
  bool _loading = false;
  String? _error;
  List<dynamic> _arrivals = [];
  bool _loadingArr = false;

  @override
  void initState() {
    super.initState();
    _ctrl.text = AppState.flightNo.value ?? '';
    if (_ctrl.text.isNotEmpty) _lookup();
  }

  Future<void> _lookup() async {
    final f = _ctrl.text.trim();
    if (f.isEmpty) return;
    setState(() {
      _loading = true;
      _error = null;
      _data = null;
    });
    try {
      final d = await ApiService.getFlight(f);
      setState(() {
        _loading = false;
        if (d['success'] == true) {
          _data = d;
          AppState.flightNo.value = f; // 조회하면 자동으로 내 항공편 설정
        } else {
          _error = '항공편 정보 없음 — 지금 도착 중인 실제 편명으로 조회해보세요.';
        }
      });
    } catch (e) {
      setState(() {
        _loading = false;
        _error = '서버 연결 실패 — 백엔드가 켜져 있는지 확인하세요.';
      });
    }
  }

  Future<void> _loadArrivals() async {
    setState(() => _loadingArr = true);
    try {
      final a = await ApiService.getArrivals();
      setState(() {
        _arrivals = a;
        _loadingArr = false;
      });
    } catch (e) {
      setState(() => _loadingArr = false);
      _snack('도착 목록을 불러오지 못했어요 (백엔드 확인)');
    }
  }

  void _snack(String m) => ScaffoldMessenger.of(context).showSnackBar(
    SnackBar(content: Text(m), duration: const Duration(seconds: 2)),
  );

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        topBar('항공편'),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  '편명으로 수취대·도착 정보를 확인하세요',
                  style: TextStyle(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 10),
                TextField(
                  controller: _ctrl,
                  textInputAction: TextInputAction.search,
                  onSubmitted: (_) => _lookup(),
                  decoration: _inputDeco('예) TW250'),
                ),
                const SizedBox(height: 12),
                primaryButton(_loading ? '조회 중...' : '조회하기', onTap: _lookup),
                const SizedBox(height: 20),

                if (_loading)
                  const Center(
                    child: Padding(
                      padding: EdgeInsets.all(20),
                      child: CircularProgressIndicator(),
                    ),
                  ),
                if (_error != null) _errorBox(_error!),

                // === 현황 (통합) ===
                if (_data != null) ..._statusWidgets(_data!),

                const SizedBox(height: 10),
                // 현재 도착 편명 선택
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text(
                      '현재 도착 편명에서 선택',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                    TextButton(
                      onPressed: _loadingArr ? null : _loadArrivals,
                      child: Text(
                        _loadingArr ? '불러오는 중...' : '불러오기',
                        style: const TextStyle(color: kBlue),
                      ),
                    ),
                  ],
                ),
                if (_arrivals.isEmpty && !_loadingArr)
                  const Text(
                    '“불러오기”를 누르면 지금 인천공항에 도착 중인 편명이 나와요.',
                    style: TextStyle(color: Colors.grey, fontSize: 12),
                  ),
                for (final a in _arrivals) _arrivalTile(a),
              ],
            ),
          ),
        ),
      ],
    );
  }

  List<Widget> _statusWidgets(Map<String, dynamic> d) {
    final belt = d['belt_no'];
    return [
      // 수취대 크게
      Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(vertical: 22),
        decoration: BoxDecoration(
          color: kNavy,
          borderRadius: BorderRadius.circular(16),
        ),
        child: Column(
          children: [
            const Text(
              '수취대',
              style: TextStyle(color: Colors.white70, fontSize: 13),
            ),
            const SizedBox(height: 2),
            Text(
              belt != null ? '$belt' : '아직 미배정',
              style: TextStyle(
                color: Colors.white,
                fontSize: belt != null ? 46 : 22,
                fontWeight: FontWeight.bold,
              ),
            ),
            Text(
              '${d['flight_no'] ?? ''}  ·  ${d['airline'] ?? ''}'
              '${d['status'] != null ? '  ·  ${d['status']}' : ''}',
              style: const TextStyle(color: Colors.white70, fontSize: 12),
            ),
          ],
        ),
      ),
      const SizedBox(height: 14),
      Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: kCardBorder),
        ),
        child: Column(
          children: [
            _infoRow('출발지', d['origin'] ?? '-'),
            _infoRow('예정 시각', d['scheduled'] ?? '-'),
            _infoRow('변경(예상)', d['estimated'] ?? '-'),
            _infoRow('착륙 시각', d['landing'] ?? '-'),
            const Divider(height: 18),
            _infoRow('수하물 처음', d['bag_first_time'] ?? '아직'),
            _infoRow('수하물 마지막', d['bag_last_time'] ?? '-'),
            const Divider(height: 18),
            _infoRow('터미널', d['terminal'] ?? '-'),
            _infoRow('도착 게이트', d['arrival_gate'] ?? '-'),
            _infoRow('출구', d['exit'] ?? '-'),
          ],
        ),
      ),
      const SizedBox(height: 10),
      Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: const Color(0xFFEEF4FF),
          borderRadius: BorderRadius.circular(10),
        ),
        child: const Text(
          '인천공항 공식 API에서 실시간 조회한 정보예요.',
          style: TextStyle(color: kBlue, fontSize: 12),
        ),
      ),
      const SizedBox(height: 20),
    ];
  }

  Widget _arrivalTile(dynamic a) {
    return GestureDetector(
      onTap: () {
        _ctrl.text = a['flight_no'] ?? '';
        _lookup();
      },
      child: Container(
        margin: const EdgeInsets.only(bottom: 8, top: 8),
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: kCardBorder),
        ),
        child: Row(
          children: [
            const Icon(Icons.flight_land, color: kBlue, size: 20),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '${a['flight_no']}',
                    style: const TextStyle(
                      fontWeight: FontWeight.bold,
                      fontSize: 15,
                    ),
                  ),
                  Text(
                    '${a['origin'] ?? ''}',
                    style: const TextStyle(color: Colors.grey, fontSize: 12),
                  ),
                ],
              ),
            ),
            if (a['belt_no'] != null)
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 5,
                ),
                decoration: BoxDecoration(
                  color: const Color(0xFFEEF4FF),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Text(
                  '수취대 ${a['belt_no']}',
                  style: const TextStyle(
                    color: kBlue,
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

// ===================================================
// 3. 알림  (데모 — 매칭 연동 예정)
// ===================================================
// ===== 공통 재사용 위젯 =====
Widget primaryButton(String text, {required VoidCallback onTap}) {
  return SizedBox(
    width: double.infinity,
    child: ElevatedButton(
      onPressed: onTap,
      style: ElevatedButton.styleFrom(
        backgroundColor: kNavy,
        foregroundColor: Colors.white,
        padding: const EdgeInsets.symmetric(vertical: 16),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
        elevation: 0,
      ),
      child: Text(
        text,
        style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
      ),
    ),
  );
}

InputDecoration _inputDeco(String hint) {
  return InputDecoration(
    hintText: hint,
    filled: true,
    fillColor: Colors.white,
    contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 14),
    border: OutlineInputBorder(
      borderRadius: BorderRadius.circular(10),
      borderSide: const BorderSide(color: kCardBorder),
    ),
    enabledBorder: OutlineInputBorder(
      borderRadius: BorderRadius.circular(10),
      borderSide: const BorderSide(color: kCardBorder),
    ),
  );
}

Widget _errorBox(String msg) {
  return Container(
    width: double.infinity,
    padding: const EdgeInsets.all(14),
    decoration: BoxDecoration(
      color: const Color(0xFFFDECEC),
      borderRadius: BorderRadius.circular(12),
    ),
    child: Text(msg, style: const TextStyle(color: Colors.red, fontSize: 13)),
  );
}

Widget _infoRow(String label, String value) {
  return Padding(
    padding: const EdgeInsets.symmetric(vertical: 6),
    child: Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(
          label,
          style: const TextStyle(color: Colors.black54, fontSize: 13),
        ),
        Text(
          value,
          style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w600),
        ),
      ],
    ),
  );
}
