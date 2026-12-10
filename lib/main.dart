import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'api_service.dart';
import 'match_alert_service.dart';
import 'package:image_picker/image_picker.dart';
// 웹: 서버 카메라 페이지(AI 자동촬영) / 안드로이드·iOS: 폰 카메라 3컷 촬영
import 'camera_web_embed.dart'
    if (dart.library.io) 'camera_native_capture.dart';

void main() {
  runApp(const NaeCarrierApp());
}

// ===== 앱 공유 상태 =====
class AppState {
  static final ValueNotifier<String?> flightNo = ValueNotifier(null);
  static final ValueNotifier<int> carrierCount = ValueNotifier(0);
  static final ValueNotifier<int?> accountId = ValueNotifier(null);
  static final ValueNotifier<String?> username = ValueNotifier(null);
  static void logout() {
    MatchAlertService.stop(); // 폰 알림 확인 중지 (다음 로그인 계정 기준으로 다시 시작)
    ApiService.accountId = null;
    AppState.username.value = null;
    AppState.carrierCount.value = 0;
    AppState.accountId.value = null;
  }
}

// ===== 색상 테마 =====
const kNavy = Color(0xFF1E2A44);
const kBlue = Color(0xFF2563EB);
const kBg = Color(0xFFF4F6FA);
const kGreen = Color(0xFF16A34A);
const kCardBorder = Color(0xFFE5E8EF);

class NaeCarrierApp extends StatelessWidget {
  const NaeCarrierApp({super.key});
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
      home: const AuthGate(),
    );
  }
}

// ===== 로그인 게이트 =====
class AuthGate extends StatelessWidget {
  const AuthGate({super.key});
  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<int?>(
      valueListenable: AppState.accountId,
      builder: (_, aid, __) => aid == null ? const LoginScreen() : const HomeShell(),
    );
  }
}

// ===== 로그인 / 회원가입 화면 =====
class LoginScreen extends StatefulWidget {
  const LoginScreen({super.key});
  @override
  State<LoginScreen> createState() => _LoginScreenState();
}

class _LoginScreenState extends State<LoginScreen> {
  final _id = TextEditingController();
  final _pw = TextEditingController();
  bool _isSignup = false;
  bool _loading = false;
  String? _error;

  Future<void> _submit() async {
    final u = _id.text.trim();
    final p = _pw.text;
    if (u.isEmpty || p.isEmpty) {
      setState(() => _error = '아이디와 비밀번호를 입력하세요.');
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final r = _isSignup
          ? await ApiService.signup(u, p)
          : await ApiService.login(u, p);
      if (r['success'] == true) {
        final aid = r['account_id'] as int;
        ApiService.accountId = aid;
        AppState.username.value = r['username'] as String?;
        try {
          final _list = await ApiService.getCarriers();
          AppState.carrierCount.value = _list.length;
        } catch (_) {}
        AppState.accountId.value = aid; // → AuthGate 가 HomeShell 로 전환
      } else {
        setState(() {
          _loading = false;
          _error = r['message']?.toString() ?? '실패했어요.';
        });
      }
    } catch (e) {
      setState(() {
        _loading = false;
        _error = '서버 연결 실패 — 잠시 후 다시 시도하세요.';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: kNavy,
      body: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(28),
          child: Container(
            constraints: const BoxConstraints(maxWidth: 360),
            padding: const EdgeInsets.all(24),
            decoration: BoxDecoration(
              color: Colors.white,
              borderRadius: BorderRadius.circular(20),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text('내캐리어',
                    textAlign: TextAlign.center,
                    style: TextStyle(
                        fontSize: 26,
                        fontWeight: FontWeight.w800,
                        color: kNavy)),
                const SizedBox(height: 4),
                Text(_isSignup ? '회원가입' : '로그인',
                    textAlign: TextAlign.center,
                    style: const TextStyle(color: Colors.grey, fontSize: 14)),
                const SizedBox(height: 22),
                TextField(
                  controller: _id,
                  decoration: const InputDecoration(
                      labelText: '아이디', border: OutlineInputBorder()),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: _pw,
                  obscureText: true,
                  onSubmitted: (_) => _submit(),
                  decoration: const InputDecoration(
                      labelText: '비밀번호', border: OutlineInputBorder()),
                ),
                if (_error != null)
                  Padding(
                    padding: const EdgeInsets.only(top: 12),
                    child: Text(_error!,
                        style: const TextStyle(color: Colors.red, fontSize: 13)),
                  ),
                const SizedBox(height: 18),
                ElevatedButton(
                  onPressed: _loading ? null : _submit,
                  style: ElevatedButton.styleFrom(
                      backgroundColor: kBlue,
                      padding: const EdgeInsets.symmetric(vertical: 14)),
                  child: Text(
                      _loading
                          ? '처리 중...'
                          : (_isSignup ? '회원가입' : '로그인'),
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 16,
                          fontWeight: FontWeight.bold)),
                ),
                const SizedBox(height: 6),
                TextButton(
                  onPressed: _loading
                      ? null
                      : () => setState(() {
                            _isSignup = !_isSignup;
                            _error = null;
                          }),
                  child: Text(_isSignup
                      ? '이미 계정이 있어요 → 로그인'
                      : '계정이 없어요 → 회원가입'),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

// ===== 하단 탭 (현황 탭 제거 → 5개) =====
class HomeShell extends StatefulWidget {
  const HomeShell({super.key});
  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _index = 0;
  void _goTo(int i) => setState(() => _index = i);

  @override
  void initState() {
    super.initState();
    // 수취대 카메라가 내 캐리어를 찾으면 폰 알림 (알림 누르면 알림 탭으로)
    MatchAlertService.start(onTap: () {
      if (mounted) _goTo(3);
    });
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      HomeScreen(onNavigate: _goTo), // 0 홈
      const RegisterCarrierScreen(), // 1 등록
      const FlightScreen(),          // 2 항공편(등록+현황 통합)
      const NotificationScreen(),    // 3 알림
    ];
    return Scaffold(
      backgroundColor: const Color(0xFFDDE1E8),
      body: Center(
        child: Container(
          width: 390,
          constraints: const BoxConstraints(maxHeight: 844),
          decoration: BoxDecoration(
            color: kBg,
            borderRadius: BorderRadius.circular(32),
            boxShadow: [
              BoxShadow(
                  color: Colors.black.withOpacity(0.12),
                  blurRadius: 30,
                  offset: const Offset(0, 10)),
            ],
          ),
          clipBehavior: Clip.antiAlias,
          child: Column(
            children: [
              Expanded(child: pages[_index]),
              _buildBottomNav(),
            ],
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
            onTap: () => setState(() => _index = i),
            behavior: HitTestBehavior.opaque,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(items[i].$1,
                    color: selected ? kBlue : Colors.grey, size: 22),
                const SizedBox(height: 4),
                Text(items[i].$2,
                    style: TextStyle(
                        fontSize: 10,
                        color: selected ? kBlue : Colors.grey,
                        fontWeight:
                            selected ? FontWeight.bold : FontWeight.normal)),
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
                  Text('내캐리어',
                      style: TextStyle(
                          color: Colors.white,
                          fontSize: 22,
                          fontWeight: FontWeight.bold)),
                  Icon(Icons.luggage, color: Colors.white),
                ],
              ),
              SizedBox(height: 6),
              Text('여행의 끝까지, 내 캐리어를 지켜드려요',
                  style: TextStyle(color: Colors.white70, fontSize: 13)),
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
                const Text('내 항공편',
                    style:
                        TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                const SizedBox(height: 10),
                ValueListenableBuilder<String?>(
                  valueListenable: AppState.flightNo,
                  builder: (_, flight, __) {
                    if (flight == null) {
                      return _tappableCard(
                        onTap: () => onNavigate(2),
                        child: Row(children: const [
                          Icon(Icons.flight_takeoff, color: kBlue),
                          SizedBox(width: 12),
                          Expanded(
                              child: Text('아직 등록한 항공편이 없어요.\n탭해서 항공편을 등록하세요.',
                                  style: TextStyle(fontSize: 13))),
                          Icon(Icons.chevron_right, color: Colors.grey),
                        ]),
                      );
                    }
                    return _FlightLiveCard(
                        flightNo: flight, onTap: () => onNavigate(2));
                  },
                ),
                const SizedBox(height: 20),

                // 내 캐리어 (등록할 때마다 카드가 하나씩 쌓임)
                const Text('내 캐리어',
                    style:
                        TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                const SizedBox(height: 10),
                ValueListenableBuilder<int>(
                  valueListenable: AppState.carrierCount,
                  builder: (context, count, __) {
                    if (count == 0) {
                      return _tappableCard(
                        onTap: () => onNavigate(1),
                        child: Row(children: const [
                          Icon(Icons.luggage, color: Colors.grey),
                          SizedBox(width: 12),
                          Expanded(
                              child: Text('등록한 캐리어가 없어요.\n탭해서 등록하세요.',
                                  style: TextStyle(fontSize: 13))),
                          Icon(Icons.chevron_right, color: Colors.grey),
                        ]),
                      );
                    }
                    return FutureBuilder<List<dynamic>>(
                      future: ApiService.getCarriers(),
                      builder: (ctx, snap) {
                        if (!snap.hasData) {
                          return const Padding(
                              padding: EdgeInsets.all(12),
                              child: Center(
                                  child: CircularProgressIndicator()));
                        }
                        final list = snap.data!;
                        return Column(
                          children: [
                            for (int i = 0; i < list.length; i++)
                              Padding(
                                padding: const EdgeInsets.only(bottom: 10),
                                child: carrierCard(list[i],
                                    label: carrierLabel(list.length, i),
                                    onDelete: () async {
                                  await ApiService.deleteCarrier(
                                      list[i]['carrier_id']);
                                  final left = await ApiService.getCarriers();
                                  AppState.carrierCount.value = left.length;
                                }),
                              ),
                          ],
                        );
                      },
                    );
                  },
                ),
                const SizedBox(height: 16),

                const Text('바로가기',
                    style:
                        TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                const SizedBox(height: 12),
                Row(
                  children: [
                    _quickBtn(Icons.add_box, '캐리어\n등록', () => onNavigate(1)),
                    const SizedBox(width: 10),
                    _quickBtn(Icons.flight, '항공편\n등록', () => onNavigate(2)),
                    const SizedBox(width: 10),
                    _quickBtn(
                        Icons.luggage, '내\n캐리어', () => showCarriers(context)),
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
              Text(label,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                      fontSize: 12, fontWeight: FontWeight.w600)),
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
              Text(label ?? '캐리어',
                  style: const TextStyle(fontWeight: FontWeight.bold)),
              const SizedBox(height: 6),
              colorChip(c['color_name'], c['color_hex']),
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
                  Text(widget.flightNo,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 20,
                          fontWeight: FontWeight.bold)),
                  if (_d?['origin'] != null)
                    Text('${_d!['origin']}',
                        style: const TextStyle(
                            color: Colors.white70, fontSize: 12)),
                  if (_d?['bag_status'] != null)
                    Padding(
                      padding: const EdgeInsets.only(top: 3),
                      child: Text('${_d!['bag_status']}',
                          style: const TextStyle(
                              color: Color(0xFF7FE3B0),
                              fontSize: 11,
                              fontWeight: FontWeight.w600)),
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
                      strokeWidth: 2, color: Colors.white70))
            else if (_fail)
              const Text('백엔드 꺼짐?',
                  style: TextStyle(color: Colors.white54, fontSize: 12))
            else if (belt != null)
              Column(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  const Text('수취대',
                      style: TextStyle(color: Colors.white70, fontSize: 11)),
                  Text('$belt',
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 28,
                          fontWeight: FontWeight.bold)),
                ],
              )
            else
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                decoration: BoxDecoration(
                  color: Colors.white.withOpacity(0.15),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: const Text('수취대 아직 미배정',
                    style: TextStyle(color: Colors.white, fontSize: 12)),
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
  if (hex == null || !hex.startsWith('#') || hex.length != 7) return Colors.grey;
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
        borderRadius: BorderRadius.vertical(top: Radius.circular(20))),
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
          if (!snap.hasData) {
            return const Center(
                child: Padding(
                    padding: EdgeInsets.all(40),
                    child: CircularProgressIndicator()));
          }
          final list = snap.data!;
          return ListView(
            controller: scroll,
            padding: const EdgeInsets.all(20),
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text('내 캐리어 (${list.length})',
                      style: const TextStyle(
                          fontSize: 18, fontWeight: FontWeight.bold)),
                  if (list.isNotEmpty)
                    TextButton(
                      onPressed: () async {
                        await ApiService.deleteAllCarriers();
                        await _reload();
                      },
                      child: const Text('전체 삭제',
                          style: TextStyle(color: Colors.red, fontSize: 13)),
                    ),
                ],
              ),
              const SizedBox(height: 8),
              if (list.isEmpty)
                const Padding(
                    padding: EdgeInsets.all(20),
                    child: Text('아직 등록된 캐리어가 없어요.')),
              for (int i = 0; i < list.length; i++)
                Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: carrierCard(list[i],
                      label: carrierLabel(list.length, i),
                      onDelete: () async {
                    await ApiService.deleteCarrier(list[i]['carrier_id']);
                    await _reload();
                  }),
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
    color: kBg,   // 배경색과 동일 → 흰 칸으로 분리돼 보이지 않게
    child: Text(title,
        style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
  );
}

// ===================================================
// 1. 캐리어 등록 (편명 없이, 품질 피드백)
// ===================================================
class RegisterCarrierScreen extends StatefulWidget {
  const RegisterCarrierScreen({super.key});
  @override
  State<RegisterCarrierScreen> createState() => _RegisterCarrierScreenState();
}

class _RegisterCarrierScreenState extends State<RegisterCarrierScreen> {
  Map<String, dynamic>? _result;

  Future<void> _openCamera() async {
    final r = await Navigator.of(context).push<Map>(
      MaterialPageRoute(builder: (_) => const CameraWebEmbed()),
    );
    if (r != null && r['type'] == 'carrier-registered') {
      final list = await ApiService.getCarriers();
      AppState.carrierCount.value = list.length;
      if (mounted) setState(() => _result = Map<String, dynamic>.from(r));
    }
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        topBar('캐리어 등록'),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('캐리어를 촬영해 등록하세요',
                    style:
                        TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
                const SizedBox(height: 4),
                const Text(
                    '정면·측면·후면 3컷을 자동으로 촬영합니다.\n캐리어를 닫고 손잡이는 접은 상태로, 박스 안에 맞춰주세요.',
                    style: TextStyle(color: Colors.grey, fontSize: 13)),
                const SizedBox(height: 24),

                // 단 하나의 버튼: 사진 촬영하기
                GestureDetector(
                  onTap: _openCamera,
                  child: Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(vertical: 30),
                    decoration: BoxDecoration(
                      color: kBlue,
                      borderRadius: BorderRadius.circular(16),
                    ),
                    child: Column(
                      children: const [
                        Icon(Icons.camera_alt, color: Colors.white, size: 38),
                        SizedBox(height: 12),
                        Text('사진 촬영하기',
                            style: TextStyle(
                                color: Colors.white,
                                fontSize: 18,
                                fontWeight: FontWeight.bold)),
                        SizedBox(height: 4),
                        Text('정면 → 측면 → 후면 · 박스에 맞추면 1.4초 뒤 자동 촬영',
                            style: TextStyle(
                                color: Colors.white70, fontSize: 12.5)),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 20),

                // 안내 체크리스트
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: Colors.white,
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(color: kCardBorder),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: const [
                      _Tip('캐리어를 완전히 닫고 손잡이를 접어주세요'),
                      SizedBox(height: 8),
                      _Tip('박스 안에 캐리어만 들어오게 (배경 최소화)'),
                      SizedBox(height: 8),
                      _Tip('정면·측면·후면 3장을 차례로 촬영합니다'),
                    ],
                  ),
                ),
                const SizedBox(height: 20),

                if (_result != null && _result!['type'] == 'carrier-registered')
                  Container(
                    padding: const EdgeInsets.all(16),
                    decoration: BoxDecoration(
                      color: const Color(0xFFE7F7EC),
                      borderRadius: BorderRadius.circular(14),
                    ),
                    child: Row(children: [
                      const Icon(Icons.check_circle, color: kGreen, size: 20),
                      const SizedBox(width: 8),
                      Text('등록 완료! 캐리어 ID #${_result!['carrier_id']}',
                          style: const TextStyle(
                              fontWeight: FontWeight.bold,
                              color: kGreen,
                              fontSize: 15)),
                    ]),
                  ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _Tip extends StatelessWidget {
  final String text;
  const _Tip(this.text);
  @override
  Widget build(BuildContext context) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Icon(Icons.check, color: kBlue, size: 16),
        const SizedBox(width: 8),
        Expanded(
            child: Text(text, style: const TextStyle(fontSize: 13))),
      ],
    );
  }
}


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
      SnackBar(content: Text(m), duration: const Duration(seconds: 2)));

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
                const Text('편명으로 수취대·도착 정보를 확인하세요',
                    style: TextStyle(fontWeight: FontWeight.w600)),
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
                          child: CircularProgressIndicator())),
                if (_error != null) _errorBox(_error!),

                // === 현황 (통합) ===
                if (_data != null) ..._statusWidgets(_data!),

                const SizedBox(height: 10),
                // 현재 도착 편명 선택
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text('현재 도착 편명에서 선택',
                        style: TextStyle(fontWeight: FontWeight.w600)),
                    TextButton(
                      onPressed: _loadingArr ? null : _loadArrivals,
                      child: Text(_loadingArr ? '불러오는 중...' : '불러오기',
                          style: const TextStyle(color: kBlue)),
                    ),
                  ],
                ),
                if (_arrivals.isEmpty && !_loadingArr)
                  const Text('“불러오기”를 누르면 지금 인천공항에 도착 중인 편명이 나와요.',
                      style: TextStyle(color: Colors.grey, fontSize: 12)),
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
            const Text('수취대',
                style: TextStyle(color: Colors.white70, fontSize: 13)),
            const SizedBox(height: 2),
            Text(belt != null ? '$belt' : '아직 미배정',
                style: TextStyle(
                    color: Colors.white,
                    fontSize: belt != null ? 46 : 22,
                    fontWeight: FontWeight.bold)),
            Text(
                '${d['flight_no'] ?? ''}  ·  ${d['airline'] ?? ''}'
                '${d['status'] != null ? '  ·  ${d['status']}' : ''}',
                style: const TextStyle(color: Colors.white70, fontSize: 12)),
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
        child: const Text('인천공항 공식 API에서 실시간 조회한 정보예요.',
            style: TextStyle(color: kBlue, fontSize: 12)),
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
                  Text('${a['flight_no']}',
                      style: const TextStyle(
                          fontWeight: FontWeight.bold, fontSize: 15)),
                  Text('${a['origin'] ?? ''}',
                      style:
                          const TextStyle(color: Colors.grey, fontSize: 12)),
                ],
              ),
            ),
            if (a['belt_no'] != null)
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                decoration: BoxDecoration(
                  color: const Color(0xFFEEF4FF),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Text('수취대 ${a['belt_no']}',
                    style: const TextStyle(
                        color: kBlue,
                        fontSize: 12,
                        fontWeight: FontWeight.bold)),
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
class NotificationScreen extends StatefulWidget {
  const NotificationScreen({super.key});
  @override
  State<NotificationScreen> createState() => _NotificationScreenState();
}

class _NotificationScreenState extends State<NotificationScreen> {
  late Future<List<dynamic>> _future;

  @override
  void initState() {
    super.initState();
    _future = ApiService.getNotifications();
  }

  Future<void> _reload() async {
    setState(() => _future = ApiService.getNotifications());
  }

  // ISO 시간 → "MM/DD HH:MM"
  String _fmt(String? iso) {
    if (iso == null) return '';
    final t = DateTime.tryParse(iso);
    if (t == null) return '';
    String two(int n) => n.toString().padLeft(2, '0');
    return '${two(t.month)}/${two(t.day)} ${two(t.hour)}:${two(t.minute)}';
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          color: kBg,
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Expanded(child: topBar('알림')),
              Padding(
                padding: const EdgeInsets.only(right: 8, bottom: 6),
                child: IconButton(
                  icon: const Icon(Icons.refresh, color: Colors.grey),
                  onPressed: _reload,
                ),
              ),
            ],
          ),
        ),
        Expanded(
          child: FutureBuilder<List<dynamic>>(
            future: _future,
            builder: (context, snap) {
              if (!snap.hasData) {
                return const Center(child: CircularProgressIndicator());
              }
              final list = snap.data!;
              if (list.isEmpty) {
                return SingleChildScrollView(
                  padding: const EdgeInsets.all(20),
                  child: Column(
                    children: const [
                      SizedBox(height: 40),
                      Icon(Icons.notifications_none,
                          size: 56, color: Colors.grey),
                      SizedBox(height: 16),
                      Text('아직 알림이 없어요',
                          style: TextStyle(
                              fontSize: 16, fontWeight: FontWeight.bold)),
                      SizedBox(height: 8),
                      Text('"확인" 탭에서 내 캐리어가 매칭되면\n여기로 알려드립니다.',
                          textAlign: TextAlign.center,
                          style: TextStyle(color: Colors.grey, fontSize: 13)),
                    ],
                  ),
                );
              }
              return ListView(
                padding: const EdgeInsets.all(20),
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Text('알림 (${list.length})',
                          style: const TextStyle(
                              fontSize: 16, fontWeight: FontWeight.bold)),
                      TextButton(
                        onPressed: () async {
                          await ApiService.clearNotifications();
                          await _reload();
                        },
                        child: const Text('전체 삭제',
                            style: TextStyle(color: Colors.red, fontSize: 13)),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  for (final n in list)
                    Container(
                      margin: const EdgeInsets.only(bottom: 10),
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: Colors.white,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: kCardBorder),
                      ),
                      child: Row(
                        children: [
                          carrierThumb(n['thumbnail'], size: 52),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(children: const [
                                  Icon(Icons.check_circle,
                                      color: kGreen, size: 16),
                                  SizedBox(width: 6),
                                  Text('내 캐리어가 도착했어요!',
                                      style: TextStyle(
                                          fontWeight: FontWeight.bold,
                                          fontSize: 14)),
                                ]),
                                const SizedBox(height: 4),
                                Text(
                                    '유사도 ${(((n['similarity'] as num?)?.toDouble() ?? 0) * 100).toStringAsFixed(1)}%  ·  ${_fmt(n['created_at'])}',
                                    style: const TextStyle(
                                        color: Colors.black54, fontSize: 12)),
                                if (n['color_name'] != null) ...[
                                  const SizedBox(height: 6),
                                  colorChip(n['color_name'], n['color_hex']),
                                ],
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              );
            },
          ),
        ),
      ],
    );
  }
}

// ===================================================
// 4. 확인 (매칭: 벨트 사진 → 내 캐리어 맞는지 판정)
// ===================================================
class DetectCompareScreen extends StatefulWidget {
  const DetectCompareScreen({super.key});
  @override
  State<DetectCompareScreen> createState() => _DetectCompareScreenState();
}

class _DetectCompareScreenState extends State<DetectCompareScreen> {
  final _picker = ImagePicker();
  Uint8List? _queryBytes;   // 내가 올린 벨트 사진 (미리보기용)
  bool _loading = false;
  Map<String, dynamic>? _result;
  String? _error;

  Future<void> _pickAndMatch() async {
    final x = await _picker.pickImage(source: ImageSource.gallery);
    if (x == null) return;
    final bytes = await x.readAsBytes();
    setState(() {
      _queryBytes = bytes;
      _loading = true;
      _error = null;
      _result = null;
    });
    try {
      final d = await ApiService.matchImage(x.name, bytes);
      setState(() {
        _loading = false;
        if (d['success'] == true) {
          _result = d;
        } else {
          _error = d['message'] ?? '매칭 실패';
        }
      });
    } catch (e) {
      setState(() {
        _loading = false;
        _error = '서버 연결 실패 — 백엔드가 켜져 있는지 확인하세요.';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        topBar('캐리어 확인'),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('벨트에서 찍은 사진을 확인하세요',
                    style:
                        TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
                const SizedBox(height: 4),
                const Text('컨베이어벨트에 나온 캐리어를 찍어 올리면\n등록해둔 내 캐리어와 비교해 알려드려요.',
                    style: TextStyle(color: Colors.grey, fontSize: 13)),
                const SizedBox(height: 20),
                primaryButton(_loading ? '확인 중...' : '사진 올려서 확인',
                    onTap: _loading ? () {} : _pickAndMatch),
                const SizedBox(height: 20),
                if (_loading)
                  const Center(
                      child: Padding(
                          padding: EdgeInsets.all(12),
                          child: CircularProgressIndicator())),
                if (_error != null) _errorBox(_error!),
                if (_result != null) _buildResult(_result!),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildResult(Map<String, dynamic> r) {
    final matched = r['match'] == true;
    final conf = r['confidence'] as String?;
    final sim = (r['similarity'] as num?)?.toDouble() ?? 0;
    // 색: 맞음=초록, 애매(medium)=주황, 아님=빨강
    final Color c = matched
        ? kGreen
        : (conf == 'medium' ? const Color(0xFFF59E0B) : Colors.red);
    final IconData icon = matched
        ? Icons.check_circle
        : (conf == 'medium' ? Icons.help_outline : Icons.cancel);

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: c.withOpacity(0.08),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: c.withOpacity(0.4)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(children: [
            Icon(icon, color: c, size: 22),
            const SizedBox(width: 8),
            Expanded(
              child: Text(r['verdict'] ?? '',
                  style: TextStyle(
                      fontWeight: FontWeight.bold, color: c, fontSize: 16)),
            ),
          ]),
          const SizedBox(height: 14),
          // 올린 사진 vs 가장 비슷한 등록 캐리어
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceEvenly,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Column(children: [
                _queryBytes == null
                    ? carrierThumb(null, size: 110)
                    : ClipRRect(
                        borderRadius: BorderRadius.circular(10),
                        child: Image.memory(_queryBytes!,
                            width: 110, height: 110, fit: BoxFit.cover)),
                const SizedBox(height: 4),
                const Text('올린 사진',
                    style: TextStyle(fontSize: 11, color: Colors.black54)),
              ]),
              const Padding(
                padding: EdgeInsets.only(top: 40),
                child: Icon(Icons.compare_arrows, color: Colors.black38),
              ),
              Column(children: [
                carrierThumb(r['thumbnail'], size: 110),
                const SizedBox(height: 4),
                const Text('가장 비슷한 등록',
                    style: TextStyle(fontSize: 11, color: Colors.black54)),
              ]),
            ],
          ),
          const SizedBox(height: 14),
          _infoRow('유사도', '${(sim * 100).toStringAsFixed(1)}%'),
          _infoRow('판정 기준', '${((r['threshold'] as num) * 100).toStringAsFixed(0)}% 이상'),
          if (r['color_name'] != null) ...[
            const SizedBox(height: 6),
            Row(children: [
              const Text('색상  ',
                  style: TextStyle(color: Colors.black54, fontSize: 13)),
              colorChip(r['color_name'], r['color_hex']),
            ]),
          ],
          _infoRow('매칭 캐리어', '#${r['carrier_id']}'),
          const SizedBox(height: 4),
          const Text('※ 유사도는 등록 캐리어 중 가장 비슷한 1개 기준',
              style: TextStyle(fontSize: 11, color: Colors.black45)),
        ],
      ),
    );
  }
}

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
      child: Text(text,
          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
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
        Text(label, style: const TextStyle(color: Colors.black54, fontSize: 13)),
        Text(value,
            style:
                const TextStyle(fontSize: 14, fontWeight: FontWeight.w600)),
      ],
    ),
  );
}
