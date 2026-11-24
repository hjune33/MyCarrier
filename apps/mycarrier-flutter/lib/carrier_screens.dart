part of 'main.dart';

class DemoGate extends StatefulWidget {
  final int initialTab;
  const DemoGate({super.key, this.initialTab = 0});
  @override
  State<DemoGate> createState() => _DemoGateState();
}

class _DemoGateState extends State<DemoGate> {
  bool loading = true, authenticated = false;
  String? error;
  final password = TextEditingController();
  @override
  void initState() {
    super.initState();
    ApiService.expired.addListener(expired);
    check();
  }

  void expired() {
    if (mounted && ApiService.expired.value) {
      setState(() => authenticated = false);
    }
  }

  Future<void> check() async {
    setState(() {
      loading = true;
      error = null;
    });
    try {
      final status = await ApiService.session();
      if (mounted) {
        setState(() => authenticated = status['authenticated'] == true);
      }
    } catch (_) {
      if (mounted) setState(() => error = '연결하지 못했어요. 인터넷 연결과 데모 서버를 확인해주세요.');
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  Future<void> login() async {
    setState(() {
      loading = true;
      error = null;
    });
    try {
      await ApiService.login(password.text);
      password.clear();
      if (mounted) setState(() => authenticated = true);
    } catch (e) {
      if (mounted) {
        setState(
          () =>
              error = e is ApiError ? e.message : '연결하지 못했어요. 잠시 후 다시 시도해주세요.',
        );
      }
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  @override
  void dispose() {
    ApiService.expired.removeListener(expired);
    password.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (authenticated) return HomeShell(initialTab: widget.initialTab);
    return Scaffold(
      backgroundColor: const Color(0xFFDDE1E8),
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 390),
          child: ListView(
            shrinkWrap: true,
            padding: const EdgeInsets.all(24),
            children: [
              const Icon(Icons.luggage, size: 56, color: kNavy),
              const SizedBox(height: 16),
              const Text(
                '내캐리어',
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontSize: 28,
                  fontWeight: FontWeight.bold,
                  color: kNavy,
                ),
              ),
              const SizedBox(height: 8),
              const Text(
                '여행의 끝까지, 내 캐리어를 지켜드려요',
                textAlign: TextAlign.center,
                style: TextStyle(color: Colors.black54, fontSize: 13),
              ),
              const SizedBox(height: 32),
              Container(
                padding: const EdgeInsets.all(24),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      '데모 접속',
                      style: TextStyle(
                        fontSize: 20,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 8),
                    const Text(
                      '팀에서 공유한 접속 암호를 입력해주세요.',
                      style: TextStyle(fontSize: 13, color: Colors.black54),
                    ),
                    const SizedBox(height: 20),
                    TextField(
                      controller: password,
                      obscureText: true,
                      autocorrect: false,
                      enableSuggestions: false,
                      onSubmitted: loading ? null : (_) => login(),
                      decoration: _inputDeco('접속 암호'),
                    ),
                    const SizedBox(height: 16),
                    FilledButton(
                      onPressed: loading ? null : login,
                      style: FilledButton.styleFrom(
                        backgroundColor: kNavy,
                        minimumSize: const Size(double.infinity, 48),
                      ),
                      child: Text(loading ? '연결 확인 중…' : '접속하기'),
                    ),
                    if (error != null) ...[
                      const SizedBox(height: 12),
                      _errorBox(error!),
                      TextButton(
                        onPressed: loading ? null : check,
                        child: const Text('연결 다시 확인'),
                      ),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 16),
              const Text(
                '공용 데모 등록 목록을 사용해요. 실제 푸시 알림은 보내지 않아요.',
                textAlign: TextAlign.center,
                style: TextStyle(fontSize: 11, color: Colors.black54),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class RegisterCarrierScreen extends StatefulWidget {
  const RegisterCarrierScreen({super.key});
  @override
  State<RegisterCarrierScreen> createState() => _RegisterCarrierScreenState();
}

class _RegisterCarrierScreenState extends State<RegisterCarrierScreen> {
  final picker = ImagePicker();
  final name = TextEditingController();
  List<PreparedPhoto?> photos = List.filled(5, null);
  int get photoCount => photos.whereType<PreparedPhoto>().length;
  bool loading = false, angles = false;
  String? error;
  Map<String, dynamic>? result;
  Future<void> guided() async {
    if (loading) return;
    setState(() {
      loading = true;
      error = null;
    });
    final camera = createCaptureDevice();
    final startup = CameraStartup(camera.open());
    try {
      final registered = await Navigator.push<Map<String, dynamic>>(
        context,
        MaterialPageRoute(
          fullscreenDialog: true,
          builder: (_) => GuidedRegistrationScreen(
            camera: camera,
            startup: startup,
            initialName: name.text.trim(),
          ),
        ),
      );
      if (registered != null) {
        final carriers = await ApiService.getCarriers();
        AppState.carrierCount.value = carriers.length;
        if (mounted) {
          setState(() {
            result = registered;
            photos = List.filled(5, null);
            angles = false;
            name.clear();
          });
        }
      }
    } catch (e) {
      if (mounted) {
        setState(
          () =>
              error = e is ApiError ? e.message : '촬영 화면을 열지 못했어요. 다시 시도해주세요.',
        );
      }
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  Future<void> pick() async {
    try {
      final selected = await picker.pickMultiImage();
      if (!mounted || selected.isEmpty) return;
      if (selected.length != 5) {
        setState(() => error = '정면·측면·후면·상단·하단 순서의 사진 5장을 선택해주세요.');
        return;
      }
      setState(() {
        loading = true;
        error = null;
        result = null;
      });
      final prepared = <PreparedPhoto>[];
      for (final entry in selected.indexed) {
        if (!mounted) return;
        final photo = await preparePhoto(
          context,
          entry.$2,
          viewLabel: guidedLabels[entry.$1],
        );
        if (photo == null) return;
        prepared.add(photo);
      }
      if (mounted) {
        setState(() {
          photos = List<PreparedPhoto?>.from(prepared);
          angles = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(
          () => error = e is ApiError
              ? e.message
              : '사진을 읽지 못했어요. 다른 사진으로 다시 시도해주세요.',
        );
      }
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  Future<void> pickView(int index) async {
    if (loading) return;
    try {
      final file = await picker.pickImage(source: ImageSource.gallery);
      if (file == null || !mounted) return;
      setState(() {
        loading = true;
        error = null;
        result = null;
      });
      final photo = await preparePhoto(
        context,
        file,
        viewLabel: guidedLabels[index],
      );
      if (photo != null && mounted)
        setState(() {
          photos[index] = photo;
          angles = false;
        });
    } catch (e) {
      if (mounted)
        setState(
          () => error = e is ApiError
              ? e.message
              : '사진을 읽지 못했어요. 다른 사진으로 다시 시도해주세요.',
        );
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  Future<void> submit() async {
    if (loading || photoCount != 5 || !angles) return;
    setState(() {
      loading = true;
      error = null;
    });
    try {
      final data = await ApiService.registerImages(
        AppState.flightNo.value ?? '',
        [
          for (final p in photos.whereType<PreparedPhoto>())
            (name: p.name, bytes: p.bytes),
        ],
        [for (final p in photos) p!.roi],
        name: name.text.trim(),
      );
      final carriers = await ApiService.getCarriers();
      AppState.carrierCount.value = carriers.length;
      if (mounted) {
        setState(() {
          result = data;
          photos = List.filled(5, null);
          angles = false;
          name.clear();
        });
      }
    } catch (e) {
      if (mounted) {
        setState(
          () => error = e is ApiError
              ? e.message
              : '등록 응답을 확인하지 못했어요. 홈의 등록 목록을 확인한 뒤 다시 시도해주세요.',
        );
      }
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  @override
  void dispose() {
    name.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      topBar('캐리어 등록'),
      Expanded(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                '캐리어를 등록하세요',
                style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 4),
              const Text(
                '같은 캐리어의 정면·측면·후면·상단·하단 사진을 1장씩 등록해주세요.\n각 방향을 눌러 선택하거나, 이 순서로 사진 5장을 한 번에 선택하세요.',
                style: TextStyle(color: Colors.grey, fontSize: 13),
              ),
              const SizedBox(height: 20),
              OutlinedButton.icon(
                onPressed: loading ? null : pick,
                icon: const Icon(Icons.photo_library),
                label: Text(photoCount == 0 ? '사진 5장 선택' : '사진 5장 다시 선택'),
                style: OutlinedButton.styleFrom(
                  minimumSize: const Size(double.infinity, 60),
                  backgroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              OutlinedButton.icon(
                onPressed: loading ? null : guided,
                icon: const Icon(Icons.videocam_outlined),
                label: const Text('영상 등록 · 5방향 자동 촬영'),
                style: OutlinedButton.styleFrom(
                  minimumSize: const Size(double.infinity, 60),
                ),
              ),
              const SizedBox(height: 6),
              const Text(
                '카메라로 정면·측면·후면·상단·하단을 안내에 따라 촬영해요. 동영상 대신 사진 5장을 저장해요.',
                style: TextStyle(fontSize: 12, color: Colors.black54),
              ),
              const SizedBox(height: 14),
              Text(
                '$photoCount/5장 준비됨',
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 10,
                runSpacing: 12,
                children: [
                  for (var i = 0; i < 5; i++)
                    SizedBox(
                      width: 104,
                      child: Material(
                        color: Colors.white,
                        borderRadius: BorderRadius.circular(12),
                        child: InkWell(
                          onTap: loading ? null : () => pickView(i),
                          borderRadius: BorderRadius.circular(12),
                          child: Semantics(
                            button: true,
                            label: '${guidedLabels[i]} 사진 선택',
                            child: Padding(
                              padding: const EdgeInsets.all(8),
                              child: Column(
                                children: [
                                  if (photos[i] != null)
                                    ClipRRect(
                                      borderRadius: BorderRadius.circular(8),
                                      child: Image.memory(
                                        photos[i]!.preview,
                                        height: 80,
                                        width: 88,
                                        fit: BoxFit.contain,
                                        cacheWidth: 208,
                                      ),
                                    )
                                  else
                                    const SizedBox(
                                      height: 80,
                                      child: Center(
                                        child: Icon(
                                          Icons.add_photo_alternate_outlined,
                                          color: Colors.grey,
                                        ),
                                      ),
                                    ),
                                  const SizedBox(height: 6),
                                  Text(
                                    guidedLabels[i],
                                    style: const TextStyle(
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                  Text(
                                    photos[i] == null ? '사진 선택' : '영역 확인됨 · 교체',
                                    style: const TextStyle(
                                      fontSize: 11,
                                      color: kBlue,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
              const SizedBox(height: 12),
              TextField(
                controller: name,
                maxLength: 80,
                enabled: !loading,
                decoration: _inputDeco('캐리어 이름 (선택)'),
              ),
              CheckboxListTile(
                value: angles,
                onChanged: loading || photoCount != 5
                    ? null
                    : (v) => setState(() => angles = v == true),
                contentPadding: EdgeInsets.zero,
                controlAffinity: ListTileControlAffinity.leading,
                title: const Text(
                  '같은 캐리어의 정면·측면·후면·상단·하단 사진 5장임을 확인했어요',
                  style: TextStyle(fontSize: 13),
                ),
              ),
              const SizedBox(height: 12),
              FilledButton(
                onPressed: !loading && photoCount == 5 && angles
                    ? submit
                    : null,
                style: FilledButton.styleFrom(
                  backgroundColor: kNavy,
                  minimumSize: const Size(double.infinity, 52),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                child: Text(
                  loading ? '사진 확인 중…' : '등록하기',
                  style: const TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              if (loading)
                const Padding(
                  padding: EdgeInsets.all(16),
                  child: Center(child: CircularProgressIndicator()),
                ),
              if (error != null) ...[
                const SizedBox(height: 14),
                _errorBox(error!),
              ],
              if (result != null) ...[
                const SizedBox(height: 20),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: const Color(0xFFE7F7EC),
                    borderRadius: BorderRadius.circular(14),
                  ),
                  child: Column(
                    children: [
                      const Icon(Icons.check_circle, color: kGreen),
                      const SizedBox(height: 8),
                      const Text(
                        '등록 완료!',
                        style: TextStyle(
                          fontWeight: FontWeight.bold,
                          color: kGreen,
                          fontSize: 16,
                        ),
                      ),
                      const SizedBox(height: 12),
                      carrierThumb(result!['thumbnail'], size: 140),
                      const SizedBox(height: 8),
                      Text(
                        '캐리어 #${result!['carrier_id']} · 사진 ${result!['image_count'] ?? 2}장',
                        style: const TextStyle(fontSize: 13),
                      ),
                      if (result!['image_count'] == 5)
                        TextButton(
                          onPressed: () => Navigator.push(
                            context,
                            MaterialPageRoute(
                              builder: (_) => SavedGuidedPhotosScreen(
                                carrierId: result!['carrier_id'] as int,
                              ),
                            ),
                          ),
                          child: const Text('저장된 사진 5장 보기'),
                        ),
                    ],
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    ],
  );
}

class DetectCompareScreen extends StatefulWidget {
  const DetectCompareScreen({super.key});
  @override
  State<DetectCompareScreen> createState() => _DetectCompareScreenState();
}

class _DetectCompareScreenState extends State<DetectCompareScreen> {
  bool loading = false;
  PreparedPhoto? query;
  Map<String, dynamic>? result, topCarrier;
  String? error;
  List<dynamic> carriers = [];
  int? target;
  @override
  void initState() {
    super.initState();
    ApiService.getCarriers()
        .then((v) {
          if (mounted) {
            setState(
              () => carriers = v
                  .where((c) => c['live_compatible'] == true)
                  .toList(),
            );
          }
        })
        .catchError((Object _) {});
  }

  Future<void> match() async {
    try {
      final file = await ImagePicker().pickImage(source: ImageSource.gallery);
      if (file == null || !mounted) return;
      setState(() {
        loading = true;
        error = null;
        result = null;
        topCarrier = null;
      });
      final prepared = await preparePhoto(context, file);
      if (prepared == null) return;
      final data = await ApiService.matchImage(
        prepared.name,
        prepared.bytes,
        prepared.roi,
        target: target,
      );
      Map<String, dynamic>? top;
      if (data['top1_id'] != null) {
        try {
          top = Map<String, dynamic>.from(
            await ApiService.get('/carriers/${data['top1_id']}'),
          );
        } catch (_) {}
      }
      if (mounted) {
        setState(() {
          query = prepared;
          result = data;
          topCarrier = top;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(
          () => error = e is ApiError
              ? e.message
              : '사진을 확인하지 못했어요. 연결 상태를 확인한 뒤 다시 시도해주세요.',
        );
      }
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      topBar('캐리어 확인'),
      Expanded(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                '벨트에서 찍은 사진을 확인하세요',
                style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 4),
              const Text(
                '사진에서 캐리어 영역을 지정하면\n등록된 캐리어와 비교해 알려드려요.',
                style: TextStyle(color: Colors.grey, fontSize: 13),
              ),
              const SizedBox(height: 16),
              DropdownButtonFormField<int>(
                initialValue: target,
                decoration: _inputDeco('찾을 캐리어 (선택)'),
                items: [
                  const DropdownMenuItem<int>(
                    value: null,
                    child: Text('등록된 캐리어 전체'),
                  ),
                  for (final c in carriers)
                    DropdownMenuItem(
                      value: c['carrier_id'] as int,
                      child: Text(
                        c['display_name']?.toString().isNotEmpty == true
                            ? c['display_name']
                            : '캐리어 #${c['carrier_id']}',
                      ),
                    ),
                ],
                onChanged: loading ? null : (v) => setState(() => target = v),
              ),
              const SizedBox(height: 16),
              FilledButton(
                onPressed: loading ? null : match,
                style: FilledButton.styleFrom(
                  backgroundColor: kNavy,
                  minimumSize: const Size(double.infinity, 52),
                ),
                child: Text(loading ? '확인 중…' : '사진 올려서 확인'),
              ),
              if (loading)
                const Padding(
                  padding: EdgeInsets.all(16),
                  child: Center(child: CircularProgressIndicator()),
                ),
              if (error != null) ...[
                const SizedBox(height: 16),
                _errorBox(error!),
              ],
              if (result != null) ...[const SizedBox(height: 20), resultCard()],
            ],
          ),
        ),
      ),
    ],
  );
  Widget resultCard() {
    final accepted = result!['accepted'] == true;
    final score = result!['similarity'] as num?;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: accepted ? const Color(0xFFE7F7EC) : Colors.white,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: accepted ? kGreen : kCardBorder),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                accepted ? Icons.check_circle_outline : Icons.help_outline,
                color: accepted ? kGreen : Colors.grey,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  accepted ? '유사한 캐리어 후보를 찾았어요' : '일치 여부를 확인하지 못했어요',
                  style: const TextStyle(
                    fontWeight: FontWeight.bold,
                    fontSize: 16,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceEvenly,
            children: [
              Column(
                children: [
                  Image.memory(
                    query!.preview,
                    width: 100,
                    height: 100,
                    fit: BoxFit.contain,
                  ),
                  const Text(
                    '올린 사진',
                    style: TextStyle(fontSize: 11, color: Colors.black54),
                  ),
                ],
              ),
              const Icon(Icons.compare_arrows, color: Colors.black38),
              Column(
                children: [
                  carrierThumb(topCarrier?['thumbnail'], size: 100),
                  const Text(
                    '가장 비슷한 등록',
                    style: TextStyle(fontSize: 11, color: Colors.black54),
                  ),
                ],
              ),
            ],
          ),
          const SizedBox(height: 12),
          _infoRow('코사인 유사도', score?.toStringAsFixed(4) ?? '비교할 등록 없음'),
          if (result!['top1_id'] != null)
            _infoRow('후보 캐리어', '#${result!['top1_id']}'),
          if (target != null && result!['top1_id'] != target)
            const Text(
              '선택한 캐리어와 다른 후보예요.',
              style: TextStyle(color: Colors.deepOrange, fontSize: 12),
            ),
          const SizedBox(height: 8),
          const Text(
            '유사도는 정답 확률이 아니에요. 같은 실물인지 직접 확인해주세요.',
            style: TextStyle(fontSize: 12, color: Colors.black54),
          ),
        ],
      ),
    );
  }
}

class NotificationScreen extends StatelessWidget {
  const NotificationScreen({super.key});
  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      topBar('알림'),
      const Expanded(child: BrowserPanel(mode: 'viewer')),
    ],
  );
}
