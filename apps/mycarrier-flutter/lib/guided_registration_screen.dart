part of 'main.dart';

class SavedGuidedPhotosScreen extends StatefulWidget {
  final int carrierId;
  const SavedGuidedPhotosScreen({super.key, required this.carrierId});
  @override
  State<SavedGuidedPhotosScreen> createState() => _SavedGuidedPhotosState();
}

class _SavedGuidedPhotosState extends State<SavedGuidedPhotosScreen> {
  late Future<List<Uint8List>> photos;
  @override
  void initState() {
    super.initState();
    photos = load();
  }

  Future<List<Uint8List>> load() => Future.wait([
    for (final view in guidedViews)
      ApiService.savedPhoto(widget.carrierId, view),
  ]);
  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('등록 사진 5장')),
    body: Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 430),
        child: FutureBuilder<List<Uint8List>>(
          future: photos,
          builder: (context, snapshot) {
            if (snapshot.hasError) {
              return Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Text('저장된 사진을 불러오지 못했어요.'),
                  TextButton(
                    onPressed: () => setState(() => photos = load()),
                    child: const Text('다시 불러오기'),
                  ),
                ],
              );
            }
            if (!snapshot.hasData) return const CircularProgressIndicator();
            return ListView(
              padding: const EdgeInsets.all(20),
              children: [
                for (var i = 0; i < 5; i++)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 24),
                    child: Column(
                      children: [
                        Text(
                          guidedLabels[i],
                          style: const TextStyle(
                            fontSize: 18,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Image.memory(
                          snapshot.data![i],
                          height: 260,
                          fit: BoxFit.contain,
                        ),
                      ],
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    ),
  );
}

const guidedViews = ['front', 'side', 'back', 'top', 'bottom'];
const guidedLabels = ['정면', '측면', '후면', '상단', '하단'];
const guidedHints = [
  '손잡이를 넣고 캐리어 앞면 전체를 보여주세요.',
  '캐리어를 옆으로 돌려 측면 전체를 보여주세요.',
  '캐리어를 돌려 뒷면 전체를 보여주세요.',
  '카메라를 위에서 비춰 윗부분을 보여주세요.',
  '캐리어를 안전하게 눕혀 바닥과 바퀴를 보여주세요.',
];

class GuidedShot {
  final CameraFrame frame;
  final Map<String, dynamic> quality;
  final List<double>? region;
  GuidedShot(this.frame, this.quality, List<double>? region)
    : region = region == null ? null : List.unmodifiable(region);
}

class GuidedRegistrationScreen extends StatefulWidget {
  final CameraDevice camera;
  final CameraStartup startup;
  final String initialName;
  final int Function()? milliseconds;
  const GuidedRegistrationScreen({
    super.key,
    required this.camera,
    required this.startup,
    this.initialName = '',
    this.milliseconds,
  });
  @override
  State<GuidedRegistrationScreen> createState() => _GuidedRegistrationState();
}

class _GuidedRegistrationState extends State<GuidedRegistrationScreen> {
  final shots = List<GuidedShot?>.filled(5, null);
  final gate = GuidedCaptureGate();
  final clock = Stopwatch()..start();
  final name = TextEditingController();
  Timer? samplingTimer;
  Completer<void>? samplingWait;
  Completer<void>? cancelQuality;
  int stage = 0, generation = 0, failures = 0;
  bool opening = true,
      paused = false,
      editing = false,
      saving = false,
      confirmed = false;
  String message = '후면 카메라 권한을 확인하고 있어요.';
  String? error;
  List<double>? region;
  CameraFrame? latestFrame;
  Map<String, dynamic>? quality;
  int get now => widget.milliseconds?.call() ?? clock.elapsedMilliseconds;
  bool get complete => shots.every((shot) => shot != null);

  @override
  void initState() {
    super.initState();
    name.text = widget.initialName;
    widget.camera.addListener(cameraChanged);
    start(widget.startup);
  }

  void cameraChanged() {
    if (!mounted || opening || complete) return;
    if (!widget.camera.active) {
      generation++;
      cancelPending();
      gate.resetStability();
      setState(() {
        paused = true;
        message = '촬영을 멈췄어요. 화면으로 돌아온 뒤 카메라를 다시 연결해주세요.';
      });
    }
  }

  void cancelPending() {
    samplingTimer?.cancel();
    samplingTimer = null;
    final wait = samplingWait;
    samplingWait = null;
    if (wait != null && !wait.isCompleted) wait.complete();
    final abort = cancelQuality;
    cancelQuality = null;
    if (abort != null && !abort.isCompleted) abort.complete();
  }

  Future<void> nextSample() {
    final wait = Completer<void>();
    samplingWait = wait;
    samplingTimer = Timer(const Duration(milliseconds: 650), () {
      samplingTimer = null;
      samplingWait = null;
      if (!wait.isCompleted) wait.complete();
    });
    return wait.future;
  }

  Future<void> start(CameraStartup pending) async {
    try {
      final startupError = await pending.result;
      if (startupError != null) throw startupError;
      if (!mounted) return;
      setState(() {
        opening = false;
        paused = false;
        error = null;
        failures = 0;
      });
      loop(++generation);
    } catch (e) {
      if (mounted) {
        setState(() {
          opening = false;
          paused = true;
          error = cleanError(e);
          message = '카메라를 연결하지 못했어요. 권한을 확인한 뒤 다시 연결해주세요.';
        });
      }
    }
  }

  String cleanError(Object e) =>
      e is ApiError ? e.message : e.toString().replaceFirst('Bad state: ', '');

  void reconnect() {
    setState(() {
      opening = true;
      paused = false;
      error = null;
    });
    gate.resetStability();
    start(CameraStartup(widget.camera.open()));
  }

  Future<void> loop(int ticket) async {
    while (mounted &&
        ticket == generation &&
        !complete &&
        !editing &&
        !paused) {
      try {
        final sent = now;
        final frame = await widget.camera.frame();
        if (latestFrame != null &&
            (frame.width != latestFrame!.width ||
                frame.height != latestFrame!.height)) {
          region = null;
          gate.resetStability();
        }
        latestFrame = frame;
        final abort = Completer<void>();
        cancelQuality = abort;
        Map<String, dynamic> result;
        try {
          result = await ApiService.checkGuided(
            frame.bytes,
            region,
            cancel: abort.future,
          );
        } finally {
          if (identical(cancelQuality, abort)) cancelQuality = null;
        }
        if (!mounted || ticket != generation || paused || editing) return;
        failures = 0;
        // A slow response must not trigger a shutter for an old scene.
        final fresh = now - sent <= 2000;
        if (!fresh) gate.resetStability();
        final capture = fresh && gate.observe(result, now);
        setState(() {
          quality = result;
          message = result['message'] ?? '캐리어를 화면에 맞춰주세요.';
          error = null;
          if (!fresh) message = '연결이 늦어 촬영을 보류했어요. 잠시 그대로 유지해주세요.';
          if (capture) {
            shots[stage] = GuidedShot(frame, result, region);
            confirmed = false;
            gate.next(result['signature'] as String, now);
            region = null;
            stage = shots.indexWhere((shot) => shot == null);
            if (stage < 0) stage = 4;
            message = complete
                ? '다섯 방향 촬영을 마쳤어요. 사진을 확인해주세요.'
                : '${guidedLabels[stage]}을 찍어주세요.';
          }
        });
        if (complete) {
          widget.camera.stop();
          return;
        }
      } catch (e) {
        if (!mounted || ticket != generation || editing) return;
        gate.resetStability();
        failures++;
        setState(() {
          error = cleanError(e);
          message = '촬영하지 않았어요. 연결을 확인하고 있어요.';
        });
        if (failures >= 3 || e is ApiError && e.status == 401) {
          widget.camera.stop();
          if (mounted) setState(() => paused = true);
          return;
        }
      }
      if (!mounted || ticket != generation) return;
      await nextSample();
    }
  }

  Future<void> selectRegion() async {
    if (opening || paused || editing || saving) return;
    generation++;
    cancelPending();
    setState(() => editing = true);
    try {
      final frame = latestFrame ?? await widget.camera.frame();
      final proposal = await ApiService.proposals('region.jpg', frame.bytes);
      if (!mounted) return;
      final selected = await Navigator.push<Map<String, dynamic>>(
        context,
        MaterialPageRoute(builder: (_) => RoiEditor(proposal: proposal)),
      );
      if (!mounted) return;
      if (selected != null) {
        final box = (selected['box'] as List).cast<num>();
        region = [
          box[0] / frame.width,
          box[1] / frame.height,
          box[2] / frame.width,
          box[3] / frame.height,
        ];
        gate.resetStability();
      }
    } catch (e) {
      if (mounted) setState(() => error = cleanError(e));
    } finally {
      if (mounted) {
        setState(() => editing = false);
        if (widget.camera.active) {
          loop(++generation);
        } else {
          setState(() => paused = true);
        }
      }
    }
  }

  void retake(int index) {
    generation++;
    cancelPending();
    setState(() {
      shots[index] = null;
      stage = index;
      confirmed = false;
      region = null;
    });
    gate.lastAcceptedSignature = null;
    gate.notBefore = 0;
    reconnect();
  }

  Future<void> save() async {
    if (!complete || !confirmed || saving) return;
    setState(() {
      saving = true;
      error = null;
    });
    try {
      final result = await ApiService.registerGuided(
        name.text.trim(),
        AppState.flightNo.value ?? '',
        [for (final shot in shots) shot!.frame.bytes],
        [for (final shot in shots) shot!.region],
        confirmed,
      );
      if (mounted) Navigator.pop(context, result);
    } catch (e) {
      if (mounted) {
        setState(
          () => error = e is ApiError && e.status == 422
              ? cleanError(e)
              : '${cleanError(e)} 등록 응답이 불확실하면 홈의 목록을 먼저 확인해주세요.',
        );
      }
    } finally {
      if (mounted) setState(() => saving = false);
    }
  }

  @override
  void dispose() {
    generation++;
    cancelPending();
    widget.camera.removeListener(cameraChanged);
    widget.camera.dispose();
    name.dispose();
    clock.stop();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: kBg,
    appBar: AppBar(title: const Text('5방향 자동 촬영'), backgroundColor: kBg),
    body: Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 430),
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                complete ? '촬영한 사진을 확인해주세요' : '${guidedLabels[stage]}을 찍어주세요',
                style: const TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 8),
              Text(
                complete ? '각 사진을 눌러 해당 방향만 다시 촬영할 수 있어요.' : guidedHints[stage],
                style: const TextStyle(color: Colors.black54),
              ),
              const SizedBox(height: 16),
              LinearProgressIndicator(
                value: shots.where((s) => s != null).length / 5,
                minHeight: 6,
              ),
              const SizedBox(height: 8),
              Text('${shots.where((s) => s != null).length}/5 촬영 완료'),
              const SizedBox(height: 16),
              if (!complete) ...[
                ClipRRect(
                  borderRadius: BorderRadius.circular(18),
                  child: Container(
                    color: kNavy,
                    height: 310,
                    width: double.infinity,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        widget.camera.preview(),
                        IgnorePointer(
                          child: Padding(
                            padding: const EdgeInsets.all(18),
                            child: DecoratedBox(
                              decoration: BoxDecoration(
                                border: Border.all(
                                  color: gate.stable > 0
                                      ? Colors.greenAccent
                                      : Colors.white70,
                                  width: 3,
                                ),
                                borderRadius: BorderRadius.circular(24),
                              ),
                            ),
                          ),
                        ),
                        if (opening)
                          const Center(
                            child: CircularProgressIndicator(
                              color: Colors.white,
                            ),
                          ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  message,
                  style: const TextStyle(fontWeight: FontWeight.w600),
                  semanticsLabel: message,
                ),
                if (gate.stable > 0)
                  Text('안정적으로 유지 중 · ${gate.stable.clamp(0, 3)}/3'),
                if (gate.waitingForTurn && !paused)
                  TextButton(
                    onPressed: () => setState(() {
                      gate.directionConfirmed = true;
                      gate.resetStability();
                    }),
                    child: const Text('안내한 방향으로 바꿨어요'),
                  ),
                if (region != null)
                  const Text(
                    '직접 지정한 영역을 확인 중이에요. 캐리어 전체인지 확인해주세요.',
                    style: TextStyle(fontSize: 12, color: kBlue),
                  ),
                if (paused)
                  FilledButton.icon(
                    onPressed: opening ? null : reconnect,
                    icon: const Icon(Icons.videocam),
                    label: const Text('카메라 다시 연결'),
                  ),
                Row(
                  children: [
                    Expanded(
                      child: TextButton(
                        onPressed: opening || paused || editing
                            ? null
                            : selectRegion,
                        child: const Text('캐리어 영역 직접 지정'),
                      ),
                    ),
                    if (region != null)
                      TextButton(
                        onPressed: () => setState(() {
                          region = null;
                          gate.resetStability();
                        }),
                        child: const Text('자동 탐지로'),
                      ),
                  ],
                ),
                const Text(
                  '선명하고 안정적인 상태가 이어지면 자동으로 찍어요. 방향은 안내에 맞춰 직접 바꿔주세요. 상단·하단이 탐지되지 않으면 영역을 직접 지정하세요.',
                  style: TextStyle(fontSize: 12, color: Colors.black54),
                ),
              ],
              if (error != null)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  child: _errorBox(error!),
                ),
              const SizedBox(height: 18),
              Wrap(
                spacing: 10,
                runSpacing: 12,
                children: [
                  for (var i = 0; i < 5; i++)
                    SizedBox(
                      width: 104,
                      child: Column(
                        children: [
                          if (shots[i] != null)
                            ClipRRect(
                              borderRadius: BorderRadius.circular(10),
                              child: Image.memory(
                                shots[i]!.frame.bytes,
                                width: 104,
                                height: 90,
                                fit: BoxFit.contain,
                              ),
                            )
                          else
                            Container(
                              width: 104,
                              height: 90,
                              decoration: BoxDecoration(
                                color: Colors.white,
                                borderRadius: BorderRadius.circular(10),
                              ),
                              child: const Icon(
                                Icons.photo_outlined,
                                color: Colors.grey,
                              ),
                            ),
                          Text(guidedLabels[i]),
                          if (shots[i] != null)
                            TextButton(
                              onPressed: saving || editing || opening
                                  ? null
                                  : () => retake(i),
                              child: const Text('다시 촬영'),
                            ),
                        ],
                      ),
                    ),
                ],
              ),
              if (complete) ...[
                const SizedBox(height: 20),
                TextField(
                  controller: name,
                  enabled: !saving,
                  maxLength: 80,
                  decoration: _inputDeco('캐리어 이름 (선택)'),
                ),
                CheckboxListTile(
                  value: confirmed,
                  onChanged: saving
                      ? null
                      : (value) => setState(() => confirmed = value == true),
                  contentPadding: EdgeInsets.zero,
                  title: const Text(
                    '같은 캐리어의 정면·측면·후면·상단·하단 사진임을 확인했어요',
                    style: TextStyle(fontSize: 13),
                  ),
                ),
                const Text(
                  '방향과 실물 동일성을 자동으로 판별한 결과는 아니에요.',
                  style: TextStyle(fontSize: 12, color: Colors.black54),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton(
                    onPressed: confirmed && !saving ? save : null,
                    child: Text(saving ? '사진 5장 저장 중…' : '이 5장으로 등록'),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    ),
  );
}
