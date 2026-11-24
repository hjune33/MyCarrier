part of 'main.dart';

class PreparedPhoto {
  final String name;
  final Uint8List bytes;
  final Map<String, dynamic> roi;
  final Uint8List preview;
  PreparedPhoto(this.name, this.bytes, this.roi, this.preview);
}

Future<PreparedPhoto?> preparePhoto(
  BuildContext context,
  XFile file, {
  String? viewLabel,
}) async {
  final bytes = await file.readAsBytes();
  final proposal = await ApiService.proposals(file.name, bytes);
  if (!context.mounted) return null;
  final roi = await Navigator.of(context).push<Map<String, dynamic>>(
    MaterialPageRoute(
      fullscreenDialog: true,
      builder: (_) => RoiEditor(proposal: proposal, viewLabel: viewLabel),
    ),
  );
  if (roi == null) return null;
  return PreparedPhoto(
    file.name,
    bytes,
    roi,
    base64Decode((proposal['preview'] as String).split(',').last),
  );
}

class RoiEditor extends StatefulWidget {
  final Map<String, dynamic> proposal;
  final String? viewLabel;
  const RoiEditor({super.key, required this.proposal, this.viewLabel});
  @override
  State<RoiEditor> createState() => _RoiEditorState();
}

class _RoiEditorState extends State<RoiEditor> {
  Rect? box;
  Offset? origin;
  Rect? original;
  String action = 'draw';
  int? candidate;
  double get width => (widget.proposal['width'] as num).toDouble();
  double get height => (widget.proposal['height'] as num).toDouble();
  List<dynamic> get candidates => widget.proposal['candidates'] as List? ?? [];
  bool get valid => box != null && box!.width >= 32 && box!.height >= 32;

  Offset point(Offset local, Size size) => Offset(
    (local.dx / size.width * width).clamp(0, width),
    (local.dy / size.height * height).clamp(0, height),
  );
  void begin(Offset local, Size size) {
    final p = point(local, size);
    origin = p;
    original = box;
    final radius = 24 * width / size.width;
    if (box != null && (box!.bottomRight - p).distance <= radius) {
      action = 'resize';
    } else if (box?.contains(p) == true) {
      action = 'move';
    } else {
      action = 'draw';
    }
  }

  void update(Offset local, Size size) {
    if (origin == null) return;
    final p = point(local, size);
    setState(() {
      candidate = null;
      if (action == 'move') {
        final old = original!;
        final x = (old.left + p.dx - origin!.dx).clamp(0, width - old.width);
        final y = (old.top + p.dy - origin!.dy).clamp(0, height - old.height);
        box = Rect.fromLTWH(x.toDouble(), y.toDouble(), old.width, old.height);
      } else if (action == 'resize') {
        final old = original!;
        box = Rect.fromLTRB(
          old.left,
          old.top,
          p.dx.clamp(old.left + 1, width),
          p.dy.clamp(old.top + 1, height),
        );
      } else {
        box = Rect.fromPoints(origin!, p);
      }
    });
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: kBg,
    appBar: AppBar(
      title: Text(
        widget.viewLabel == null ? '캐리어 영역 확인' : '${widget.viewLabel} 사진 영역 확인',
      ),
      backgroundColor: kBg,
    ),
    body: Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 520),
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            const Text(
              '손잡이와 바퀴까지 포함해주세요',
              style: TextStyle(fontWeight: FontWeight.bold, fontSize: 18),
            ),
            const SizedBox(height: 8),
            Text(
              candidates.isEmpty
                  ? '자동으로 찾지 못했어요. 사진 위를 드래그해 직접 그려주세요.'
                  : '자동 탐지 후보를 고른 뒤 영역이 맞는지 확인해주세요.',
              style: const TextStyle(color: Colors.black54, fontSize: 13),
            ),
            const SizedBox(height: 12),
            if (candidates.isNotEmpty) ...[
              DropdownButtonFormField<int>(
                initialValue: candidate,
                hint: const Text('탐지된 캐리어 선택'),
                items: List.generate(
                  candidates.length,
                  (i) => DropdownMenuItem(value: i, child: Text('후보 ${i + 1}')),
                ),
                onChanged: (i) {
                  if (i == null) return;
                  final b = (candidates[i]['box'] as List)
                      .map((v) => (v as num).toDouble())
                      .toList();
                  setState(() {
                    candidate = i;
                    box = Rect.fromLTRB(b[0], b[1], b[2], b[3]);
                  });
                },
              ),
              const SizedBox(height: 12),
            ],
            LayoutBuilder(
              builder: (context, constraints) {
                final size = Size(
                  constraints.maxWidth,
                  constraints.maxWidth * height / width,
                );
                return Semantics(
                  label: '사진 위를 드래그해 영역을 그리고 내부를 움직이거나 오른쪽 아래 모서리로 크기를 바꾸세요.',
                  child: GestureDetector(
                    onPanStart: (d) => begin(d.localPosition, size),
                    onPanUpdate: (d) => update(d.localPosition, size),
                    onPanEnd: (_) {
                      origin = null;
                    },
                    child: SizedBox.fromSize(
                      size: size,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          Image.memory(
                            base64Decode(
                              (widget.proposal['preview'] as String)
                                  .split(',')
                                  .last,
                            ),
                            fit: BoxFit.fill,
                          ),
                          CustomPaint(painter: _RoiPainter(box, width, height)),
                        ],
                      ),
                    ),
                  ),
                );
              },
            ),
            const SizedBox(height: 12),
            const Text(
              '영역 안쪽은 이동, 오른쪽 아래 점은 크기 조절이에요. 아래 수치로도 수정할 수 있어요.',
              style: TextStyle(fontSize: 12, color: Colors.black54),
            ),
            if (box != null) ...[
              const SizedBox(height: 8),
              for (final entry in [
                ('가로 위치', box!.left, width - box!.width),
                ('세로 위치', box!.top, height - box!.height),
                ('영역 너비', box!.width, width - box!.left),
                ('영역 높이', box!.height, height - box!.top),
              ].indexed)
                Row(
                  children: [
                    SizedBox(
                      width: 72,
                      child: Text(
                        entry.$2.$1,
                        style: const TextStyle(fontSize: 12),
                      ),
                    ),
                    Expanded(
                      child: Slider(
                        min: 0,
                        max: math.max(1, entry.$2.$3),
                        value: entry.$2.$2.clamp(0, math.max(1, entry.$2.$3)),
                        semanticFormatterCallback: (v) => '${v.round()} 픽셀',
                        onChanged: (v) => setState(() {
                          final b = box!;
                          box = switch (entry.$1) {
                            0 => Rect.fromLTWH(v, b.top, b.width, b.height),
                            1 => Rect.fromLTWH(b.left, v, b.width, b.height),
                            2 => Rect.fromLTWH(
                              b.left,
                              b.top,
                              math.max(1, v),
                              b.height,
                            ),
                            _ => Rect.fromLTWH(
                              b.left,
                              b.top,
                              b.width,
                              math.max(1, v),
                            ),
                          };
                          candidate = null;
                        }),
                      ),
                    ),
                  ],
                ),
            ],
            if (box != null && !valid)
              const Text(
                '캐리어 영역을 더 크게 지정해주세요.',
                style: TextStyle(color: Colors.red),
              ),
            const SizedBox(height: 16),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: kNavy,
                padding: const EdgeInsets.all(16),
              ),
              onPressed: valid
                  ? () => Navigator.pop(context, {
                      'source_sha256': widget.proposal['source_sha256'],
                      'box': [box!.left, box!.top, box!.right, box!.bottom],
                    })
                  : null,
              child: const Text('이 영역으로 사용'),
            ),
            TextButton(
              onPressed: () => setState(() {
                box = null;
                candidate = null;
              }),
              child: const Text('다시 그리기'),
            ),
          ],
        ),
      ),
    ),
  );
}

class _RoiPainter extends CustomPainter {
  final Rect? box;
  final double width, height;
  _RoiPainter(this.box, this.width, this.height);
  @override
  void paint(Canvas canvas, Size size) {
    if (box == null) return;
    final b = Rect.fromLTRB(
      box!.left / width * size.width,
      box!.top / height * size.height,
      box!.right / width * size.width,
      box!.bottom / height * size.height,
    );
    final path = Path()
      ..addRect(Offset.zero & size)
      ..addRect(b);
    path.fillType = PathFillType.evenOdd;
    canvas.drawPath(path, Paint()..color = Colors.black.withValues(alpha: .4));
    canvas.drawRect(
      b,
      Paint()
        ..color = kBlue
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3,
    );
    canvas.drawCircle(b.bottomRight, 9, Paint()..color = kBlue);
    canvas.drawCircle(b.bottomRight, 4, Paint()..color = Colors.white);
  }

  @override
  bool shouldRepaint(_RoiPainter old) =>
      old.box != box || old.width != width || old.height != height;
}
