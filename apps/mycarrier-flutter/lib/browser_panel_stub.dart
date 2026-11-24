import 'package:flutter/material.dart';

class BrowserPanel extends StatelessWidget {
  final String mode;
  const BrowserPanel({super.key, required this.mode});
  @override
  Widget build(BuildContext context) =>
      const Center(child: Text('실시간 카메라는 HTTPS 웹앱에서 사용해주세요.'));
}
