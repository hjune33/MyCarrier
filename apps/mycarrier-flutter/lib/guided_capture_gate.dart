/// Capture timing uses monotonic elapsed milliseconds. Matching thresholds are
/// deliberately absent: this gate checks image capture, never identity scores.
class GuidedCaptureGate {
  int stable = 0, firstStable = 0, notBefore = 0;
  int lastObserved = -1;
  String? previousSignature, previousRaw, lastAcceptedSignature;
  List<double>? previousBox;
  bool directionConfirmed = false;

  static int distance(String a, String b) {
    var bits = BigInt.parse(a, radix: 16) ^ BigInt.parse(b, radix: 16);
    var count = 0;
    while (bits != BigInt.zero) {
      bits &= bits - BigInt.one;
      count++;
    }
    return count;
  }

  void resetStability() {
    stable = 0;
    previousBox = null;
    previousSignature = null;
    previousRaw = null;
    lastObserved = -1;
  }

  void next(String signature, int now) {
    resetStability();
    lastAcceptedSignature = signature;
    notBefore = now + 2000;
    directionConfirmed = false;
  }

  bool get waitingForTurn =>
      lastAcceptedSignature != null && !directionConfirmed;

  bool observe(Map<String, dynamic> quality, int now) {
    final signature = quality['signature'], raw = quality['source_sha256'];
    final box = (quality['normalized_box'] as List?)
        ?.cast<num>()
        .map((v) => v.toDouble())
        .toList();
    if (quality['acceptable'] != true ||
        now < notBefore ||
        signature is! String ||
        raw is! String ||
        box?.length != 4) {
      resetStability();
      return false;
    }
    if (lastAcceptedSignature != null &&
        !directionConfirmed &&
        distance(signature, lastAcceptedSignature!) < 6) {
      resetStability();
      return false;
    }
    var consistent =
        previousSignature != null &&
        now - lastObserved <= 2000 &&
        distance(signature, previousSignature!) <= 8;
    if (previousBox != null) {
      for (var i = 0; i < 4; i++) {
        if ((box![i] - previousBox![i]).abs() > .035) consistent = false;
      }
    }
    if (!consistent) {
      stable = 0;
      firstStable = now;
    }
    stable++;
    previousSignature = signature;
    previousBox = box;
    previousRaw = raw;
    lastObserved = now;
    return stable >= 3 && now - firstStable >= 900;
  }
}
