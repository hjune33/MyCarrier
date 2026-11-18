# Mac Studio Codex Remote에 전달할 점검 요청

> 후속 범위 확정: 사용자가 7번 실제 Mac 점검을 이번 작업에서 제외했다. 아래 프로브/연결 설명은 시도 및 향후 참고 기록이며 현재 작업의 미완료 조건이 아니다. 학습 방식별 자원 비교는 실측 없는 이론 추정으로 유지한다.

앱 목록에서 기존 Codex Remote 호스트가 확인됐다. 현재 Cloud 작업에는 해당
호스트로 새 명령을 전송하거나 작업을 생성/이관하는 도구가 없어, 아래 요청을
**Mac Studio의 Codex Remote 작업에서** 실행하면 된다. 별도 SSH 설정은 필요하지 않다.
현재 Cloud의 Linux 결과를 Mac 측정값으로 사용하지 않는다.

```text
MyCarrier 로컬 학습 준비를 위한 읽기 전용 시스템 점검만 실행해줘.

실제 학습·모델 추론·backward·모델 가중치/학습 코드 변경·패키지 설치·정리/삭제·
OS 설정 변경·유료 GPU 생성은 하지 마.

현재 이 작업이 Mac Studio에서 실행되는지 uname/platform으로 먼저 확인하고,
CPU/칩·물리/논리 코어·GPU/Metal/GPU 코어·통합 메모리 용량·macOS 버전,
MyCarrier 데이터 저장 볼륨의 전체/사용/여유 bytes를 기록해줘.
system_profiler/sysctl 출력에서 일련번호나 계정 인증정보는 보고서에 넣지 마.

기존 MyCarrier 학습용 Python 환경이 있으면 그 환경을 사용하고 새로 설치하지 마.
Python/PyTorch 버전, torch.backends.mps.is_built()/is_available()를 확인해줘.
가능하면 모델을 만들지 않고 2x2 float32 행렬곱 한 번만 MPS에서 실행해 확인해줘.
이는 DINOv2 backward나 전체 학습의 메모리 적합성 검증이 아니라 장치 프로브야.
PyTorch가 없거나 환경을 식별하지 못하면 미확인으로 기록하고 임의 설치하지 마.

Git의 codex/head-only-finetuning-20261105에 있는 scripts/probe_local_mac.py를
읽기 전용 점검에 사용할 수 있어. 기존 checkout/사용자 변경을 덮어쓰거나 reset하지 마.
결과는 mac-probe.json 및 짧은 요약으로 남겨줘. 원본 데이터와 실험은 건드리지 마.
```

이 요청은 환경 점검만을 위한 것이다. 파인튜닝 승인을 대신하지 않는다.
