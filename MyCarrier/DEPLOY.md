# 내캐리어 클라우드 배포 가이드 (Hugging Face Spaces)

백엔드 + Flutter 웹앱을 **한 Space에 올려서 링크 하나로** 팀원 누구나 접속.

---

## 0. 준비
- Hugging Face 계정 (무료) : https://huggingface.co/join
- 로컬에 git 설치
- `embedder.py` 가 **ResNet18 버전**인지 확인 (DINOv2 아님)

---

## 1. Flutter 웹 빌드 → webapp 폴더로
플러터 프로젝트 루트(= naecarrier)에서:

```bash
cd /Users/johyunjune/Documents/naecarrier
flutter build web --release

# 빌드 결과를 백엔드 폴더의 webapp/ 로 복사
rm -rf MyCarrier/webapp && mkdir -p MyCarrier/webapp
cp -r build/web/* MyCarrier/webapp/
```

> 이제 MyCarrier 안에 webapp/ 가 생김. 백엔드가 이 폴더를 앱 화면으로 서빙함.

---

## 2. Hugging Face Space 만들기
1. https://huggingface.co/new-space 접속
2. 이름: `mycarrier` (원하는 이름)
3. **SDK: Docker** 선택, **Blank** 템플릿
4. Create Space

---

## 3. 코드 올리기
Space를 만들면 git 주소가 나와. 그걸 clone 해서 MyCarrier 내용을 넣고 push:

```bash
# 어디든 작업 폴더에서
git clone https://huggingface.co/spaces/<네아이디>/mycarrier
cd mycarrier

# MyCarrier의 배포 파일들을 복사 (webapp 포함)
cp -r /Users/johyunjune/Documents/naecarrier/MyCarrier/* .
# secret.py, carriers.db, dinoenv 등은 올리지 않기 (아래 체크)

git add .
git commit -m "deploy mycarrier"
git push
```

> push 할 때 아이디 / **토큰**(비밀번호 자리)을 물어봐.
> 토큰은 https://huggingface.co/settings/tokens 에서 "write" 권한으로 발급.

### 올라가면 안 되는 것 (체크)
- `secret.py` (키는 아래 4번처럼 secret으로)
- `carriers.db`, `dinoenv/`, `__pycache__/`, `embedder_dino.py`, `test_*.py`
  (`.dockerignore`에 이미 들어있지만, git push 전에 한 번 확인)

---

## 4. 공공데이터 키를 Space secret으로
1. Space 페이지 → **Settings** → **Variables and secrets**
2. **New secret** 클릭
3. Name: `SERVICE_KEY`  /  Value: (네 공공데이터 인증키)
4. 저장

> main.py가 환경변수 SERVICE_KEY를 먼저 읽게 돼 있어서 이걸로 동작함.

---

## 5. 빌드 기다리기 → 접속
- push하면 Space가 자동으로 Docker 빌드 (torch 받느라 **첫 빌드 ~10분**)
- "Running" 되면 Space URL 열기 → **바로 앱 화면**
- 이 URL을 팀원들에게 공유하면 끝! (아무 기기 브라우저에서 접속)

---

## 참고 (알아두면 좋음)
- **무료 Space는 안 쓰면 잠듦** → 다시 열 때 첫 접속이 느림(깨어나며 모델 로드). 조금 기다리면 정상.
- **carriers.db는 재시작/재빌드 시 초기화됨** (무료는 영구 저장 없음). 데모엔 충분.
  영구 저장이 필요하면 Space에 Persistent Storage(유료) 붙이거나 DB를 외부로 분리.
- 모델은 ResNet18(데모용). 준우 Re-ID 모델 나오면 embedder.py만 교체 후 다시 push.
- 코드 수정 후 재배포: 바뀐 파일 `git add → commit → push` 하면 자동 재빌드.
