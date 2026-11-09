# API 명세

## POST /register — 캐리어 등록
사용자가 캐리어 영상/이미지를 올려 등록함

- 요청 (multipart/form-data): `user_id`(int), `flight_no`(str), `files`(영상/이미지 여러 장)

- 응답(성공): `{ "success": true, "carrier_id": 7 }`
- 응답(품질 미달): `{ "success": false, "reason": "quality_low", "message": "다시 촬영해주세요" }`



## GET /carriers — 매칭용 갤러리 제공
등록된 전체 캐리어 벡터를 내려줌 (매칭 모듈이 사용)

- 요청: 없음

- 응답: `[{ "carrier_id": 7, "user_id": 3, "embedding": [768개 float] }, ...]`



## POST /notify — 매칭 결과로 알림
매칭 결과를 받아 신뢰도 높으면 사용자에게 알림 보냄

- 요청 (JSON): `{ "carrier_id": 7, "similarity": 0.92, "confidence": "high" }`  (confidence: high/medium/low)

- 응답: `{ "success": true }`

- 동작: confidence "high"일 때 알림 발송



## GET /flight — 편명으로 수취대 조회  ✅ 구현됨
편명으로 수취대 번호·도착 시간 조회 (현재 목업, 추후 공공 API 연동)

- 요청: 쿼리 파라미터 `flight_no` (예: `?flight_no=KE123`)

- 응답(성공): `{ "success": true, "flight_no": "KE123", "belt_no": 5, "arrival_time": "14:30" }`
- 응답(없음): `{ "success": false, "message": "항공편 정보 없음" }`