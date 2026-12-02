"""트랙 단위 판정 로직 (YOLO·모델·네트워크 없이 테스트 가능한 순수 로직).

한 트랙(같은 캐리어로 추적된 박스들)에 대해 서버 /match 결과를 여러 번 모아서 판정한다.
  - 한 장의 결과만으로 알림을 보내지 않는다 (가림·흔들림·각도 변화 대비).
  - hit = `notification_recommended=true` 인 판정
          (= 서버 threshold 수락 + Top-1 이 지정한 target carrier_id 와 일치)
  - 최근 window 번 판정 중 hit 가 min_votes 번 이상, 비율이 min_hit_ratio 이상 → MATCH (트랙당 1회)
    (최근 판정만 보는 이유: 화면에 들어오는 중·가려진 순간의 실패가 나중 판정을 끌어내리지 않게)
  - reject_after 번 이상 판정했고, 첫 판정부터 reject_min_sec 초가 지나도 MATCH 가 아니면 → reject
    (맥 판정은 빨라서 횟수만 보면 2~3초 만에 거절됨 → 시간 하한을 같이 둔다)

target 없이 돌릴 때(모니터 모드)는 hit 대신 `accepted` 된 Top-1 id 를 집계만 하고 알림은 보내지 않는다.
"""
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DecisionConfig:
    min_votes: int = 2          # 알림 전 최소 hit 수
    min_hit_ratio: float = 0.5  # 검색 중 hit 비율 하한
    reject_after: int = 6       # 이만큼 검색해도 MATCH 아니면 오답 확정 (아래 시간 조건도 만족해야)
    reject_min_sec: float = 0.0 # 첫 판정 후 이 시간(초)이 지나야 reject 가능 (0 = 횟수만 봄)
    window: int = 0             # MATCH 계산에 쓸 최근 판정 수 (0 = 전체)
    cooldown_sec: float = 30.0  # 알림 후 재알림 금지 시간 (ID 전환으로 같은 캐리어가 다시 잡히는 경우)


@dataclass
class TrackState:
    first_t: float
    state: str = "pending"                      # pending | MATCH | reject
    queries: int = 0
    hits: int = 0
    similarities: list = field(default_factory=list)
    accepted_ids: Counter = field(default_factory=Counter)
    last_search_frame: int = -10**9
    last_search_t: float = -1e9                 # 마지막 판정 요청 시각 (초)
    first_search_t: Optional[float] = None      # 첫 판정 결과 시각 (초)
    recent_hits: list = field(default_factory=list)   # 판정별 hit 여부 (순서대로)
    last_hit_search_id: Optional[str] = None
    best_similarity: Optional[float] = None
    best_crop: object = None
    best_conf: float = 0.0
    inflight: bool = False                      # 서버 판정 요청이 진행 중 (트랙당 동시에 1개만)

    @property
    def hit_ratio(self):
        return self.hits / self.queries if self.queries else 0.0

    def top_candidate(self):
        """모니터 모드용: 가장 많이 수락된 Top-1 carrier id (없으면 None)."""
        return self.accepted_ids.most_common(1)[0][0] if self.accepted_ids else None


def apply_result(track: TrackState, result: dict, cfg: DecisionConfig, target_id=None, now_t=None) -> str:
    """서버 /match 응답 1건을(search_client.to_result 형태) 트랙에 반영하고 새 상태를 반환한다.

    반환: "MATCH" 로 *새로* 바뀌었으면 "MATCH", 아니면 현재 state.
    """
    if track.state != "pending":
        return track.state

    track.queries += 1
    if track.first_search_t is None:
        track.first_search_t = now_t
    sim = result.get("similarity")
    if sim is not None:
        track.similarities.append(float(sim))
        if track.best_similarity is None or sim > track.best_similarity:
            track.best_similarity = float(sim)
    if result.get("accepted") and result.get("top1_id") is not None:
        track.accepted_ids[result["top1_id"]] += 1

    hit = bool(target_id is not None and result.get("notification_recommended"))
    track.recent_hits.append(hit)
    if hit:
        track.hits += 1
        track.last_hit_search_id = result.get("search_id")

    recent = track.recent_hits[-cfg.window:] if cfg.window else track.recent_hits
    r_hits = sum(recent)
    if (target_id is not None and r_hits >= cfg.min_votes
            and r_hits / len(recent) >= cfg.min_hit_ratio):
        track.state = "MATCH"
    elif track.queries >= cfg.reject_after and (
            now_t is None or track.first_search_t is None
            or now_t - track.first_search_t >= cfg.reject_min_sec):
        track.state = "reject"
    return track.state


class AlertGate:
    """같은 캐리어가 트랙 ID만 바뀌어 다시 잡혔을 때 중복 알림을 막는다."""

    def __init__(self, cooldown_sec: float):
        self.cooldown_sec = cooldown_sec
        self.last_alert_t: Optional[float] = None

    def allow(self, t: float) -> bool:
        if self.last_alert_t is not None and t - self.last_alert_t < self.cooldown_sec:
            return False
        self.last_alert_t = t
        return True
