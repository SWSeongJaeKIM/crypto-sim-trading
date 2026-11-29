"""
실거래 설정 저장/조회.

local/live_trading_config.json 파일 하나에 다음을 저장한다:
- 업비트 API 키 (access_key, secret_key) — 이 파일은 로컬에만 있고 git에
  올라가지 않도록 .gitignore에 반드시 추가해야 한다 (아래 ensure_gitignored 참고)
- 가용 금액 한도 (max_capital_krw)
- 거래 허용 코인 목록 (allowed_coins) — 이미 보유 중인 코인은 여기서 자동 제외
- 일일 손실 한도 (daily_loss_limit_krw)
- 실행 상태 (running: bool, started_at, stopped_at)
- 일일 손익 추적용 기준점 (day_start_equity_krw, day_start_date)

주의: 이 모듈은 "설정의 읽기/쓰기"만 담당한다. 실제 주문 실행은 live_trading.py가
한다 — 설정 파일과 실행 로직을 분리해야 대시보드(설정 변경)와 실거래 루프(실행)가
서로 다른 프로세스에서 안전하게 같은 상태를 공유할 수 있다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "live_trading_config.json"

# portfolio.py의 COINS와 동일한 6개 코인. 여기서 따로 import하지 않는 이유:
# live_trading_config.py는 설정만 다루는 가벼운 모듈로 유지하고 portfolio.py에
# 대한 의존을 최소화하기 위함 (순환 import 방지 목적도 있음).
ALL_COINS = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA"]


def ensure_gitignored() -> None:
    """live_trading_config.json(API 키 포함)이 .gitignore에 없으면 추가한다.
    main_loop.py나 dashboard.py가 시작할 때 한 번 호출해서, 실수로 API 키가
    git에 커밋되는 사고를 예방한다."""
    gitignore_path = Path(__file__).parent.parent / ".gitignore"
    entry = "local/live_trading_config.json"
    existing = gitignore_path.read_text(encoding="utf-8") if gitignore_path.exists() else ""
    if entry not in existing:
        with gitignore_path.open("a", encoding="utf-8") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write(f"{entry}\n")


@dataclass
class LiveTradingConfig:
    access_key: str = ""
    secret_key: str = ""
    max_capital_krw: float = 0.0           # 자동매매가 굴릴 수 있는 최대 금액
    allowed_coins: list[str] = field(default_factory=list)  # 거래 허용 코인 (예: ["BTC", "ETH"])
    daily_loss_limit_krw: float = 0.0      # 이 금액 이상 하루 손실나면 자동 정지 (0이면 비활성화)
    running: bool = False
    started_at: str | None = None
    stopped_at: str | None = None
    stop_reason: str = ""                   # 마지막 정지 사유 (수동/일일손실한도 등)
    day_start_equity_krw: float = 0.0       # 오늘 하루 손익 계산 기준점(장 시작 평가금액)
    day_start_date: str = ""                # day_start_equity_krw를 기록한 날짜(YYYY-MM-DD, UTC)

    @property
    def has_credentials(self) -> bool:
        return bool(self.access_key and self.secret_key)

    def to_public_dict(self) -> dict:
        """대시보드에 보낼 때는 secret_key를 절대 노출하지 않는다.
        access_key도 전체를 보여주면 화면 캡처/스크린샷으로 유출될 수 있으니 일부만 마스킹."""
        d = asdict(self)
        d.pop("secret_key", None)
        if d.get("access_key"):
            ak = d["access_key"]
            d["access_key_masked"] = ak[:4] + "*" * max(0, len(ak) - 8) + ak[-4:] if len(ak) > 8 else "*" * len(ak)
        d.pop("access_key", None)
        return d


def load_config() -> LiveTradingConfig:
    if not CONFIG_PATH.exists():
        return LiveTradingConfig()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        # 알 수 없는 키가 섞여 들어와도(예: 이전 버전 설정 파일) 생성자가 터지지
        # 않도록, LiveTradingConfig가 아는 필드만 골라서 넘긴다.
        known_fields = {f for f in LiveTradingConfig.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return LiveTradingConfig(**filtered)
    except (json.JSONDecodeError, OSError, TypeError):
        return LiveTradingConfig()


def save_config(config: LiveTradingConfig) -> None:
    ensure_gitignored()
    CONFIG_PATH.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")


def compute_allowed_coins(requested_coins: list[str], currently_held_coins: set[str]) -> list[str]:
    """사용자가 요청한 허용 코인 목록에서, 이미 보유 중인 코인은 강제로 제외한다.
    "미리 들어가 있는 코인은 건들면 안 됨" 요구사항을 설정 저장 시점에 적용해서,
    live_trading.py가 매 사이클 다시 걸러낼 필요 없이 애초에 allowed_coins에
    안 들어가도록 한다 (이중 방어를 원하면 live_trading.py에서도 한 번 더 체크할 것)."""
    return [c for c in requested_coins if c not in currently_held_coins]


def start_trading(config: LiveTradingConfig, current_equity_krw: float) -> LiveTradingConfig:
    """Start 버튼 처리. 일일 손익 기준점을 지금 평가금액으로 새로 잡는다."""
    now = datetime.now(timezone.utc)
    config.running = True
    config.started_at = now.isoformat()
    config.stopped_at = None
    config.stop_reason = ""
    config.day_start_equity_krw = current_equity_krw
    config.day_start_date = now.strftime("%Y-%m-%d")
    save_config(config)
    return config


def stop_trading(config: LiveTradingConfig, reason: str = "사용자 수동 정지") -> LiveTradingConfig:
    """Stop 버튼 처리(또는 일일손실한도 자동 트리거). 신규 주문만 멈추고
    기존 포지션은 건드리지 않는다 — 실제 청산 로직은 여기 없음(의도적)."""
    config.running = False
    config.stopped_at = datetime.now(timezone.utc).isoformat()
    config.stop_reason = reason
    save_config(config)
    return config


def check_daily_loss_limit(config: LiveTradingConfig, current_equity_krw: float) -> tuple[bool, float]:
    """오늘 하루 손실이 한도를 넘었는지 확인. (한도초과여부, 현재손실액) 반환.
    daily_loss_limit_krw가 0이면 체크 비활성화(항상 False).
    날짜가 바뀌었는데 day_start_date가 갱신 안 됐으면(예: 자정 넘어 계속 실행 중)
    그날 기준으로 새로 잡아야 하므로, 호출하는 쪽(live_trading.py)이 매 사이클
    오늘 날짜와 day_start_date를 비교해서 다르면 day_start_equity_krw를
    current_equity_krw로 리셋하는 로직을 가져야 한다(이 함수는 비교만 함)."""
    if config.daily_loss_limit_krw <= 0:
        return False, 0.0
    loss = config.day_start_equity_krw - current_equity_krw
    return loss >= config.daily_loss_limit_krw, loss


if __name__ == "__main__":
    # 자체 검증: 저장 -> 로드 -> 허용코인 필터링 -> start/stop 로직
    # 실제 live_trading_config.json을 건드리지 않도록 CONFIG_PATH를 임시 경로로 교체.
    import sys
    import tempfile

    tmp_dir = tempfile.mkdtemp()
    sys.modules[__name__].CONFIG_PATH = Path(tmp_dir) / "live_trading_config_test.json"

    cfg = LiveTradingConfig(
        access_key="abcd1234efgh5678",
        secret_key="supersecret",
        max_capital_krw=1_000_000,
        allowed_coins=compute_allowed_coins(
            requested_coins=["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA"],
            currently_held_coins={"BTC", "ETH"},  # 이미 BTC/ETH 보유 중이라 가정
        ),
        daily_loss_limit_krw=50_000,
    )
    print("허용 코인(BTC/ETH 보유 중이라 제외돼야 함):", cfg.allowed_coins)
    assert "BTC" not in cfg.allowed_coins and "ETH" not in cfg.allowed_coins
    assert set(cfg.allowed_coins) == {"XRP", "SOL", "DOGE", "ADA"}

    public = cfg.to_public_dict()
    print("공개용 dict (secret_key 없어야 함):", public)
    assert "secret_key" not in public
    assert "access_key" not in public
    assert public["access_key_masked"] == "abcd********5678"

    cfg2 = start_trading(cfg, current_equity_krw=1_000_000)
    print("시작 후:", cfg2.running, cfg2.started_at, cfg2.day_start_equity_krw)
    assert cfg2.running is True

    exceeded, loss = check_daily_loss_limit(cfg2, current_equity_krw=940_000)
    print(f"6만원 손실 시 한도(5만원) 초과 여부: {exceeded}, 손실액: {loss}")
    assert exceeded is True
    assert loss == 60_000

    exceeded2, loss2 = check_daily_loss_limit(cfg2, current_equity_krw=980_000)
    print(f"2만원 손실 시 한도(5만원) 초과 여부: {exceeded2}, 손실액: {loss2}")
    assert exceeded2 is False

    cfg3 = stop_trading(cfg2, reason="일일 손실 한도 도달")
    print("정지 후:", cfg3.running, cfg3.stop_reason)
    assert cfg3.running is False

    print("\n모든 자체 검증 통과")
