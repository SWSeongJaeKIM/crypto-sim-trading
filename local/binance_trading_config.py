"""
바이낸스 USDT-M 선물 실거래 설정 저장/조회.

live_trading_config.py(업비트)와 완전히 동일한 패턴이지만 별도 파일
(binance_trading_config.json)에 저장한다 — 업비트와 바이낸스를 동시에
돌릴 수 있어야 하므로, 설정/상태/로그가 서로 전혀 섞이지 않아야 한다.

업비트와 다른 점:
- 통화 단위가 KRW가 아니라 USDT (max_capital_usdt)
- 레버리지(leverage) 필드 추가 — 요구사항상 최대 2배로 강제 상한
- 롱/숏 모두 가능하므로 "이미 보유 중인 코인 제외" 개념이 업비트와 다르게
  적용된다: 업비트는 현물이라 "보유"가 곧 "포지션"이지만, 선물은 사용자가
  이미 열어둔 포지션(롱이든 숏이든)이 있으면 그 심볼을 건들지 않는다.
- 자동 손절 퍼센트(stop_loss_pct) 필수 — 청산가보다 훨씬 앞선 지점에서
  봉이 스스로 포지션을 청산하게 만드는 안전장치. 레버리지가 있는 이상
  이 값 없이는 운영하지 않는다(기본값 0이면 Start 자체를 막는다).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "binance_trading_config.json"

# 업비트 실거래와 동일한 6개 코인 — lstm_model이 이 코인들로 학습되어 있어
# 재사용 가능하다는 것이 사용자 결정 사항.
ALL_COINS = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA"]

MAX_LEVERAGE = 2  # 요구사항: "레버리지 2배까지만 가능" — 이 상한을 코드 레벨에서 강제한다.


def ensure_gitignored() -> None:
    """binance_trading_config.json(API 키 포함)이 .gitignore에 없으면 추가한다."""
    gitignore_path = Path(__file__).parent.parent / ".gitignore"
    entry = "local/binance_trading_config.json"
    existing = gitignore_path.read_text(encoding="utf-8") if gitignore_path.exists() else ""
    if entry not in existing:
        with gitignore_path.open("a", encoding="utf-8") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write(f"{entry}\n")


@dataclass
class BinanceTradingConfig:
    api_key: str = ""
    api_secret: str = ""
    max_capital_usdt: float = 0.0          # 자동매매가 증거금으로 굴릴 수 있는 최대 금액(USDT)
    leverage: int = 1                       # 1~MAX_LEVERAGE. 기본 1배(사실상 레버리지 없음)로 보수적 시작
    allowed_coins: list[str] = field(default_factory=list)  # 거래 허용 코인(예: ["BTC","ETH"])
    daily_loss_limit_usdt: float = 0.0      # 이 금액 이상 하루 손실나면 자동 정지(0이면 비활성화)
    stop_loss_pct: float = 0.0              # 포지션당 자동 손절 기준(증거금 대비 %). 0이면 Start 자체를 막는다(필수값).
    running: bool = False
    started_at: str | None = None
    stopped_at: str | None = None
    stop_reason: str = ""
    day_start_equity_usdt: float = 0.0
    day_start_date: str = ""

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key and self.api_secret)

    @property
    def effective_leverage(self) -> int:
        """항상 1~MAX_LEVERAGE 범위로 강제 — 설정 파일이 손상되거나 과거 값이
        남아있어도 절대 상한을 넘는 레버리지로 주문이 나가지 않게 하는 마지막 방어선."""
        return max(1, min(self.leverage, MAX_LEVERAGE))

    def to_public_dict(self) -> dict:
        """대시보드에 보낼 때는 api_secret을 절대 노출하지 않는다."""
        d = asdict(self)
        d.pop("api_secret", None)
        if d.get("api_key"):
            ak = d["api_key"]
            d["api_key_masked"] = ak[:4] + "*" * max(0, len(ak) - 8) + ak[-4:] if len(ak) > 8 else "*" * len(ak)
        d.pop("api_key", None)
        d["leverage"] = self.effective_leverage
        d["max_leverage"] = MAX_LEVERAGE
        return d


def load_config() -> BinanceTradingConfig:
    if not CONFIG_PATH.exists():
        return BinanceTradingConfig()
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        known_fields = {f for f in BinanceTradingConfig.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return BinanceTradingConfig(**filtered)
    except (json.JSONDecodeError, OSError, TypeError):
        return BinanceTradingConfig()


def save_config(config: BinanceTradingConfig) -> None:
    ensure_gitignored()
    # 저장 시점에도 레버리지 상한을 강제 — 공격적으로든 실수로든 상한 밖 값이
    # 파일에 영구히 남는 일 자체를 막는다.
    config.leverage = config.effective_leverage
    CONFIG_PATH.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")


def compute_allowed_coins(requested_coins: list[str], currently_open_positions: set[str]) -> list[str]:
    """사용자가 요청한 허용 코인 목록에서, 이미 포지션이 열려 있는(롱이든 숏이든)
    심볼은 강제로 제외한다. 업비트의 "이미 보유 중인 코인 제외"와 동일한 원칙을
    선물 포지션에 맞게 적용한 것."""
    return [c for c in requested_coins if c not in currently_open_positions]


def start_trading(config: BinanceTradingConfig, current_equity_usdt: float) -> BinanceTradingConfig:
    now = datetime.now(timezone.utc)
    config.running = True
    config.started_at = now.isoformat()
    config.stopped_at = None
    config.stop_reason = ""
    config.day_start_equity_usdt = current_equity_usdt
    config.day_start_date = now.strftime("%Y-%m-%d")
    save_config(config)
    return config


def stop_trading(config: BinanceTradingConfig, reason: str = "사용자 수동 정지") -> BinanceTradingConfig:
    """Stop 버튼 처리(또는 일일손실한도/자동손절 트리거). 신규 진입만 멈추고
    기존 포지션은 건드리지 않는다 — 단, 개별 포지션의 자동 손절(stop_loss_pct)은
    이 running 플래그와 별개로 항상 동작한다(run_cycle에서 처리)."""
    config.running = False
    config.stopped_at = datetime.now(timezone.utc).isoformat()
    config.stop_reason = reason
    save_config(config)
    return config


def check_daily_loss_limit(config: BinanceTradingConfig, current_equity_usdt: float) -> tuple[bool, float]:
    if config.daily_loss_limit_usdt <= 0:
        return False, 0.0
    loss = config.day_start_equity_usdt - current_equity_usdt
    return loss >= config.daily_loss_limit_usdt, loss


if __name__ == "__main__":
    import sys
    import tempfile

    tmp_dir = tempfile.mkdtemp()
    sys.modules[__name__].CONFIG_PATH = Path(tmp_dir) / "binance_trading_config_test.json"

    # 레버리지 상한 강제 검증 — 3배를 요청해도 2배로 깎여야 한다
    cfg = BinanceTradingConfig(
        api_key="abcd1234efgh5678",
        api_secret="supersecret",
        max_capital_usdt=1000.0,
        leverage=3,  # 요구사항 상한(2배)을 초과 요청
        allowed_coins=compute_allowed_coins(
            requested_coins=["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA"],
            currently_open_positions={"BTC"},  # 이미 BTC 포지션 보유 중이라 가정
        ),
        daily_loss_limit_usdt=50.0,
        stop_loss_pct=10.0,
    )
    print("레버리지 상한 강제(3배 요청 -> 2배로 깎여야 함):", cfg.effective_leverage)
    assert cfg.effective_leverage == 2

    print("허용 코인(BTC는 이미 포지션 있어 제외돼야 함):", cfg.allowed_coins)
    assert "BTC" not in cfg.allowed_coins
    assert set(cfg.allowed_coins) == {"ETH", "XRP", "SOL", "DOGE", "ADA"}

    save_config(cfg)
    assert cfg.leverage == 2  # save_config도 저장 시점에 강제해야 함

    public = cfg.to_public_dict()
    print("공개용 dict (api_secret 없어야 함):", public)
    assert "api_secret" not in public
    assert "api_key" not in public
    assert public["api_key_masked"] == "abcd********5678"
    assert public["leverage"] == 2
    assert public["max_leverage"] == 2

    cfg2 = start_trading(cfg, current_equity_usdt=1000.0)
    assert cfg2.running is True

    exceeded, loss = check_daily_loss_limit(cfg2, current_equity_usdt=940.0)
    print(f"60 USDT 손실 시 한도(50 USDT) 초과 여부: {exceeded}, 손실액: {loss}")
    assert exceeded is True
    assert loss == 60.0

    cfg3 = stop_trading(cfg2, reason="테스트 정지")
    assert cfg3.running is False

    # 로드 검증
    loaded = load_config()
    assert loaded.max_capital_usdt == 1000.0
    assert loaded.effective_leverage == 2

    print("\n모든 자체 검증 통과")
