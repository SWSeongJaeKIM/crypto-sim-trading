"""
바이낸스 USDT-M 선물 자동매매 루프 — lstm_predictor 전략, 실제 주문.

live_trading.py(업비트)와 완전히 분리된 독립 프로세스로 돈다. 업비트 루프와
동시에 실행해도 서로 다른 설정/상태/로그/체결이력 파일을 쓰므로 섞이지 않는다.

=== 신호 -> 포지션 매핑 (롱/숏 모두 가능, 업비트와 가장 다른 부분) ===
lstm_predictor는 BUY/SELL/HOLD 세 가지 신호만 낸다. 이 신호를 선물 포지션에
다음과 같이 매핑한다:
  - BUY 신호: 숏 포지션이 열려있으면 먼저 청산하고, 포지션이 없으면 롱 진입.
              이미 롱이면 아무것도 안 함(추가 매수 안 함 — 한도 관리를 단순하게 유지).
  - SELL 신호: 롱 포지션이 열려있으면 먼저 청산하고, 포지션이 없으면 숏 진입.
              이미 숏이면 아무것도 안 함.
  - HOLD: 아무것도 안 함.
이렇게 하면 코인당 항상 포지션이 하나(없음/롱/숏 중 하나)만 존재해서, "지금 이
코인 포지션이 얼마나 쌓여있는지" 추적이 단순해지고 한도 계산도 명확해진다.

=== 안전장치 (모두 필수, 하나라도 빠지면 안 됨) ===
1. 레버리지는 거래소 설정(binance_trading_config.MAX_LEVERAGE=2)을 절대 넘지
   않는다 — Start 시점에 거래소 API로 레버리지를 설정할 때도 설정 쪽에서 이미
   강제된 effective_leverage(1~2)만 전달한다(이중 방어).
2. 허용 코인(allowed_coins) 밖의 심볼은 절대 주문하지 않는다. 이미 포지션이
   열려있던 심볼은 binance_trading_config.compute_allowed_coins()가 설정 저장
   시점에 이미 걸러내지만, 여기서도 한 번 더 확인한다(이중 방어).
3. 가용 금액 한도(max_capital_usdt)를 증거금 기준으로 절대 넘지 않는다.
4. 일일 손실 한도 도달 시 자동 정지 — 신규 진입만 멈추고, 이미 보유한 포지션은
   건드리지 않는다(청산하지 않음) — 단, 아래 5번 자동 손절은 별개로 계속 작동.
5. 포지션별 자동 손절 필수(stop_loss_pct) — 증거금 대비 손실률이 이 비율을
   넘으면 running 상태와 무관하게 해당 포지션을 즉시 청산한다. 레버리지가 있는
   선물은 변동성이 커서, 일일 한도만으로는 개별 포지션이 청산가까지 가는 걸
   막을 수 없다 — 그래서 이 안전장치는 Stop 여부와 무관하게 항상 동작해야 한다.
6. 출금 API는 호출하지 않는다 — binance_client.py 자체에 그 기능이 없다
   (애초에 선물 API에는 출금 엔드포인트 자체가 없음).
7. 매 사이클마다 설정 파일을 다시 읽는다 — 실행 중 Stop/한도변경이 다음
   사이클부터 즉시 반영된다.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import binance_client
import binance_trading_config as btc
import data_fetcher
import lstm_model

LOG_PATH = Path(__file__).parent / "binance_trading.log"
STATE_PATH = Path(__file__).parent / "binance_trading_state.json"  # 실행 중 상태(코인별 투입 증거금) 저장
TRADE_HISTORY_PATH = Path(__file__).parent / "binance_trade_history.json"  # 그래프 마커용 체결 기록
TRADE_HISTORY_MAX = 500

CYCLE_INTERVAL_SEC = 60  # 업비트 루프와 동일하게 1분마다

# live_trading.py와 동일한 과매매 방지 장치: 1분봉 확률이 임계값 근처에서
# 흔들려 롱<->숏이 매분 뒤집히는 걸 막기 위해, "반대 신호로 인한 반전 청산"은
# 연속 CONFIRM_STREAK회 동일 신호가 나와야만 실행한다. 단, 자동 손절(STOP_LOSS)은
# 안전장치이므로 이 확인 절차와 무관하게 항상 즉시 실행된다(run_cycle의 1단계).
CONFIRM_STREAK = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.handlers.RotatingFileHandler(
            LOG_PATH, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        ),
    ],
)
log = logging.getLogger(__name__)


def _load_state() -> dict:
    """이 루프가 코인별로 투입한 증거금(USDT)과 포지션 방향을 추적.
    거래소 포지션 조회만으로는 "이 루프가 연 건지, 사용자가 직접 연 건지"
    구분이 안 되므로, live_trading.py와 동일한 이유로 별도 상태 파일이 필요하다."""
    if not STATE_PATH.exists():
        return {"margin_usdt_by_coin": {}, "side_by_coin": {}, "total_margin_usdt": 0.0}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"margin_usdt_by_coin": {}, "side_by_coin": {}, "total_margin_usdt": 0.0}


def _save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_trade_history(coin: str, side: str, action: str, price: float, margin_usdt: float, confidence: float) -> None:
    """side: 'LONG'|'SHORT', action: 'OPEN'|'CLOSE'|'STOP_LOSS'."""
    try:
        if TRADE_HISTORY_PATH.exists():
            history = json.loads(TRADE_HISTORY_PATH.read_text(encoding="utf-8"))
        else:
            history = []
    except (json.JSONDecodeError, OSError):
        history = []

    history.append({
        "ts": datetime.now(timezone.utc).isoformat(),
        "coin": coin,
        "side": side,
        "action": action,
        "price": price,
        "margin_usdt": margin_usdt,
        "confidence": confidence,
    })
    history = history[-TRADE_HISTORY_MAX:]
    TRADE_HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _position_pnl_pct(entry_price: float, mark_price: float, side: str, leverage: int) -> float:
    """증거금 대비 손익률(%). 레버리지가 걸려있으므로 가격 변동률에 레버리지를
    곱해야 "증거금 대비" 손익률이 된다. 롱은 가격 상승이 이익, 숏은 하락이 이익."""
    if entry_price <= 0:
        return 0.0
    price_change_pct = (mark_price - entry_price) / entry_price * 100
    if side == "SHORT":
        price_change_pct = -price_change_pct
    return price_change_pct * leverage


def run_cycle(client: binance_client.BinanceClient, config: btc.BinanceTradingConfig, state: dict) -> dict:
    """한 사이클: 1) 보유 포지션 자동 손절 체크(running 여부 무관, 항상 실행)
    2) 일일 손실 한도 체크 3) 허용 코인마다 lstm_predictor 신호로 진입/청산."""
    executed = []
    margin_by_coin = state.setdefault("margin_usdt_by_coin", {})
    side_by_coin = state.setdefault("side_by_coin", {})
    # 코인별 "연속 반대 신호 횟수" 카운터 — CONFIRM_STREAK 설명 참고
    reverse_streak_by_coin = state.setdefault("reverse_streak_by_coin", {})

    positions = client.get_positions()  # {symbol: {...}}

    # --- 1. 자동 손절: running=False(Stop 상태)여도 이미 열린 포지션은 계속
    #    감시해서 손절 라인에 닿으면 청산한다. 레버리지 포지션을 방치하면
    #    청산가까지 갈 수 있어, 이 체크는 아래 running 체크보다 먼저 돈다. ---
    if config.stop_loss_pct > 0:
        for coin in list(margin_by_coin.keys()):
            if margin_by_coin.get(coin, 0) <= 0:
                continue
            symbol = binance_client.to_symbol(coin)
            pos = positions.get(symbol)
            if not pos:
                continue  # 이미 청산됐거나 포지션 없음
            side = side_by_coin.get(coin)
            leverage = config.effective_leverage
            pnl_pct = _position_pnl_pct(pos["entry_price"], pos["mark_price"], side, leverage)
            if pnl_pct <= -config.stop_loss_pct:
                log.warning(f"[{coin}] 자동 손절 라인 도달(증거금 대비 {pnl_pct:.1f}%, 기준 -{config.stop_loss_pct}%) — 즉시 청산")
                _close_position(client, state, coin, symbol, side, abs(pos["amt"]), pos["mark_price"], reason="STOP_LOSS")
                executed.append({"coin": coin, "side": side, "action": "STOP_LOSS", "qty": abs(pos["amt"])})

    # --- 날짜 변경 시 일일 손익 기준점 리셋 ---
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if config.day_start_date != today:
        equity_now = _estimate_total_equity(client, state)
        config.day_start_equity_usdt = equity_now
        config.day_start_date = today
        btc.save_config(config)
        log.info(f"날짜 변경 감지 — 일일 손익 기준점 리셋: {equity_now:,.2f} USDT")

    # --- 2. 일일 손실 한도 체크 (여기서 걸리면 신규 진입은 안 하되, 이미 연
    #    포지션은 유지 — 자동 손절은 이 체크와 무관하게 위에서 이미 처리됨) ---
    equity_now = _estimate_total_equity(client, state)
    exceeded, loss = btc.check_daily_loss_limit(config, equity_now)
    if exceeded:
        log.warning(f"일일 손실 한도 도달 ({loss:,.2f} USDT 손실) — 자동 정지, 신규 진입 중단")
        btc.stop_trading(config, reason=f"일일 손실 한도 도달 ({loss:,.2f} USDT 손실)")
        return executed

    if not config.running:
        return executed  # Stop 상태 — 신규 진입 없음(자동 손절은 이미 위에서 처리됨)

    if not config.allowed_coins:
        log.info("허용 코인이 설정되지 않아 이번 사이클은 신규 진입 없음")
        return executed

    candles = data_fetcher.fetch_all_latest_candles(count=max(lstm_model.SEQ_LEN + 5, 200))

    for coin in config.allowed_coins:
        symbol = binance_client.to_symbol(coin)

        # 이중 방어: compute_allowed_coins()가 저장 시점에 이미 걸렀지만,
        # 혹시 그 사이 사용자가 직접 포지션을 열었을 수 있으니 매 사이클 재확인.
        pos = positions.get(symbol)
        this_loop_opened = margin_by_coin.get(coin, 0) > 0
        if pos and not this_loop_opened:
            log.warning(f"[{coin}] 허용 목록에 있지만 이미 포지션 보유 중(이 루프가 연 게 아님) — "
                        f"기존 포지션 보호를 위해 이번 사이클 거래 건너뜀")
            continue

        df = candles.get(coin)
        if df is None or df.empty:
            log.warning(f"[{coin}] 캔들 수집 실패 — 이번 사이클 건너뜀")
            continue

        strat = lstm_model.LSTMStrategy(coin=coin)
        if len(df) < strat.min_bars():
            log.info(f"[{coin}] 캔들 부족(len={len(df)}) — 신호 계산 스킵")
            continue

        try:
            signal, confidence = strat.signal_with_confidence(df)
        except Exception:
            log.exception(f"[{coin}] 신호 계산 중 에러 — 이번 사이클 건너뜀")
            continue

        if signal == "HOLD":
            # HOLD는 방향이 불확실하다는 뜻 — 반대신호 연속 카운터 리셋
            reverse_streak_by_coin[coin] = 0
            continue

        current_side = side_by_coin.get(coin)  # None | "LONG" | "SHORT"
        price_now = float(df["close"].iloc[-1])

        if signal == "BUY":
            if current_side == "SHORT":
                # 과매매 방지: 반대 신호 1회로 바로 청산하지 않고, 연속
                # CONFIRM_STREAK회 동일하게 나와야만 반전을 확정한다.
                streak = reverse_streak_by_coin.get(coin, 0) + 1
                reverse_streak_by_coin[coin] = streak
                _save_state(state)
                if streak < CONFIRM_STREAK:
                    log.info(f"[{coin}] BUY(반전) 신호 감지(연속 {streak}/{CONFIRM_STREAK}회) — "
                             f"확정 전까지 청산 보류(확신도 {confidence:.2f})")
                    continue
                qty = abs(pos["amt"]) if pos else 0
                if qty > 0:
                    _close_position(client, state, coin, symbol, "SHORT", qty, price_now, reason="SIGNAL_REVERSE")
                    reverse_streak_by_coin[coin] = 0
                    _save_state(state)
                    executed.append({"coin": coin, "side": "SHORT", "action": "CLOSE", "qty": qty, "confidence": confidence})
            elif current_side is None:
                reverse_streak_by_coin[coin] = 0  # 포지션 없을 땐 반전 개념 자체가 없음
                _open_position(client, config, state, coin, symbol, "LONG", price_now, confidence)
                executed.append({"coin": coin, "side": "LONG", "action": "OPEN", "confidence": confidence})
            else:
                # current_side == "LONG"이면 이미 롱이니 아무것도 안 함(추가 매수 없음) —
                # 같은 방향 신호이므로 반대신호 카운터도 리셋.
                reverse_streak_by_coin[coin] = 0

        elif signal == "SELL":
            if current_side == "LONG":
                streak = reverse_streak_by_coin.get(coin, 0) + 1
                reverse_streak_by_coin[coin] = streak
                _save_state(state)
                if streak < CONFIRM_STREAK:
                    log.info(f"[{coin}] SELL(반전) 신호 감지(연속 {streak}/{CONFIRM_STREAK}회) — "
                             f"확정 전까지 청산 보류(확신도 {confidence:.2f})")
                    continue
                qty = abs(pos["amt"]) if pos else 0
                if qty > 0:
                    _close_position(client, state, coin, symbol, "LONG", qty, price_now, reason="SIGNAL_REVERSE")
                    reverse_streak_by_coin[coin] = 0
                    _save_state(state)
                    executed.append({"coin": coin, "side": "LONG", "action": "CLOSE", "qty": qty, "confidence": confidence})
            elif current_side is None:
                reverse_streak_by_coin[coin] = 0
                _open_position(client, config, state, coin, symbol, "SHORT", price_now, confidence)
                executed.append({"coin": coin, "side": "SHORT", "action": "OPEN", "confidence": confidence})
            else:
                # current_side == "SHORT"이면 이미 숏이니 아무것도 안 함
                reverse_streak_by_coin[coin] = 0

    return executed


def _open_position(client: binance_client.BinanceClient, config: btc.BinanceTradingConfig, state: dict,
                    coin: str, symbol: str, side: str, price_now: float, confidence: float) -> None:
    """롱/숏 진입 공통 로직. 한도 체크 -> 레버리지 설정 -> 수량 계산 -> 시장가 주문."""
    margin_by_coin = state.setdefault("margin_usdt_by_coin", {})
    side_by_coin = state.setdefault("side_by_coin", {})

    total_margin = sum(margin_by_coin.values())
    remaining_capital = config.max_capital_usdt - total_margin
    if remaining_capital < 5:  # 바이낸스 최소 명목가치(통상 ~5 USDT) 미만이면 진입 불가
        log.info(f"[{coin}] {side} 신호지만 가용 한도 소진(잔여 {remaining_capital:.2f} USDT) — 건너뜀")
        return

    bet_fraction = 0.2 + confidence * 0.3  # 20%~50%, 업비트 루프와 동일한 베팅 비율 공식
    margin_usdt = min(remaining_capital, config.max_capital_usdt * bet_fraction)
    margin_usdt = max(margin_usdt, 5.0)
    margin_usdt = min(margin_usdt, remaining_capital)

    leverage = config.effective_leverage  # 1~MAX_LEVERAGE(2)로 이미 강제됨
    notional = margin_usdt * leverage     # 증거금 x 레버리지 = 실제 포지션 명목가치
    raw_qty = notional / price_now

    try:
        client.set_leverage(symbol, leverage)
        qty = client.round_quantity(symbol, raw_qty)
        if qty <= 0:
            log.info(f"[{coin}] 반올림 후 수량이 0 — 진입 건너뜀(증거금이 최소 단위보다 작음)")
            return

        if side == "LONG":
            order = client.market_long_open(symbol, qty)
        else:
            order = client.market_short_open(symbol, qty)

        margin_by_coin[coin] = margin_by_coin.get(coin, 0) + margin_usdt
        side_by_coin[coin] = side
        state["total_margin_usdt"] = sum(margin_by_coin.values())
        _save_state(state)
        _append_trade_history(coin, side, "OPEN", price_now, margin_usdt, confidence)
        log.info(f"[{coin}] {side} 진입: 증거금 {margin_usdt:.2f} USDT x {leverage}배 "
                 f"= 명목 {notional:.2f} USDT, 수량 {qty} (확신도 {confidence:.2f})")
    except binance_client.BinanceAPIError:
        log.exception(f"[{coin}] {side} 진입 주문 실패")


def _close_position(client: binance_client.BinanceClient, state: dict, coin: str, symbol: str,
                     side: str, qty: float, price_now: float, reason: str) -> None:
    """롱/숏 청산 공통 로직. 상태 파일에서 해당 코인의 증거금/방향 기록을 비운다."""
    margin_by_coin = state.setdefault("margin_usdt_by_coin", {})
    side_by_coin = state.setdefault("side_by_coin", {})
    margin_usdt = margin_by_coin.get(coin, 0)

    try:
        if side == "LONG":
            client.market_long_close(symbol, qty)
        else:
            client.market_short_close(symbol, qty)

        margin_by_coin[coin] = 0.0
        side_by_coin.pop(coin, None)
        state["total_margin_usdt"] = sum(margin_by_coin.values())
        _save_state(state)
        _append_trade_history(coin, side, reason if reason == "STOP_LOSS" else "CLOSE", price_now, margin_usdt, 0.0)
        log.info(f"[{coin}] {side} 청산({reason}): 수량 {qty}")
    except binance_client.BinanceAPIError:
        log.exception(f"[{coin}] {side} 청산 주문 실패 — 포지션이 그대로 남아있을 수 있음, 다음 사이클에 재시도됨")


def _estimate_total_equity(client: binance_client.BinanceClient, state: dict) -> float:
    """이 루프가 투입한 코인들의 현재 평가액(증거금 + 미실현손익) 합.
    live_trading.py의 _estimate_total_equity와 동일한 설계: 안 쓴 현금은
    손익이 발생할 수 없으므로 제외한다."""
    margin_by_coin = state.get("margin_usdt_by_coin", {})
    side_by_coin = state.get("side_by_coin", {})
    positions = client.get_positions()
    total = 0.0
    for coin, margin in margin_by_coin.items():
        if margin <= 0:
            continue
        symbol = binance_client.to_symbol(coin)
        pos = positions.get(symbol)
        if not pos:
            total += margin  # 이미 청산됐는데 기록이 안 지워진 경우 최소한 증거금으로 근사
            continue
        side = side_by_coin.get(coin, "LONG")
        leverage = pos["leverage"] or 1
        pnl_pct = _position_pnl_pct(pos["entry_price"], pos["mark_price"], side, leverage)
        total += margin * (1 + pnl_pct / 100)
    return total


def main() -> None:
    log.info("=== 바이낸스 실거래 루프 시작 ===")
    config = btc.load_config()

    if not config.has_credentials:
        log.error("바이낸스 API 키가 설정되지 않음 — 실거래 루프를 시작할 수 없음")
        return

    client = binance_client.BinanceClient(binance_client.BinanceCredentials(config.api_key, config.api_secret))
    state = _load_state()

    try:
        usdt = client.get_usdt_balance()
        log.info(f"바이낸스 연결 확인 — USDT 가용잔고: {usdt:,.2f}")
    except binance_client.BinanceAPIError:
        log.exception("바이낸스 API 연결 실패 — 키 또는 권한을 확인하세요")
        return

    while True:
        config = btc.load_config()  # 매 사이클 설정 재로딩

        cycle_start = time.monotonic()
        try:
            orders = run_cycle(client, config, state)
            if orders:
                log.info(f"이번 사이클 실행된 주문: {len(orders)}건")
        except Exception:
            log.exception("사이클 실행 중 예상치 못한 에러 — 다음 사이클에 재시도")

        # running=False라도 자동 손절 감시를 위해 루프 자체는 계속 돈다.
        # 다만 사용자가 완전히 정지하고 싶을 수 있으니, Stop 후 보유 포지션이
        # 전혀 없는 상태라면 루프를 종료해 리소스를 아낀다.
        if not config.running:
            state = _load_state()
            if not any(v > 0 for v in state.get("margin_usdt_by_coin", {}).values()):
                log.info("설정상 running=False이고 남은 포지션도 없음 — 루프 종료")
                break

        elapsed = time.monotonic() - cycle_start
        time.sleep(max(0.0, CYCLE_INTERVAL_SEC - elapsed))


if __name__ == "__main__":
    main()
