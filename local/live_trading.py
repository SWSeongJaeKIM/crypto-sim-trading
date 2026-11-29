"""
실거래 자동매매 루프 — lstm_predictor 전략, 업비트 실제 주문.

main_loop.py(모의투자)와 완전히 분리된 독립 프로세스로 돈다. 대시보드의
Start 버튼이 이 파일을 서브프로세스로 띄우고, Stop 버튼이 그 프로세스에
정지 신호를 보낸다 (live_trading_control.json의 "should_run" 플래그를
보고 루프 스스로 멈춘다 — 프로세스 강제 kill에 의존하지 않아, 주문 도중
강제 종료로 상태가 꼬이는 걸 피한다).

=== 안전장치 (모두 필수, 하나라도 빠지면 안 됨) ===
1. 레버리지 없음, 숏 없음 — 모의투자의 3배 레버리지/숏 포지션은 여기 없다.
   실거래는 현물 매수/매도만 한다 (업비트 KRW마켓 자체가 현물이기도 함).
2. 허용 코인(allowed_coins) 밖의 코인은 절대 주문하지 않는다. 이미 보유
   중이던 코인은 live_trading_config.compute_allowed_coins()가 설정 저장
   시점에 이미 걸러내지만, 여기서도 한 번 더 확인한다(이중 방어).
3. 가용 금액 한도(max_capital_krw)를 절대 넘지 않는다 — 이번 매수에 쓸
   금액은 "한도 - 현재 이 루프가 투입한 금액"을 넘을 수 없다.
4. 일일 손실 한도 도달 시 자동 정지 — 신규 매수만 멈추고(should_run=False),
   이미 보유한 포지션은 건드리지 않는다(청산하지 않음).
5. 출금 API는 호출하지 않는다 — upbit_client.py 자체에 그 기능이 없다.
6. 매 사이클마다 설정 파일을 다시 읽는다 — 실행 중 사용자가 Stop을 누르거나
   한도를 바꾸면 다음 사이클부터 즉시 반영된다.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import data_fetcher
import lstm_model
import live_trading_config as ltc
import upbit_client

LOG_PATH = Path(__file__).parent / "live_trading.log"
STATE_PATH = Path(__file__).parent / "live_trading_state.json"  # 실행 중 상태(보유 내역/투입금액) 저장
TRADE_HISTORY_PATH = Path(__file__).parent / "live_trade_history.json"  # 그래프에 매수/매도 마커를 찍기 위한 체결 기록
TRADE_HISTORY_MAX = 500  # 코인당이 아니라 전체 기준 최근 N건만 보관 (무한정 커지는 것 방지)

CYCLE_INTERVAL_SEC = 60  # main_loop.py와 동일하게 1분마다

# 1분봉 기준 lstm_predictor 확률이 임계값(0.60/0.40) 바로 근처에서 흔들리면
# 매분 BUY<->SELL이 반복돼 수수료만 깎아먹는 "과매매"가 발생한다. 이를 막기
# 위해, 보유 중인 포지션에 대해 반대 신호가 "연속 CONFIRM_STREAK회" 나와야만
# 실제로 매도(반전 확정)한다. 중간에 HOLD나 같은 방향 신호가 한 번이라도 끼면
# 카운터는 0으로 리셋된다 — 즉 1~2분짜리 일시적 신호 흔들림은 전부 무시되고,
# CONFIRM_STREAK분 연속으로 방향이 바뀐 경우만 "확실한 반대 신호"로 인정한다.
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
    """이 루프가 지금까지 실거래로 투입한 금액/보유 현황을 코인별로 추적.
    업비트 계좌 잔고(get_coin_balances)에는 '이 루프가 산 건지, 사용자가
    원래 갖고 있던 건지' 구분이 없으므로, 그 구분을 위해 별도 상태 파일로
    직접 관리한다 — 이게 없으면 "이미 보유 중이던 코인은 건들지 않는다"는
    원칙을 지킬 수 없다(거래소 잔고만 봐서는 매수 전/후를 구분 못 함)."""
    if not STATE_PATH.exists():
        return {"invested_krw_by_coin": {}, "total_invested_krw": 0.0}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"invested_krw_by_coin": {}, "total_invested_krw": 0.0}


def _save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_trade_history(coin: str, side: str, price: float, amount_krw: float, confidence: float) -> None:
    """체결된 주문 하나를 이력 파일에 추가. 대시보드가 가격 그래프 위에
    매수/매도 마커를 찍을 때 이 파일을 읽는다. 체결 시점의 시세(price)를
    같이 남겨야 나중에 그래프 좌표(시간, 가격)를 바로 찍을 수 있다."""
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
        "price": price,
        "amount_krw": amount_krw,
        "confidence": confidence,
    })
    history = history[-TRADE_HISTORY_MAX:]
    TRADE_HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def run_cycle(client: upbit_client.UpbitClient, config: ltc.LiveTradingConfig, state: dict) -> dict:
    """한 사이클: 허용 코인마다 lstm_predictor 신호 계산 -> 한도 내에서 시장가 주문.
    반환값은 이번 사이클에서 실행한 주문 목록(로그/대시보드 표시용)."""
    executed_orders = []

    # 날짜가 바뀌었으면 일일 손익 기준점을 오늘 자정 기준으로 리셋
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if config.day_start_date != today:
        equity_now = _estimate_total_equity(client, state)
        config.day_start_equity_krw = equity_now
        config.day_start_date = today
        ltc.save_config(config)
        log.info(f"날짜 변경 감지 — 일일 손익 기준점 리셋: {equity_now:,.0f}원")

    # 일일 손실 한도 체크 (여기서 걸리면 이번 사이클은 매수를 아예 안 하고 끝)
    equity_now = _estimate_total_equity(client, state)
    exceeded, loss = ltc.check_daily_loss_limit(config, equity_now)
    if exceeded:
        log.warning(f"일일 손실 한도 도달 ({loss:,.0f}원 손실) — 자동 정지, 신규 주문 중단")
        ltc.stop_trading(config, reason=f"일일 손실 한도 도달 ({loss:,.0f}원 손실)")
        return executed_orders

    if not config.allowed_coins:
        log.info("허용 코인이 설정되지 않아 이번 사이클은 아무 거래도 하지 않음")
        return executed_orders

    candles = data_fetcher.fetch_all_latest_candles(count=max(lstm_model.SEQ_LEN + 5, 200))
    invested_by_coin = state.setdefault("invested_krw_by_coin", {})
    # 코인별 "연속 반대 신호 횟수" 카운터 — CONFIRM_STREAK 설명 참고
    sell_streak_by_coin = state.setdefault("sell_streak_by_coin", {})

    for coin in config.allowed_coins:
        # 이중 방어: compute_allowed_coins()가 저장 시점에 이미 보유 코인을
        # 걸렀지만, 혹시 그 사이 사용자가 수동으로 그 코인을 샀을 수도 있으니
        # 매 사이클 실제 잔고를 다시 확인한다.
        coin_balances = client.get_coin_balances()
        already_held = coin_balances.get(coin, {}).get("balance", 0) > 0
        this_loop_bought = invested_by_coin.get(coin, 0) > 0
        if already_held and not this_loop_bought:
            log.warning(f"[{coin}] 허용 목록에 있지만 이미 보유 중(이 루프가 산 게 아님) — "
                        f"기존 보유 보호를 위해 이번 사이클 거래 건너뜀")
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
            # HOLD는 "방향이 불확실하다"는 뜻이므로, 반대신호 연속 카운터도
            # 여기서 리셋한다 — 중간에 HOLD가 한 번이라도 끼면 그 전까지 쌓인
            # 반대신호는 "연속"이 아니게 된다.
            sell_streak_by_coin[coin] = 0
            continue

        total_invested = sum(invested_by_coin.values())
        remaining_capital = config.max_capital_krw - total_invested

        if signal == "BUY":
            sell_streak_by_coin[coin] = 0  # 같은 방향(매수 쪽) 신호이므로 반대신호 카운터 리셋
            if remaining_capital < 5_000:  # 업비트 최소 주문금액(5천원) 미만이면 매수 불가
                log.info(f"[{coin}] BUY 신호지만 가용 한도 소진(잔여 {remaining_capital:,.0f}원) — 건너뜀")
                continue
            # 확신도 기반 베팅 비율: 확신도가 낮으면 가용 금액의 일부만,
            # 높으면 더 많이 — 단, 절대 remaining_capital을 넘지 않는다.
            bet_fraction = 0.2 + confidence * 0.3  # 20% ~ 50%
            buy_amount = min(remaining_capital, config.max_capital_krw * bet_fraction)
            buy_amount = max(buy_amount, 5_000)
            buy_amount = min(buy_amount, remaining_capital)

            try:
                order = client.market_buy(upbit_client.to_market_code(coin), buy_amount)
                invested_by_coin[coin] = invested_by_coin.get(coin, 0) + buy_amount
                state["total_invested_krw"] = sum(invested_by_coin.values())
                _save_state(state)
                executed_orders.append({"coin": coin, "side": "BUY", "amount_krw": buy_amount,
                                          "confidence": confidence, "order": order})
                # 그래프 마커용: 체결 시점 근사가는 이미 받아온 캔들의 마지막 종가를 쓴다
                # (실거래 시장가 주문은 체결가가 요청 즉시 확정되지 않을 수 있어, 별도
                # API 호출로 "정확한 체결가"를 다시 조회하는 대신 신호 계산에 쓴 가격을 그대로 씀)
                _append_trade_history(coin, "BUY", float(df["close"].iloc[-1]), buy_amount, confidence)
                log.info(f"[{coin}] 매수 체결 요청: {buy_amount:,.0f}원 (확신도 {confidence:.2f})")
            except upbit_client.UpbitAPIError:
                log.exception(f"[{coin}] 매수 주문 실패")

        elif signal == "SELL":
            bal = coin_balances.get(coin, {}).get("balance", 0)
            if bal <= 0 or not this_loop_bought:
                continue  # 이 루프가 산 적 없는 수량은 절대 매도하지 않음

            # 과매매 방지 핵심 로직: SELL 신호가 떴다고 바로 매도하지 않고,
            # "연속 CONFIRM_STREAK회" 동일하게 SELL이 나와야만 확정 매도한다.
            # 1분봉 확률값이 임계값 근처에서 한두 번 튀는 건 여기서 걸러진다.
            streak = sell_streak_by_coin.get(coin, 0) + 1
            sell_streak_by_coin[coin] = streak
            _save_state(state)
            if streak < CONFIRM_STREAK:
                log.info(f"[{coin}] SELL 신호 감지(연속 {streak}/{CONFIRM_STREAK}회) — "
                         f"확정 전까지 매도 보류(확신도 {confidence:.2f})")
                continue

            try:
                order = client.market_sell(upbit_client.to_market_code(coin), bal)
                sell_price = float(df["close"].iloc[-1])
                invested_by_coin[coin] = 0.0
                sell_streak_by_coin[coin] = 0  # 매도 체결했으니 카운터 리셋
                state["total_invested_krw"] = sum(invested_by_coin.values())
                _save_state(state)
                executed_orders.append({"coin": coin, "side": "SELL", "qty": bal,
                                          "confidence": confidence, "order": order})
                _append_trade_history(coin, "SELL", sell_price, bal * sell_price, confidence)
                log.info(f"[{coin}] 매도 체결 요청: 수량 {bal} (확신도 {confidence:.2f})")
            except upbit_client.UpbitAPIError:
                log.exception(f"[{coin}] 매도 주문 실패")

    return executed_orders


def _estimate_total_equity(client: upbit_client.UpbitClient, state: dict) -> float:
    """이 루프가 실제로 투입한 코인들의 현재 평가액 합. 아직 매수에 쓰지 않은
    가용 현금은 더하지 않는다 — 안 쓴 돈은 손익이 발생할 수 없으므로
    day_start_equity_krw와 비교하는 일일 손실 한도 계산에 넣을 필요가 없다
    (넣으면 오히려 한도 설정액이 바뀔 때마다 기준점이 흔들리게 된다)."""
    invested_by_coin = state.get("invested_krw_by_coin", {})
    coin_balances = client.get_coin_balances()
    coins_value = 0.0
    for coin, invested in invested_by_coin.items():
        if invested <= 0:
            continue
        bal = coin_balances.get(coin, {}).get("balance", 0)
        if bal <= 0:
            continue
        try:
            price = client.get_current_price(upbit_client.to_market_code(coin))
            coins_value += bal * price
        except upbit_client.UpbitAPIError:
            coins_value += invested  # 시세 조회 실패 시 최소한 투입원금으로 근사
    return coins_value


def main() -> None:
    log.info("=== 실거래 루프 시작 ===")
    config = ltc.load_config()

    if not config.has_credentials:
        log.error("업비트 API 키가 설정되지 않음 — 실거래 루프를 시작할 수 없음")
        return

    client = upbit_client.UpbitClient(upbit_client.UpbitCredentials(config.access_key, config.secret_key))
    state = _load_state()

    try:
        krw = client.get_krw_balance()
        log.info(f"업비트 연결 확인 — KRW 잔고: {krw:,.0f}원")
    except upbit_client.UpbitAPIError:
        log.exception("업비트 API 연결 실패 — 키 또는 권한을 확인하세요")
        return

    while True:
        config = ltc.load_config()  # 매 사이클 설정 재로딩 (Stop/한도변경 즉시 반영)
        if not config.running:
            log.info("설정상 running=False — 루프 종료")
            break

        cycle_start = time.monotonic()
        try:
            orders = run_cycle(client, config, state)
            if orders:
                log.info(f"이번 사이클 실행된 주문: {len(orders)}건")
        except Exception:
            log.exception("사이클 실행 중 예상치 못한 에러 — 다음 사이클에 재시도")

        elapsed = time.monotonic() - cycle_start
        time.sleep(max(0.0, CYCLE_INTERVAL_SEC - elapsed))


if __name__ == "__main__":
    main()
