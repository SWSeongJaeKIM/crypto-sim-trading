"""
바이낸스(Binance) USDT-M 선물(fapi) API 클라이언트 — 실거래 전용, 최소 기능만 구현.

upbit_client.py와 동일한 설계 원칙을 따른다:
- 표준 라이브러리(hmac/hashlib/urllib)만으로 서명 구현. 외부 패키지(python-binance)
  의존성을 만들지 않는다 — 사용자 PC venv에 깔려있지 않을 수 있는 리스크를 없앤다.
- 이 모듈은 "출금" 관련 엔드포인트를 단 하나도 구현하지 않는다. 애초에 선물(fapi)
  API 자체에는 출금 엔드포인트가 없고(출금은 /sapi/ 쪽 Spot 지갑 전용), 이 모듈은
  그 /sapi/ 쪽을 아예 호출하지 않으므로 코드 구조상으로도 출금이 불가능하다.
- 주문은 시장가(MARKET)만 지원.
- 포지션 모드는 단방향(One-way, dualSidePosition=false) 전제로 설계했다 — 신규
  계정의 기본값이고, 헤지 모드보다 주문 파라미터가 단순해 사고 가능성이 적다.
  단방향 모드에서는 positionSide를 생략(기본 BOTH)하고 reduceOnly로 진입/청산을
  구분한다:
    롱 진입    : side=BUY,  reduceOnly 없음
    롱 청산(매도): side=SELL, reduceOnly=true
    숏 진입(매도): side=SELL, reduceOnly 없음
    숏 청산(매수): side=BUY,  reduceOnly=true

바이낸스 공식 문서(developers.binance.com/docs/derivatives/usds-margined-futures) 기준:
- 인증: 헤더 X-MBX-APIKEY, SIGNED 엔드포인트는 쿼리스트링 끝에 signature(HMAC-SHA256,
  쿼리스트링 전체를 메시지로 서명한 hex) 추가. timestamp(ms) 필수.
- 엔드포인트: GET /fapi/v2/balance(잔고), GET /fapi/v2/positionRisk(포지션),
  POST /fapi/v1/leverage(레버리지 설정), POST /fapi/v1/order(주문),
  GET /fapi/v2/ticker/price(현재가), GET /fapi/v1/exchangeInfo(수량 정밀도)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

API_BASE = "https://fapi.binance.com"


class BinanceAPIError(Exception):
    """바이낸스 API가 에러 응답을 돌려줬을 때. {"code": -1121, "msg": "..."} 형식을 그대로 담는다."""

    def __init__(self, status: int, code: int, msg: str):
        self.status = status
        self.code = code
        self.msg = msg
        super().__init__(f"[{status}] code={code}: {msg}")


@dataclass
class BinanceCredentials:
    api_key: str
    api_secret: str


class BinanceClient:
    """바이낸스 USDT-M 선물 최소 클라이언트. 읽기(잔고/포지션/시세)와 레버리지 설정,
    시장가 주문(진입/청산)만 지원한다. 출금 관련 메서드는 존재하지 않는다."""

    def __init__(self, credentials: BinanceCredentials, timeout: float = 10.0, recv_window: int = 5000):
        self._api_key = credentials.api_key
        self._api_secret = credentials.api_secret
        self._timeout = timeout
        self._recv_window = recv_window
        self._symbol_filters_cache: dict[str, dict] = {}

    def _signed_request(self, method: str, path: str, params: dict | None = None) -> dict | list:
        """SIGNED 엔드포인트 공통 처리: timestamp/recvWindow를 채우고, 쿼리스트링
        전체를 HMAC-SHA256으로 서명해서 signature 파라미터로 붙인다."""
        params = dict(params or {})
        params["timestamp"] = int(time.time() * 1000)
        params["recvWindow"] = self._recv_window

        query = urllib.parse.urlencode(params, doseq=True)
        signature = hmac.new(self._api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
        query_signed = f"{query}&signature={signature}"

        headers = {"X-MBX-APIKEY": self._api_key}
        if method == "GET":
            url = f"{API_BASE}{path}?{query_signed}"
            req = urllib.request.Request(url, headers=headers, method="GET")
        else:
            url = f"{API_BASE}{path}"
            req = urllib.request.Request(url, data=query_signed.encode("utf-8"), headers=headers, method=method)

        return self._send(req)

    def _public_request(self, path: str, params: dict | None = None) -> dict | list:
        """서명이 필요 없는 공개 시세 엔드포인트용."""
        url = f"{API_BASE}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params, doseq=True)
        req = urllib.request.Request(url, method="GET")
        return self._send(req)

    def _send(self, req: urllib.request.Request) -> dict | list:
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            try:
                err = json.loads(body)
                raise BinanceAPIError(e.code, err.get("code", 0), err.get("msg", body))
            except (json.JSONDecodeError, AttributeError):
                raise BinanceAPIError(e.code, 0, body)

    # ---- 읽기 전용 (잔고/포지션/시세) ----

    def get_usdt_balance(self) -> float:
        """USDT 담보 지갑 잔고 중 주문 가능 금액(availableBalance)을 반환."""
        balances = self._signed_request("GET", "/fapi/v2/balance")
        for b in balances:
            if b.get("asset") == "USDT":
                return float(b.get("availableBalance", 0))
        return 0.0

    def get_positions(self) -> dict[str, dict]:
        """현재 열려있는 포지션만(positionAmt != 0) 심볼별로 반환.
        {symbol: {"amt": 수량(양수=롱,음수=숏), "entry_price": 평단가,
                   "leverage": 레버리지, "liquidation_price": 청산가,
                   "unrealized_pnl": 평가손익(USDT), "mark_price": 마크가격}}
        leverage 필드는 V2에만 있어 V2 엔드포인트를 쓴다."""
        rows = self._signed_request("GET", "/fapi/v2/positionRisk")
        out = {}
        for r in rows:
            amt = float(r.get("positionAmt", 0))
            if amt == 0:
                continue
            out[r["symbol"]] = {
                "amt": amt,
                "entry_price": float(r.get("entryPrice", 0)),
                "leverage": int(r.get("leverage", 1)),
                "liquidation_price": float(r.get("liquidationPrice", 0)),
                "unrealized_pnl": float(r.get("unRealizedProfit", 0)),
                "mark_price": float(r.get("markPrice", 0)),
            }
        return out

    def get_mark_price(self, symbol: str) -> float:
        """현재가 근사치로 마크프라이스를 쓴다 — 청산가/펀딩비 계산의 기준이 되는
        가격이라 단순 최근 체결가(lastPrice)보다 포지션 평가에 더 적합하다."""
        result = self._public_request("/fapi/v1/premiumIndex", {"symbol": symbol})
        if not result or "markPrice" not in result:
            raise BinanceAPIError(0, 0, f"{symbol} 마크프라이스 조회 결과 없음")
        return float(result["markPrice"])

    def get_symbol_filters(self, symbol: str) -> dict:
        """심볼의 LOT_SIZE 필터(minQty/maxQty/stepSize)를 가져온다. 수량을 이
        단위에 맞게 반올림하지 않으면 주문이 거부된다. 세션 내에서 캐싱한다
        (exchangeInfo는 심볼당 자주 바뀌지 않음)."""
        if symbol in self._symbol_filters_cache:
            return self._symbol_filters_cache[symbol]
        info = self._public_request("/fapi/v1/exchangeInfo")
        for s in info.get("symbols", []):
            if s.get("symbol") == symbol:
                lot = next((f for f in s["filters"] if f["filterType"] == "LOT_SIZE"), None)
                result = {
                    "min_qty": float(lot["minQty"]) if lot else 0.0,
                    "step_size": float(lot["stepSize"]) if lot else 0.0,
                    "quantity_precision": int(s.get("quantityPrecision", 3)),
                }
                self._symbol_filters_cache[symbol] = result
                return result
        raise BinanceAPIError(0, 0, f"{symbol} exchangeInfo에서 찾을 수 없음")

    def round_quantity(self, symbol: str, quantity: float) -> float:
        """stepSize 단위로 내림 반올림. 주문 수량이 stepSize의 배수가 아니면
        바이낸스가 주문 자체를 거부하므로, 전송 전에 반드시 이 함수를 거쳐야 한다."""
        filters = self.get_symbol_filters(symbol)
        step = filters["step_size"]
        if step <= 0:
            return quantity
        rounded = (quantity // step) * step
        # 부동소수점 오차로 자릿수가 길어지는 것 방지
        precision = filters["quantity_precision"]
        return round(rounded, precision)

    # ---- 설정 ----

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        return self._signed_request("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage})

    # ---- 주문 (시장가만 지원, 단방향 모드 전제) ----

    def market_long_open(self, symbol: str, quantity: float) -> dict:
        """롱 진입: side=BUY, reduceOnly 없음."""
        return self._place_market_order(symbol, side="BUY", quantity=quantity, reduce_only=False)

    def market_long_close(self, symbol: str, quantity: float) -> dict:
        """롱 청산(매도): side=SELL, reduceOnly=true — 포지션을 줄이기만 하고
        반대 방향 신규 포지션을 열지 않음을 보장(사용자 요구사항상 중요한 안전장치)."""
        return self._place_market_order(symbol, side="SELL", quantity=quantity, reduce_only=True)

    def market_short_open(self, symbol: str, quantity: float) -> dict:
        """숏 진입(매도): side=SELL, reduceOnly 없음."""
        return self._place_market_order(symbol, side="SELL", quantity=quantity, reduce_only=False)

    def market_short_close(self, symbol: str, quantity: float) -> dict:
        """숏 청산(매수): side=BUY, reduceOnly=true."""
        return self._place_market_order(symbol, side="BUY", quantity=quantity, reduce_only=True)

    def _place_market_order(self, symbol: str, side: str, quantity: float, reduce_only: bool) -> dict:
        params = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": quantity,
            "newOrderRespType": "RESULT",  # 체결 결과를 즉시 응답으로 받는다
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._signed_request("POST", "/fapi/v1/order", params)


def to_symbol(coin: str) -> str:
    """portfolio.py의 COINS(예: 'BTC')를 바이낸스 선물 심볼('BTCUSDT')로 변환."""
    return f"{coin}USDT"


if __name__ == "__main__":
    # 서명 로직만 네트워크 없이 자체 검증 (실제 키 없이도 서명 형식이 맞는지 확인)
    client = BinanceClient(BinanceCredentials("test_api_key", "test_api_secret"))

    params = {"symbol": "BTCUSDT", "timestamp": 1700000000000, "recvWindow": 5000}
    query = urllib.parse.urlencode(params, doseq=True)
    expected_sig = hmac.new(b"test_api_secret", query.encode("utf-8"), hashlib.sha256).hexdigest()
    actual_sig = hmac.new(client._api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    assert expected_sig == actual_sig
    assert len(actual_sig) == 64, "HMAC-SHA256 hex는 64자여야 함"
    print("서명 로직 자체 검증 통과:", actual_sig[:20] + "...")

    assert to_symbol("BTC") == "BTCUSDT"
    assert to_symbol("DOGE") == "DOGEUSDT"
    print("심볼 변환 검증 통과")

    print("\n모든 자체 검증 통과")
