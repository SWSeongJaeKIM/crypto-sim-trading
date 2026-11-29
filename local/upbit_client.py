"""
업비트(Upbit) Open API 클라이언트 — 실거래 전용, 최소 기능만 구현.

중요한 안전 설계:
- 이 모듈은 "출금(withdraws)" 관련 엔드포인트를 단 하나도 구현하지 않는다.
  API 키 발급 시 출금 권한을 아예 주지 않는 것이 1차 방어선이고, 이 모듈이
  출금 코드 자체를 갖지 않는 것이 2차 방어선이다 — 설령 코드에 버그가 있어도
  "존재하지 않는 기능"은 실행될 수 없다.
- JWT 서명은 외부 라이브러리(PyJWT) 없이 표준 라이브러리(hmac/hashlib/base64/json)
  만으로 직접 구현한다. 사용자 PC의 venv에 PyJWT가 없을 수 있고, 거래소 인증처럼
  돈이 걸린 코드에서는 "설치가 안 돼서 못 돌아간다"는 실패 모드 자체를 없애는
  편이 안전하다.
- 모든 주문 함수는 시장가(market order)만 지원한다. 지정가는 체결 안 된 주문이
  쌓이는 관리 포인트가 늘어나므로 최소 기능 범위에서 제외.

업비트 공식 문서(docs.upbit.com) 기준:
- 인증: Authorization: Bearer <JWT>, 서명 알고리즘 HS256
- JWT payload: access_key, nonce(uuid4), 쿼리 파라미터가 있으면 query_hash(SHA512)
  + query_hash_alg="SHA512"
- 엔드포인트: GET /v1/accounts(잔고), GET /v1/market/all(마켓 목록),
  GET /v1/ticker(현재가), POST /v1/orders(주문 생성), GET /v1/orders/chance(주문 가능 정보)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import urllib.parse
import urllib.request
import urllib.error
import uuid
from dataclasses import dataclass

API_BASE = "https://api.upbit.com/v1"


class UpbitAPIError(Exception):
    """업비트 API가 에러 응답(4xx/5xx)을 돌려줬을 때. name/message를 그대로 담는다."""

    def __init__(self, status: int, name: str, message: str):
        self.status = status
        self.name = name
        self.message = message
        super().__init__(f"[{status}] {name}: {message}")


def _b64url_encode(data: bytes) -> str:
    """JWT 표준의 base64url(패딩 없음) 인코딩."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _create_jwt(access_key: str, secret_key: str, query: dict | None = None) -> str:
    """업비트 인증용 JWT(HS256)를 표준 라이브러리만으로 직접 서명.
    query가 있으면(주문 생성처럼 파라미터가 붙는 요청) query_hash를 payload에 포함한다
    — 업비트는 쿼리스트링까지 서명에 포함시켜야 "파라미터 위조" 공격을 막을 수 있다고
    문서에서 요구한다."""
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"access_key": access_key, "nonce": str(uuid.uuid4())}

    if query:
        # 업비트 요구사항: 쿼리 파라미터를 URL 인코딩한 쿼리스트링으로 만든 뒤 SHA512 해시
        query_string = urllib.parse.urlencode(query, doseq=True)
        query_hash = hashlib.sha512(query_string.encode("utf-8")).hexdigest()
        payload["query_hash"] = query_hash
        payload["query_hash_alg"] = "SHA512"

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    signature = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    signature_b64 = _b64url_encode(signature)

    return f"{header_b64}.{payload_b64}.{signature_b64}"


@dataclass
class UpbitCredentials:
    access_key: str
    secret_key: str


class UpbitClient:
    """업비트 Open API 최소 클라이언트. 읽기(잔고/시세)와 시장가 주문만 지원.
    출금(withdraws) 관련 메서드는 의도적으로 존재하지 않는다."""

    def __init__(self, credentials: UpbitCredentials, timeout: float = 10.0):
        self._access_key = credentials.access_key
        self._secret_key = credentials.secret_key
        self._timeout = timeout

    def _request(self, method: str, path: str, query: dict | None = None,
                 authenticated: bool = True) -> dict | list:
        url = f"{API_BASE}{path}"
        headers = {"Accept": "application/json"}
        data = None

        if method == "GET" and query:
            url += "?" + urllib.parse.urlencode(query, doseq=True)
        elif method == "POST" and query:
            headers["Content-Type"] = "application/json"
            data = json.dumps(query).encode("utf-8")

        if authenticated:
            token = _create_jwt(self._access_key, self._secret_key, query if query else None)
            headers["Authorization"] = f"Bearer {token}"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            try:
                err = json.loads(body).get("error", {})
                raise UpbitAPIError(e.code, err.get("name", "unknown"), err.get("message", body))
            except (json.JSONDecodeError, AttributeError):
                raise UpbitAPIError(e.code, "unknown", body)

    # ---- 읽기 전용 (잔고/시세) ----

    def get_accounts(self) -> list[dict]:
        """보유 자산 전체 조회. 각 항목: currency(KRW/BTC 등), balance(주문가능),
        locked(주문중 묶인 수량), avg_buy_price(평균매수가) 등."""
        return self._request("GET", "/accounts")

    def get_krw_balance(self) -> float:
        """KRW 현금 잔고만 뽑아서 반환 (없으면 0.0)."""
        accounts = self.get_accounts()
        for a in accounts:
            if a.get("currency") == "KRW":
                return float(a.get("balance", 0))
        return 0.0

    def get_coin_balances(self) -> dict[str, dict]:
        """KRW을 제외한 코인별 보유 현황. {coin: {"balance": 수량, "avg_buy_price": 평단가}}"""
        accounts = self.get_accounts()
        out = {}
        for a in accounts:
            cur = a.get("currency")
            if cur and cur != "KRW":
                out[cur] = {
                    "balance": float(a.get("balance", 0)),
                    "locked": float(a.get("locked", 0)),
                    "avg_buy_price": float(a.get("avg_buy_price", 0)),
                }
        return out

    def get_current_price(self, market: str) -> float:
        """market 예: 'KRW-BTC'. 현재가(종가) 반환."""
        result = self._request("GET", "/ticker", {"markets": market}, authenticated=False)
        if not result:
            raise UpbitAPIError(0, "no_data", f"{market} 시세 조회 결과 없음")
        return float(result[0]["trade_price"])

    # ---- 주문 (시장가만 지원) ----

    def market_buy(self, market: str, krw_amount: float) -> dict:
        """시장가 매수. krw_amount: 매수에 사용할 KRW 금액(수수료 별도 차감됨).
        업비트는 시장가 매수 시 '금액'으로 주문한다(수량이 아님)."""
        query = {
            "market": market,
            "side": "bid",
            "price": str(round(krw_amount)),
            "ord_type": "price",  # 시장가 매수는 ord_type="price" + price=금액
        }
        return self._request("POST", "/orders", query)

    def market_sell(self, market: str, coin_qty: float) -> dict:
        """시장가 매도. coin_qty: 매도할 코인 수량."""
        query = {
            "market": market,
            "side": "ask",
            "volume": str(coin_qty),
            "ord_type": "market",  # 시장가 매도는 ord_type="market" + volume=수량
        }
        return self._request("POST", "/orders", query)

    def get_order(self, uuid_str: str) -> dict:
        """주문 1건 조회 (체결 여부 확인용)."""
        return self._request("GET", "/order", {"uuid": uuid_str})


def to_market_code(coin: str) -> str:
    """portfolio.py의 COINS(예: 'BTC')를 업비트 마켓 코드('KRW-BTC')로 변환."""
    return f"KRW-{coin}"


if __name__ == "__main__":
    # JWT 서명 로직만 네트워크 없이 자체 검증 (실제 키 없이도 형식이 맞는지 확인)
    token = _create_jwt("test_access_key", "test_secret_key", {"market": "KRW-BTC"})
    parts = token.split(".")
    assert len(parts) == 3, "JWT는 header.payload.signature 3부분이어야 함"
    print("JWT 형식 검증 통과:", token[:50] + "...")

    header_json = json.loads(base64.urlsafe_b64decode(parts[0] + "=="))
    payload_json = json.loads(base64.urlsafe_b64decode(parts[1] + "=="))
    print("header:", header_json)
    print("payload:", payload_json)
    assert header_json == {"alg": "HS256", "typ": "JWT"}
    assert "query_hash" in payload_json
    assert "nonce" in payload_json
    print("자체 검증 통과")
