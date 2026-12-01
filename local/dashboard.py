"""
로컬 Flask 대시보드. main_loop.py가 쌓는 SQLite(trading.db)를 읍기만 한다
(쓰기 없음, main_loop와 동시에 돌려도 안전).

"AI 분석팀" 탭은 예외적으로 로컬 DB가 아니라 GitHub에서 데이터를 가져온다
— 클라우드에서 1시간마다 도는 6에이전트 코드 분석팀(analysis_team/)이
GitHub에 커밋하는 리포트를 읍어와 보여준다. 인터넷 연결이 없거나 아직
리포트가 한 번도 안 올라왔으면 그냥 빈 상태로 표시된다(에러 아님).

실행: python3 dashboard.py
접속: 이 PC에서는 http://localhost:5000
      같은 와이파이의 폰/다른 기기에서는 http://<이PC의 사설IP>:5000
      (예: 192.168.0.12:5000 — PC의 IP는 Windows는 ipconfig, Mac은
      `ipconfig getifaddr en0` 로 확인)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

import binance_client
import binance_trading_config as bnc
import data_fetcher
import live_trading_config as ltc
import lstm_model
import portfolio
import storage
import upbit_client
import verify_ledger

app = Flask(__name__)

# main_loop.py의 DB_ERROR_PATH와 동일 경로. set_progress()가 "database is
# locked" 등으로 저장에 실패하면 이 파일에 마지막 실패 내용을 남기고,
# 다음 저장이 성공하면 지운다 — 대시보드는 이 파일 존재 여부만 보고
# "최근 DB 저장 실패가 있었다"는 걸 화면에 표시한다 (main_loop.py와
# 파일 하나로만 연결되므로 DB가 잠겨 있어도 항상 읽을 수 있다).
DB_ERROR_PATH = Path(__file__).parent / "last_db_error.json"


def get_last_db_error() -> dict | None:
    """최근 DB 저장 실패 기록을 읽는다. 파일이 없거나(=에러 없음) 손상됐으면
    None — 이 표시 기능 자체가 대시보드를 고장내지 않도록 예외를 삼킨다."""
    if not DB_ERROR_PATH.exists():
        return None
    try:
        return json.loads(DB_ERROR_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def get_lstm_model_status() -> list[dict]:
    """코인별로 지금 '쓰고 있는' LSTM 모델의 실제 상태를 조회.
    model_info(아키텍처 고정값)와 달리 이건 코인마다 다른 실시간 상태다:
    모델 파일이 있는지/로드되는지, 파인튠을 몇 번 이어왔는지, 메타 파일의
    마지막 학습 시각. can_load_model()은 0바이트/손상 파일까지 걸러준다
    (lstm_model.py의 can_load_model 문서화 참고)."""
    statuses = []
    for coin in portfolio.COINS:
        meta_path = lstm_model.MODEL_DIR / f"{coin}_lstm_meta.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
        statuses.append({
            "coin": coin,
            "has_model": lstm_model.can_load_model(coin),
            "finetune_chain_length": lstm_model.get_finetune_chain_length(coin),
            "last_trained_at": meta.get("timestamp"),
            "last_val_accuracy": meta.get("val_accuracy"),
            "last_val_accuracy_confident": meta.get("val_accuracy_confident"),
        })
    return statuses

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/SWSeongJaeKIM/crypto-sim-trading/main"
GITHUB_API_CONTENTS = "https://api.github.com/repos/SWSeongJaeKIM/crypto-sim-trading/contents/analysis_team/reports"
_ANALYSIS_CACHE: dict = {"fetched_at": None, "index": None, "reports": {}}
_ANALYSIS_CACHE_TTL_SEC = 60  # 매 요청마다 GitHub에 때리지 않도록 1분 캐시
_HISTORY_CACHE: dict = {"fetched_at": None, "timestamps": []}
_HISTORY_CACHE_TTL_SEC = 300  # 회차 목록은 5분에 한 번만 다시 조회


def _fetch_github_raw(path: str, timeout: float = 5.0) -> str | None:
    url = f"{GITHUB_RAW_BASE}/{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def get_analysis_team_data() -> dict:
    """GitHub의 analysis_team/reports/latest.json + 각 리포트 본문을 가져온다.
    실패하면(오프라인, 아직 리포트 없음 등) 빈 결과를 반환 — 대시보드 전체가
    죽지 않도록 항상 dict를 돌려준다."""
    import time
    now = time.time()
    if _ANALYSIS_CACHE["fetched_at"] and now - _ANALYSIS_CACHE["fetched_at"] < _ANALYSIS_CACHE_TTL_SEC:
        return {"index": _ANALYSIS_CACHE["index"], "reports": _ANALYSIS_CACHE["reports"]}

    index_text = _fetch_github_raw("analysis_team/reports/latest.json")
    if not index_text:
        return {"index": None, "reports": {}}
    try:
        index = json.loads(index_text)
    except json.JSONDecodeError:
        return {"index": None, "reports": {}}

    reports: dict[str, str] = {}
    for role, info in index.get("roles", {}).items():
        path = info.get("path")
        if not path:
            continue
        text = _fetch_github_raw(path)
        if text:
            reports[role] = text

    _ANALYSIS_CACHE["fetched_at"] = now
    _ANALYSIS_CACHE["index"] = index
    _ANALYSIS_CACHE["reports"] = reports
    return {"index": index, "reports": reports}


def get_analysis_history_timestamps() -> list[str]:
    """GitHub에 쌓인 모든 회차의 타임스탬프 목록(최신순)을 돌려준다.
    파일명 규칙(reports/<YYYY-MM-DD_HHMM>_<role>.md)에서 타임스탬프만 추출해
    중복 제거. GitHub Contents API를 쓰므로 비인증 호출 레이트리밋(시간당
    60회)에 걸릴 수 있는데, 실패하면 빈 리스트를 반환해 조용히 넘어간다."""
    import time
    now = time.time()
    if _HISTORY_CACHE["fetched_at"] and now - _HISTORY_CACHE["fetched_at"] < _HISTORY_CACHE_TTL_SEC:
        return _HISTORY_CACHE["timestamps"]

    try:
        req = urllib.request.Request(
            GITHUB_API_CONTENTS, headers={"Accept": "application/vnd.github+json"}
        )
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            listing = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return _HISTORY_CACHE["timestamps"]  # 실패하면 이전 캐시(없으면 빈 리스트) 유지

    timestamps = set()
    for entry in listing if isinstance(listing, list) else []:
        name = entry.get("name", "")
        m = re.match(r"^(\d{4}-\d{2}-\d{2}_\d{4})_[a-z_]+\.md$", name)
        if m:
            timestamps.add(m.group(1))

    sorted_ts = sorted(timestamps, reverse=True)  # 최신 회차 먼저
    _HISTORY_CACHE["fetched_at"] = now
    _HISTORY_CACHE["timestamps"] = sorted_ts
    return sorted_ts


def get_analysis_round(timestamp: str) -> dict:
    """특정 회차(timestamp)의 6개 역할 리포트 본문을 GitHub에서 가져온다."""
    reports: dict[str, str] = {}
    for role in ["strategy", "lstm", "execution", "storage", "risk", "synthesizer"]:
        text = _fetch_github_raw(f"analysis_team/reports/{timestamp}_{role}.md")
        if text:
            reports[role] = text
    return reports

PAGE = """
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>모의투자 대시보드</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; background:#0f1115; color:#e6e6e6; margin:0; padding:16px; }
  h1 { font-size:20px; margin:0 0 4px; }
  .sub { color:#9aa0a6; font-size:13px; margin-bottom:16px; }
  .cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap:12px; margin-bottom:20px; }
  .card { background:#1a1d24; border-radius:10px; padding:14px; }
  .card h3 { margin:0 0 8px; font-size:14px; color:#9aa0a6; }
  .pnl-pos { color:#4ade80; font-size:22px; font-weight:700; }
  .pnl-neg { color:#f87171; font-size:22px; font-weight:700; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-bottom:20px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #2a2d35; }
  th { color:#9aa0a6; font-weight:500; }
  .buy { color:#4ade80; } .sell { color:#f87171; }
  .short-open { color:#fb923c; } .short-close { color:#60a5fa; } .liquidated { color:#f87171; font-weight:bold; }
  .refresh { color:#60a5fa; font-size:12px; cursor:pointer; }
  .progress-bar { background:#1a1d24; border-radius:10px; padding:12px 14px; margin-bottom:16px; display:flex; align-items:center; gap:10px; }
  .dot { width:10px; height:10px; border-radius:50%; flex-shrink:0; }
  .dot-idle { background:#6b7280; } .dot-collecting,.dot-cycle_running { background:#60a5fa; animation:pulse 1.5s infinite; }
  .dot-training { background:#fbbf24; animation:pulse 1.5s infinite; } .dot-error { background:#f87171; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
  .acc-up { color:#4ade80; } .acc-down { color:#f87171; } .acc-flat { color:#9aa0a6; }
  .tabs { display:flex; gap:8px; margin-bottom:16px; }
  .tab-btn { background:#1a1d24; color:#9aa0a6; border:none; border-radius:8px; padding:8px 16px; font-size:14px; cursor:pointer; }
  .tab-btn.active { background:#2563eb; color:#fff; }
  .tab-page { display:none; }
  .tab-page.active { display:block; }
  .role-card { background:#1a1d24; border-radius:10px; padding:14px; margin-bottom:12px; }
  .role-card h3 { margin:0 0 6px; font-size:15px; }
  .role-summary { color:#d1d5db; font-size:13px; margin-bottom:8px; }
  .role-meta { color:#6b7280; font-size:11px; margin-bottom:8px; }
  .role-toggle { color:#60a5fa; font-size:12px; cursor:pointer; }
  .role-body { white-space:pre-wrap; font-size:13px; color:#d1d5db; margin-top:10px; padding-top:10px; border-top:1px solid #2a2d35; display:none; }
  .role-body.open { display:block; }
  .synth-card { border:1px solid #2563eb; }

  /* 사무실 애니메이션 (AI 분석팀 탭) */
  @keyframes typeBob { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-2px)} }
  @keyframes armType { 0%,100%{transform:rotate(0deg)} 50%{transform:rotate(-8deg)} }
  @keyframes blinkEye { 0%,90%,100%{opacity:1} 95%{opacity:0.1} }
  @keyframes steamRise { 0%{transform:translateY(0) scaleX(1); opacity:0.7} 100%{transform:translateY(-10px) scaleX(1.4); opacity:0} }
  @keyframes deskGlow { 0%,100%{opacity:0.5} 50%{opacity:1} }
  @keyframes badgeBounce { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-4px)} }
  .office-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:20px; }
  .desk-card { background:#1a1d24; border-radius:12px; padding:12px 8px 10px; text-align:center; position:relative; overflow:hidden; }
  .desk-card.done { background:#113524; }
  .desk-char { width:60px; height:64px; margin:0 auto 4px; }
  .desk-char .arm-anim { animation:armType 0.5s ease-in-out infinite; }
  .desk-char .head-anim { animation:typeBob 1.1s ease-in-out infinite; }
  .desk-char .eye-anim { animation:blinkEye 3.4s infinite; }
  .desk-steam { animation:steamRise 1.6s ease-out infinite; }
  .desk-role-name { font-size:12px; font-weight:500; color:#e6e6e6; margin:0; }
  .desk-role-state { font-size:11px; color:#9aa0a6; margin:2px 0 0; }
  .desk-role-state.done { color:#4ade80; }
  .desk-badge-done { position:absolute; top:6px; right:6px; width:16px; height:16px; border-radius:50%; background:#22c55e; display:flex; align-items:center; justify-content:center; animation:badgeBounce 1s ease-in-out infinite; font-size:11px; color:#06281a; }
  .desk-lamp { position:absolute; top:4px; left:6px; width:6px; height:6px; border-radius:50%; background:#fbbf24; animation:deskGlow 1.3s ease-in-out infinite; }
</style>
</head>
<body>
  <h1>🪙 모의투자 대시보드</h1>

  <div class="tabs">
    <button class="tab-btn active" id="tab-btn-trading" onclick="showTab('trading')">모의투자</button>
    <button class="tab-btn" id="tab-btn-analysis" onclick="showTab('analysis')">🤖 AI 분석팀</button>
    <button class="tab-btn" id="tab-btn-verify" onclick="showTab('verify')">🔍 원장 검증</button>
    <button class="tab-btn" id="tab-btn-live" onclick="showTab('live')">💰 실거래(업비트)</button>
    <button class="tab-btn" id="tab-btn-binance" onclick="showTab('binance')">💠 실거래(바이낸스)</button>
  </div>

  <div class="tab-page active" id="tab-trading">
    <div class="sub" id="status">불러오는 중...</div>
    <div class="progress-bar"><span class="dot dot-idle" id="progress-dot"></span><span id="progress-text">상태 확인 중...</span></div>
    <div id="db-error-banner" style="display:none; background:#3a1f1f; color:#f87171; border:1px solid #7f1d1d; border-radius:8px; padding:8px 12px; font-size:12px; margin-bottom:10px;"></div>
    <div id="near-cap-banner" style="display:none; background:#3a2f1f; color:#fbbf24; border:1px solid #92400e; border-radius:8px; padding:8px 12px; font-size:12px; margin-bottom:10px;"></div>
    <div id="lstm-status-line" style="color:#9aa0a6; font-size:12px; margin-bottom:16px;"></div>

    <h3>📅 7일 리셋 포트폴리오 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(7일마다 1000만원으로 초기화 — 최근 성과 비교용, 카드를 누르면 코인별 보유 현황이 펼쳐집니다)</span></h3>
    <div class="cards" id="cards-reset"></div>

    <h3>📈 누적 포트폴리오 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(시작부터 지금까지 쭉 — 장기 성과용, 카드를 누르면 코인별 보유 현황이 펼쳐집니다)</span></h3>
    <div class="cards" id="cards-cumulative"></div>

    <h3>💸 전략별 수수료 영향 (누적 포트폴리오 기준) <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(수수료가 없었다면 수익률이 얼마였을지 역산 — "수익이 수수료에 먹혔는지" 확인용. 수수료 영향이 클수록 표 위로 정렬)</span></h3>
    <table id="fee-impact"><thead><tr><th>전략</th><th>실제 수익률(수수료 반영)</th><th>수수료 없었다면</th><th>수수료가 깎은 폭</th><th>누적 수수료</th><th>거래 건수</th></tr></thead><tbody></tbody></table>

    <details id="trades-section" style="margin-bottom:20px;">
      <summary style="cursor:pointer; list-style:none;">
        <h3 style="display:inline-block; margin:0;">거래 내역 <span id="trades-count" style="color:#9aa0a6;font-weight:400;font-size:12px;"></span> <span style="color:#6b7280;font-size:12px;">(클릭해서 접기/펼치기)</span></h3>
      </summary>
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:10px 0;">
        <label style="font-size:12px; color:#9aa0a6;">전략 <select id="filter-strategy" onchange="renderTrades()" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:4px 8px; font-size:12px;"><option value="">전체</option></select></label>
        <label style="font-size:12px; color:#9aa0a6;">구분 <select id="filter-mode" onchange="renderTrades()" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:4px 8px; font-size:12px;"><option value="">전체</option><option value="reset">리셋</option><option value="cumulative">누적</option></select></label>
        <label style="font-size:12px; color:#9aa0a6;">코인 <select id="filter-coin" onchange="renderTrades()" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:4px 8px; font-size:12px;"><option value="">전체</option></select></label>
        <label style="font-size:12px; color:#9aa0a6;">매수/매도 <select id="filter-side" onchange="renderTrades()" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:4px 8px; font-size:12px;">
          <option value="">전체</option>
          <option value="BUY">매수</option>
          <option value="SELL">매도</option>
          <option value="SHORT_OPEN">숏 진입</option>
          <option value="SHORT_CLOSE">숏 청산</option>
          <option value="LONG_LIQUIDATED">롱 강제청산</option>
          <option value="SHORT_LIQUIDATED">숏 강제청산</option>
        </select></label>
        <button onclick="resetTradeFilters()" style="background:#1a1d24; color:#9aa0a6; border:1px solid #2a2d35; border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer;">필터 초기화</button>
      </div>

      <table id="trades"><thead><tr><th>시각</th><th>전략</th><th>구분</th><th>코인</th><th>매수/매도</th><th>수량</th><th>가격(KRW)</th><th>확신도/베팅비율</th></tr></thead><tbody></tbody></table>
    </details>

    <h3>LSTM 실전 예측 적중률 (실제 가격으로 확정된 예측 기준)</h3>
    <table id="pred-acc"><thead><tr><th>코인</th><th>확정된 예측 수</th><th>적중</th><th>적중률</th></tr></thead><tbody></tbody></table>

    <h3>코인별 손절/강제청산 발생 횟수 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(전체 기간 누적 — 변동성이 큰 코인이 실제로 더 자주 손절에 걸리는지 참고용. 이 집계만으로 손절선/배분을 바로 바꾸지는 않음)</span></h3>
    <table id="stop-loss-counts"><thead><tr><th>코인</th><th>손절</th><th>강제청산</th><th>합계</th></tr></thead><tbody></tbody></table>

    <h3>동시다발 손절/강제청산 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(같은 전략에서 같은 분에 2개 이상 코인이 함께 손절/강제청산된 사례 — "시장 전체 충격" 참고용, 분 단위 근사라 정밀 신호는 아님)</span></h3>
    <table id="simultaneous-stops"><thead><tr><th>시각(분)</th><th>전략</th><th>코인 수</th><th>코인</th></tr></thead><tbody></tbody></table>

    <h3>LSTM 모델 학습 기록 (코인별 최근 10회)</h3>
    <table id="trainings"><thead><tr><th>시각</th><th>코인</th><th>방식</th><th>데이터기간</th><th>샘플수</th><th>정확도</th></tr></thead><tbody></tbody></table>
  </div>

  <div class="tab-page" id="tab-analysis">
    <div class="sub" id="analysis-status">불러오는 중...</div>
    <div class="office-grid" id="office-grid"></div>

    <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
      <label for="round-select" style="font-size:13px; color:#9aa0a6;">회차 선택:</label>
      <select id="round-select" onchange="onRoundChange()" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px; font-size:13px;"></select>
    </div>

    <div id="analysis-synth"></div>
    <h3>역할별 분석 리포트 (에이전트들이 한 말 전체)</h3>
    <div id="analysis-roles"></div>
  </div>

  <div class="tab-page" id="tab-verify">
    <div class="sub" id="verify-status">불러오는 중...</div>

    <h3>🧠 자동매매 AI(LSTM) 모델 구조</h3>
    <div class="card" id="model-info-card" style="margin-bottom:20px;"></div>

    <h3>거래 원장 ↔ 포트폴리오 정합성 검증 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(기록된 거래들만으로 지금 저장된 cash/보유량/수익률이 전부 설명되는지 재계산해서 대조 — "이 전략의 수익이 말이 안 된다" 싶을 때 가장 먼저 볼 곳)</span></h3>
    <div id="verify-results"></div>
  </div>

  <div class="tab-page" id="tab-live">
    <div style="background:#3a2f1f; color:#fbbf24; border:1px solid #7f5a1d; border-radius:8px; padding:10px 14px; font-size:13px; margin-bottom:16px;">
      ⚠ 이 탭은 실제 업비트 계좌로 실제 돈을 거래합니다. 모의투자와 완전히 분리된 별도 기능입니다.
      API 키는 <b>출금 권한 없이</b> 발급하세요 (자산조회+주문하기만). 이미 보유 중인 코인은 자동으로
      거래 허용 목록에서 제외됩니다.
    </div>

    <h3>⚙ 설정</h3>
    <div class="card" style="margin-bottom:16px;">
      <div style="display:grid; grid-template-columns: 160px 1fr; gap:10px 12px; align-items:center; font-size:13px;">
        <label>업비트 Access Key</label>
        <input type="text" id="live-access-key" placeholder="저장된 키가 있으면 비워두면 유지됩니다" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>업비트 Secret Key</label>
        <input type="password" id="live-secret-key" placeholder="저장된 키가 있으면 비워두면 유지됩니다" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>가용 금액 한도 (원)</label>
        <input type="number" id="live-max-capital" placeholder="예: 100000" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>일일 손실 한도 (원)</label>
        <input type="number" id="live-daily-loss-limit" placeholder="예: 10000 (0이면 비활성화)" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>거래 허용 코인</label>
        <div id="live-coin-checkboxes" style="display:flex; flex-wrap:wrap; gap:12px;"></div>
      </div>
      <div style="margin-top:14px; display:flex; gap:8px; align-items:center;">
        <button onclick="saveLiveConfig()" style="background:#2563eb; color:#fff; border:none; border-radius:6px; padding:8px 16px; font-size:13px; cursor:pointer;">설정 저장</button>
        <span id="live-config-msg" style="font-size:12px; color:#9aa0a6;"></span>
      </div>
    </div>

    <h3>💳 업비트 실제 잔고</h3>
    <div class="card" id="live-balance-card" style="margin-bottom:16px;">불러오는 중...</div>

    <h3>📊 봉 포지션 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(봉이 직접 투입한 금액 기준 평가손익 — 사용자가 수동으로 산 수량은 포함 안 됨)</span></h3>
    <div class="card" id="live-positions-card" style="margin-bottom:16px;">불러오는 중...</div>

    <h3>▶ 실행 제어</h3>
    <div class="card" style="margin-bottom:16px;">
      <div id="live-run-status" style="font-size:14px; margin-bottom:10px;">상태 확인 중...</div>
      <button id="live-start-btn" onclick="startLiveTrading()" style="background:#16a34a; color:#fff; border:none; border-radius:6px; padding:10px 20px; font-size:14px; cursor:pointer; margin-right:8px;">▶ Start (실거래 시작)</button>
      <button id="live-stop-btn" onclick="stopLiveTrading()" style="background:#dc2626; color:#fff; border:none; border-radius:6px; padding:10px 20px; font-size:14px; cursor:pointer;">■ Stop (신규 주문 중단)</button>
      <div id="live-action-msg" style="font-size:12px; color:#9aa0a6; margin-top:8px;"></div>
    </div>

    <h3>📈 코인별 가격 + 매수/매도 시점 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(최근 120개 분봉, ▲ 매수 ▼ 매도 — 3초마다 갱신)</span></h3>
    <div id="live-charts" style="margin-bottom:16px;"></div>

    <h3>📋 최근 로그</h3>
    <pre id="live-log" style="background:#1a1d24; border:1px solid #2a2d35; border-radius:8px; padding:12px; font-size:11px; color:#9aa0a6; max-height:300px; overflow-y:auto; white-space:pre-wrap;">불러오는 중...</pre>
  </div>

  <div class="tab-page" id="tab-binance">
    <div style="background:#3a1f1f; color:#fca5a5; border:1px solid #7f1d1d; border-radius:8px; padding:10px 14px; font-size:13px; margin-bottom:16px;">
      ⚠ 이 탭은 실제 바이낸스 USDT-M 선물 계좌로 실제 돈을 거래합니다. 업비트 탭과 완전히 독립된
      별도 기능(별도 한도/잔고/포지션)이며, <b>최대 2배 레버리지 + 롱/숏 포지션</b>을 씁니다 — 현물
      (업비트)보다 변동성·청산 위험이 큽니다. API 키는 <b>출금 권한 없이</b> 발급하세요(선물 거래
      권한만). 이미 포지션이 열려있는 코인은 자동으로 거래 허용 목록에서 제외됩니다.
    </div>

    <h3>⚙ 설정</h3>
    <div class="card" style="margin-bottom:16px;">
      <div style="display:grid; grid-template-columns: 160px 1fr; gap:10px 12px; align-items:center; font-size:13px;">
        <label>바이낸스 API Key</label>
        <input type="text" id="bn-api-key" placeholder="저장된 키가 있으면 비워두면 유지됩니다" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>바이낸스 Secret Key</label>
        <input type="password" id="bn-api-secret" placeholder="저장된 키가 있으면 비워두면 유지됩니다" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>가용 금액 한도 (USDT)</label>
        <input type="number" id="bn-max-capital" placeholder="예: 100" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>레버리지 (최대 2배)</label>
        <select id="bn-leverage" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">
          <option value="1">1배 (레버리지 없음)</option>
          <option value="2">2배</option>
        </select>

        <label>일일 손실 한도 (USDT)</label>
        <input type="number" id="bn-daily-loss-limit" placeholder="예: 10 (0이면 비활성화)" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>자동 손절 (증거금 대비 %, 필수)</label>
        <input type="number" id="bn-stop-loss-pct" placeholder="예: 15 (필수 — 0이면 Start 불가)" style="background:#1a1d24; color:#e6e6e6; border:1px solid #2a2d35; border-radius:6px; padding:6px 10px;">

        <label>거래 허용 코인</label>
        <div id="bn-coin-checkboxes" style="display:flex; flex-wrap:wrap; gap:12px;"></div>
      </div>
      <div style="margin-top:14px; display:flex; gap:8px; align-items:center;">
        <button onclick="saveBinanceConfig()" style="background:#2563eb; color:#fff; border:none; border-radius:6px; padding:8px 16px; font-size:13px; cursor:pointer;">설정 저장</button>
        <span id="bn-config-msg" style="font-size:12px; color:#9aa0a6;"></span>
      </div>
    </div>

    <h3>💳 바이낸스 실제 잔고</h3>
    <div class="card" id="bn-balance-card" style="margin-bottom:16px;">불러오는 중...</div>

    <h3>📊 봉 포지션 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(봉이 직접 연 롱/숏 포지션만 — 청산가/자동손절가 포함)</span></h3>
    <div class="card" id="bn-positions-card" style="margin-bottom:16px;">불러오는 중...</div>

    <h3>▶ 실행 제어</h3>
    <div class="card" style="margin-bottom:16px;">
      <div id="bn-run-status" style="font-size:14px; margin-bottom:10px;">상태 확인 중...</div>
      <button id="bn-start-btn" onclick="startBinanceTrading()" style="background:#16a34a; color:#fff; border:none; border-radius:6px; padding:10px 20px; font-size:14px; cursor:pointer; margin-right:8px;">▶ Start (실거래 시작)</button>
      <button id="bn-stop-btn" onclick="stopBinanceTrading()" style="background:#dc2626; color:#fff; border:none; border-radius:6px; padding:10px 20px; font-size:14px; cursor:pointer;">■ Stop (신규 진입 중단)</button>
      <div id="bn-action-msg" style="font-size:12px; color:#9aa0a6; margin-top:8px;"></div>
    </div>

    <h3>📈 코인별 가격 + 롱/숏 진입·청산 시점 <span style="color:#9aa0a6;font-weight:400;font-size:12px;">(최근 120개 분봉 — 3초마다 갱신)</span></h3>
    <div id="bn-charts" style="margin-bottom:16px;"></div>

    <h3>📋 최근 로그</h3>
    <pre id="bn-log" style="background:#1a1d24; border:1px solid #2a2d35; border-radius:8px; padding:12px; font-size:11px; color:#9aa0a6; max-height:300px; overflow-y:auto; white-space:pre-wrap;">불러오는 중...</pre>
  </div>

<script>
function showTab(name) {
  document.getElementById('tab-trading').classList.toggle('active', name === 'trading');
  document.getElementById('tab-analysis').classList.toggle('active', name === 'analysis');
  document.getElementById('tab-verify').classList.toggle('active', name === 'verify');
  document.getElementById('tab-live').classList.toggle('active', name === 'live');
  document.getElementById('tab-binance').classList.toggle('active', name === 'binance');
  document.getElementById('tab-btn-trading').classList.toggle('active', name === 'trading');
  document.getElementById('tab-btn-analysis').classList.toggle('active', name === 'analysis');
  document.getElementById('tab-btn-verify').classList.toggle('active', name === 'verify');
  document.getElementById('tab-btn-live').classList.toggle('active', name === 'live');
  document.getElementById('tab-btn-binance').classList.toggle('active', name === 'binance');
  if (name === 'analysis') loadAnalysis();
  if (name === 'verify') loadVerify();
  if (name === 'live') { loadLiveStatus(); loadLiveChart(); }
  if (name === 'binance') { loadBinanceStatus(); loadBinanceChart(); }
}

let lastTradesData = null;  // 마지막으로 받은 d.trades — 필터 select를 바꿀 때 재요청 없이 다시 그리는 데 사용
let lastFullData = null;    // 마지막으로 받은 전체 응답(d) — 카드를 펼치고 접을 때 재요청 없이 다시 그리는 데 사용
let lastProgress = null;    // 마지막으로 받은 progress — "N초 전"을 15초 서버 폴링과 별개로 매초 갱신하는 데 사용

// "마지막 업데이트 Ν초 전" 표시를 서버에서 새 데이터를 받아올 때만(15초마다)
// 갱신하면 화면에서 숫자가 15초 단위로 뚝뚝 끊겨 보인다 — updated_at 자체는
// 그대로 두고, 지금 몇 초가 지났는지 계산하는 쪽을 1초 간격으로 따로 돌린다.
function tickProgressDisplay() {
  const p = lastProgress;
  if (!p) return;
  const dot = document.getElementById('progress-dot');
  const stageLabel = {idle:'대기 중', collecting:'데이터 수집 중', cycle_running:'매매 사이클 실행 중',
                      training:'LSTM 학습 중', sleeping:'대기 중', error:'에러'}[p.stage] || p.stage || '알수없음';
  // progress.updated_at은 main_loop.py가 set_progress()를 호출할 때마다
  // 찍히는 시각 — watchdog.bat가 보는 heartbeat.txt와 같은 순간에 갱신되는
  // 값이라, 여기서 "몇 분 전"을 보여주면 워치독이 멈춤으로 판단하기 전에
  // 사람도 눈으로 먼저 알아챌 수 있다.
  let ageLabel = '';
  let staleWarning = false;
  if (p.updated_at) {
    const ageSec = (Date.now() - new Date(p.updated_at).getTime()) / 1000;
    if (ageSec < 90) {
      ageLabel = `${Math.round(ageSec)}초 전`;
    } else {
      const ageMin = Math.round(ageSec / 60);
      ageLabel = `${ageMin}분 전`;
      if (ageMin >= 5) staleWarning = true;  // watchdog.bat의 STALE_MINUTES(기본 5분)와 동일 기준
    }
  }
  dot.className = 'dot dot-' + (staleWarning ? 'error' : (p.stage || 'idle'));
  document.getElementById('progress-text').innerText =
    `[${stageLabel}] ${p.detail || ''}` + (ageLabel ? ` (${ageLabel})` : '') +
    (staleWarning ? ' ⚠ 응답 없음 — 멈췄을 수 있음 (watchdog 사용 시 자동 재시작됨)' : '');
}

// main_loop.py가 set_progress() 저장 중 "database is locked" 등으로 실패하면
// last_db_error.json에 남긴 내용을 그대로 보여준다. 다음 저장이 성공하면
// main_loop.py가 그 파일을 지우므로, 여기서도 자연히 배너가 사라진다.
function renderDbErrorBanner(err) {
  const banner = document.getElementById('db-error-banner');
  if (!err) {
    banner.style.display = 'none';
    return;
  }
  const when = err.occurred_at ? new Date(err.occurred_at).toLocaleString() : '-';
  banner.style.display = 'block';
  banner.innerText =
    `⚠ DB 저장 실패 (${when}) — ${err.context || ''}: ${err.error_type || ''} ${err.error || ''}`
    + ` · 매매 사이클 자체는 계속 진행 중이며, 다음 저장이 성공하면 이 경고는 자동으로 사라집니다.`;
}

// main_loop.py가 1시간마다 집계하는 "MAX_TRADE_FRACTION 근처 고확신 신호
// 비율"이 기준치(near_cap_ratio warn=true)를 넘으면 보여준다. 값 자체를
// 자동으로 바꾸지는 않으므로 어디까지나 "사람이 참고할 경보"이고, 다음
// 집계 구간에서 비율이 기준치 아래로 내려가면(warn=false) 자동으로
// 사라진다 (analysis_team risk 리포트 2026-11-29_1818 구체적 제안 #1,
// synthesizer Top3 #3).
function renderNearCapBanner(stats) {
  const banner = document.getElementById('near-cap-banner');
  if (!stats || !stats.warn) {
    banner.style.display = 'none';
    return;
  }
  const when = stats.updated_at ? new Date(stats.updated_at).toLocaleString() : '-';
  const ratioPct = (stats.near_cap_ratio * 100).toFixed(1);
  const thresholdPct = (stats.action_ratio_threshold * 100).toFixed(0);
  const maxFracPct = stats.max_trade_fraction != null ? (stats.max_trade_fraction * 100).toFixed(0) : '?';
  banner.style.display = 'block';
  banner.innerText =
    `⚠ 고확신 매매 비율 경보 (${when}) — 최근 ${stats.window_minutes}분간 `
    + `BUY/SELL 신호 ${stats.total}건 중 ${stats.near_cap}건(${ratioPct}%)이 확신도 90% 이상(베팅 비율 `
    + `MAX_TRADE_FRACTION=${maxFracPct}% 근처)으로, 기준치 ${thresholdPct}%를 초과했습니다`
    + ` · MAX_TRADE_FRACTION 재검토가 필요한지 사람이 판단할 시점이며, 값은 자동으로 바뀌지 않습니다.`;
}

// "지금 쓰고 있는 LSTM 모델"이 코인별로 어떤 상태인지 한 줄 요약.
// model-info-card(verify 탭)는 아키텍처 고정값만 보여주고, 이건 실시간
// 학습 상태(파인튠 횟수, 마지막 학습 시각, 모델 파일 존재 여부)를 보여준다.
function renderLstmStatusLine(statusList) {
  const el = document.getElementById('lstm-status-line');
  if (!statusList || statusList.length === 0) {
    el.innerText = '';
    return;
  }
  const parts = statusList.map(s => {
    if (!s.has_model) return `${s.coin}: 모델 없음(최초 학습 대기)`;
    const acc = s.last_val_accuracy !== null && s.last_val_accuracy !== undefined
      ? (s.last_val_accuracy * 100).toFixed(1) + '%' : '-';
    const when = s.last_trained_at ? new Date(s.last_trained_at).toLocaleString() : '-';
    return `${s.coin}: 파인튠 ${s.finetune_chain_length}회 · 정확도 ${acc} · ${when}`;
  });
  el.innerText = '🧠 현재 모델: ' + parts.join(' | ');
}

// 전략별 "수수료가 없었다면 수익률이 얼마였을지" 비교 테이블.
// 리셋 포트폴리오는 7일마다 초기화돼 기간이 짧아 수수료 누적 비교에
// 적합하지 않으므로, 장기간 복리로 쌓이는 누적(cumulative) 포트폴리오만 쓴다.
function renderFeeImpact() {
  if (!lastFullData) return;
  const tbody = document.querySelector('#fee-impact tbody');
  const rows = (lastFullData.portfolios || [])
    .filter(p => p.mode === 'cumulative')
    .map(p => {
      const feePct = p.initial_capital_krw ? (p.total_fees_krw || 0) / p.initial_capital_krw * 100 : 0;
      return { ...p, feePct, pnlWithoutFeePct: p.pnl_pct + feePct };
    })
    .sort((a, b) => b.feePct - a.feePct);  // 수수료 영향이 큰 전략이 위로

  tbody.innerHTML = rows.map(p => {
    const cls = p.pnl_pct >= 0 ? 'pnl-pos' : 'pnl-neg';
    const clsNoFee = p.pnlWithoutFeePct >= 0 ? 'pnl-pos' : 'pnl-neg';
    return `<tr>
      <td>${p.strategy}</td>
      <td class="${cls}">${p.pnl_pct >= 0 ? '+' : ''}${p.pnl_pct.toFixed(2)}%</td>
      <td class="${clsNoFee}">${p.pnlWithoutFeePct >= 0 ? '+' : ''}${p.pnlWithoutFeePct.toFixed(2)}%</td>
      <td style="color:#f59e0b;">-${p.feePct.toFixed(2)}%p</td>
      <td>${Math.round(p.total_fees_krw || 0).toLocaleString()}원</td>
      <td>${p.trade_count}건</td>
    </tr>`;
  }).join('');
}

const expandedCards = new Set();  // 펼쳐진 카드 키("<mode>__<strategy>") 집합. 15초마다 새로고침해도 펼친 상태가 유지되게 한다.

function toggleCardDetail(cardKey) {
  if (expandedCards.has(cardKey)) expandedCards.delete(cardKey);
  else expandedCards.add(cardKey);
  if (!lastFullData) return;
  renderCards('cards-reset', 'reset');
  renderCards('cards-cumulative', 'cumulative');
}

// 전략 카드를 펼쳤을 때 보여줄 "코인별 보유 현황". 처음엔 6개 컬럼짜리
// <table>이었는데, 카드 하나 너비(grid auto-fit라 보통 220~300px)에 6개
// 컬럼을 욱여넣다 보니 "레버리지" 같은 한글이 세로로 한 글자씩 줄바꿈되는
// 등 전혀 못 읽을 수준이 됐었다(실제 스크린샷으로 확인). 두 가지로 고쳤다:
// 1) renderCards에서 펼쳐진 카드는 grid-column을 전체 폭으로 넓힌다.
// 2) 표 대신, 코인 하나당 한 줄(flex row)로 자연스럽게 흐르는 리스트로 바꿔서
//    좁은 화면에서도 글자가 줄 단위로만 줄바꿈되지 하나씩 쪼개지지 않게 한다.
// 또한 "대기 중"(포지션 없음) 코인을 한 줄씩 다 나열하지 않고 한 줄로 묶어서,
// 정작 필요한 "지금 들어가 있는 포지션"만 바로 눈에 띄게 했다.
function renderPositionDetail(slots) {
  if (!slots.length) return '';
  const active = slots.filter(s => s.position !== 'none');
  const idle = slots.filter(s => s.position === 'none');

  const rows = active.map(s => {
    const isShort = s.position === 'short';
    const entryPrice = isShort ? s.short_avg_entry_krw : s.avg_cost_krw;
    const badgeLabel = isShort ? `숏 ${s.leverage.toFixed(0)}배` : '롱';
    const badgeColor = isShort ? '#eda100' : '#3987e5';
    const priceLabel = s.current_price_krw ? `${Math.round(s.current_price_krw).toLocaleString()}원` : '-';
    const entryLabel = entryPrice ? `${Math.round(entryPrice).toLocaleString()}원` : '-';

    let pnlLabel = '-';
    let pnlCls = '';
    if (s.unrealized_pnl_pct !== null && s.unrealized_pnl_pct !== undefined) {
      pnlCls = s.unrealized_pnl_pct >= 0 ? 'pnl-pos' : 'pnl-neg';
      const sign = s.unrealized_pnl_pct >= 0 ? '+' : '';
      pnlLabel = `${sign}${s.unrealized_pnl_pct.toFixed(1)}% (${sign}${Math.round(s.unrealized_pnl_krw).toLocaleString()}원)`;
    }
    // 코인 간 자금 이동이 없는 구조라 한 슬롯이 손실나면 그 비중이 영구히
    // 줄어든 채 고정될 수 있다 — 전체 평가액 중 이 코인 슬롯이 차지하는
    // 비중을 같이 보여준다(analysis_team risk 리포트 2026-11-22_1818).
    const weightLabel = (s.weight_pct !== null && s.weight_pct !== undefined)
      ? `<span style="color:#5b6472; font-size:11px; white-space:nowrap;">비중 ${s.weight_pct.toFixed(1)}%</span>` : '';

    return `
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:7px 0; border-bottom:1px solid #22252c; font-size:13px;">
        <span style="font-weight:700; width:42px; flex-shrink:0;">${s.coin}</span>
        <span style="background:${badgeColor}22; color:${badgeColor}; border-radius:5px; padding:2px 7px; font-size:11px; font-weight:600; flex-shrink:0;">${badgeLabel}</span>
        <span style="color:#9aa0a6; white-space:nowrap;">${entryLabel} → ${priceLabel}</span>
        ${weightLabel}
        <span class="${pnlCls}" style="margin-left:auto; font-weight:700; white-space:nowrap;">${pnlLabel}</span>
      </div>`;
  }).join('');

  const idleLine = idle.length
    ? `<div style="color:#5b6472; font-size:12px; margin-top:6px;">대기 중(현금 보유): ${idle.map(s => s.weight_pct !== null && s.weight_pct !== undefined ? `${s.coin}(비중 ${s.weight_pct.toFixed(1)}%)` : s.coin).join(', ')}</div>`
    : '';
  const emptyLine = active.length
    ? ''
    : `<div style="color:#5b6472; font-size:12px; padding:4px 0;">현재 보유 중인 포지션이 없습니다 — 전액 현금 대기 중</div>`;

  return `
    <div style="margin-top:10px; border-top:1px solid #2a2d35; padding-top:8px;" onclick="event.stopPropagation();">
      ${rows}${emptyLine}${idleLine}
    </div>`;
}

function renderCards(containerId, mode) {
  if (!lastFullData) return;
  const container = document.getElementById(containerId);
  container.innerHTML = '';
  const sorted = lastFullData.portfolios.filter(p => p.mode === mode).sort((a,b) => b.pnl_pct - a.pnl_pct);
  for (const p of sorted) {
    const cls = p.pnl_pct >= 0 ? 'pnl-pos' : 'pnl-neg';
    const pnlSign = p.pnl_krw >= 0 ? '+' : '';
    let resetNote = '';
    if (mode === 'reset' && p.created_at) {
      resetNote = `<div style="color:#60a5fa;font-size:11px;margin-top:2px;">이번 주기 시작: ${p.created_at.slice(0,10)}</div>`;
    }
    const cardKey = `${mode}__${p.strategy}`;
    const isOpen = expandedCards.has(cardKey);

    // pnl_pct는 이미 수수료가 빠진 뒤의 실제 수익률(total_value_krw가 현금에서
    // 수수료를 뗀 값으로 계산되므로). "수수료가 없었다면 수익률이 얼마였을지"를
    // 같이 보여줘야 "수익이 수수료에 얼마나 잠식됐는지"가 한눈에 보인다 —
    // 특히 lstm_predictor처럼 레버리지(3배) + 거래 횟수가 많은 전략은 수수료가
    // notional(=증거금×레버리지) 기준이라 증거금 대비로는 몇 배 더 크게 체감된다.
    const feePct = p.initial_capital_krw ? (p.total_fees_krw || 0) / p.initial_capital_krw * 100 : 0;
    const pnlWithoutFeePct = p.pnl_pct + feePct;
    let feeImpactNote = '';
    if (feePct >= 0.01) {  // 수수료가 사실상 0에 가까우면(반올림 오차 수준) 굳이 안 보여줌
      feeImpactNote = `<div style="color:#f59e0b;font-size:11px;margin-top:2px;">` +
        `수수료 없었다면 ${pnlWithoutFeePct >= 0 ? '+' : ''}${pnlWithoutFeePct.toFixed(2)}% ` +
        `(수수료가 수익률 ${feePct.toFixed(2)}%p 깎음)</div>`;
    }

    container.innerHTML += `
      <div class="card" onclick="toggleCardDetail('${cardKey}')" style="cursor:pointer;${isOpen ? ' grid-column: 1 / -1;' : ''}">
        <h3>${p.strategy} <span style="float:right; color:#5b6472; font-size:11px;">${isOpen ? '▲ 접기' : '▼ 코인별 현황'}</span></h3>
        <div class="${cls}">${p.pnl_pct >= 0 ? '+' : ''}${p.pnl_pct.toFixed(2)}%</div>
        <div class="${cls}" style="font-size:14px;margin-top:2px;">${pnlSign}${Math.round(p.pnl_krw).toLocaleString()}원</div>
        <div style="color:#9aa0a6;font-size:12px;margin-top:4px;">평가액 ${Math.round(p.total_value_krw).toLocaleString()}원 (원금 ${Math.round(p.initial_capital_krw).toLocaleString()}원) · 거래 ${p.trade_count}건</div>
        <div style="color:#9aa0a6;font-size:11px;margin-top:2px;">최대낙폭(MDD) -${(p.max_drawdown_pct || 0).toFixed(2)}% · Calmar ${(p.calmar_ratio || 0).toFixed(2)}</div>
        <div style="color:#9aa0a6;font-size:11px;margin-top:2px;">누적 수수료 ${Math.round(p.total_fees_krw || 0).toLocaleString()}원</div>
        ${feeImpactNote}
        ${resetNote}
        <div style="display:${isOpen ? 'block' : 'none'};">${renderPositionDetail(p.slots || [])}</div>
      </div>`;
  }
}

function resetTradeFilters() {
  document.getElementById('filter-strategy').value = '';
  document.getElementById('filter-mode').value = '';
  document.getElementById('filter-coin').value = '';
  document.getElementById('filter-side').value = '';
  renderTrades();
}

function renderTrades() {
  if (!lastTradesData) return;
  const fStrategy = document.getElementById('filter-strategy').value;
  const fMode = document.getElementById('filter-mode').value;
  const fCoin = document.getElementById('filter-coin').value;
  const fSide = document.getElementById('filter-side').value;

  // select 옵션(전략/코인)은 매번 받아온 데이터 기준으로 다시 채운다 — 선택값은 유지.
  function fillOptions(selectId, values) {
    const sel = document.getElementById(selectId);
    const current = sel.value;
    const opts = ['<option value="">전체</option>']
      .concat(values.map(v => `<option value="${v}">${v}</option>`));
    sel.innerHTML = opts.join('');
    if (values.includes(current)) sel.value = current;
  }
  fillOptions('filter-strategy', [...new Set(lastTradesData.map(t => t.strategy))].sort());
  fillOptions('filter-coin', [...new Set(lastTradesData.map(t => t.coin))].sort());

  const filtered = lastTradesData.filter(t =>
    (!fStrategy || t.strategy === fStrategy) &&
    (!fMode || t.mode === fMode) &&
    (!fCoin || t.coin === fCoin) &&
    (!fSide || t.side === fSide)
  );

  document.getElementById('trades-count').innerText =
    `(최근 ${lastTradesData.length}건 중 ${filtered.length}건 표시)`;

  const tbody = document.querySelector('#trades tbody');
  tbody.innerHTML = '';
  for (const t of filtered) {
    const modeLabel = t.mode === 'reset' ? '리셋' : '누적';
    // reason에 "확신도 0.64 -> 65%" 형태로 박혀있는 부분만 추출해서 별도 칸에 표시
    const m = (t.reason || '').match(/확신도\\s*([\\d.]+)\\s*->\\s*(\\d+)%/);
    const confCell = m ? `${(parseFloat(m[1])*100).toFixed(0)}% → ${m[2]}%` : '-';
    const sideMeta = {
      BUY: ['buy', '매수'],
      SELL: ['sell', '매도'],
      SHORT_OPEN: ['short-open', '숏 진입'],
      SHORT_CLOSE: ['short-close', '숏 청산'],
      LONG_LIQUIDATED: ['liquidated', '롱 강제청산'],
      SHORT_LIQUIDATED: ['liquidated', '숏 강제청산'],
    };
    const [sideClass, sideLabel] = sideMeta[t.side] || ['sell', t.side];
    tbody.innerHTML += `<tr>
      <td>${t.timestamp.slice(0,19).replace('T',' ')}</td>
      <td>${t.strategy}</td><td>${modeLabel}</td><td>${t.coin}</td>
      <td class="${sideClass}">${sideLabel}</td>
      <td>${t.qty.toFixed(4)}</td><td>${Math.round(t.price_krw).toLocaleString()}</td>
      <td style="color:var(--text-secondary, #9aa0a6);font-size:12px;">${confCell}</td>
    </tr>`;
  }
}

const ROLE_ORDER = ['strategy', 'lstm', 'execution', 'storage', 'risk', 'synthesizer'];
const ROLE_ICONS = {strategy:'📐', lstm:'🧠', execution:'⚙️', storage:'🗄️', risk:'⚠️', synthesizer:'🏆'};
const ROLE_LABELS_FALLBACK = {strategy:'전략 분석가', lstm:'LSTM 분석가', execution:'실행/버그 분석가',
                                storage:'데이터 분석가', risk:'리스크 분석가', synthesizer:'종합 조정자'};

function deskCharSvg(seed, working) {
  const skin = ['#F4C9A0','#E8A66C','#C98B5E','#8D5A3C'][seed % 4];
  const shirt = ['#7F77DD','#1D9E75','#D85A30','#378ADD','#BA7517','#D4537E'][seed % 6];
  const typing = working ? `<rect x="24" y="44.5" width="12" height="2.6" rx="0.5" fill="#4ade80" opacity="0.8"/>` : '';
  return `
  <svg viewBox="0 0 60 64" width="60" height="64">
    <ellipse cx="30" cy="58" rx="22" ry="4" fill="#2a2d35" opacity="0.4"/>
    <g class="arm-anim" style="transform-origin:16px 44px">
      <rect x="10" y="40" width="10" height="7" rx="3" fill="${shirt}"/>
    </g>
    <g class="arm-anim" style="transform-origin:44px 44px; animation-delay:0.25s">
      <rect x="40" y="40" width="10" height="7" rx="3" fill="${shirt}"/>
    </g>
    <rect x="16" y="32" width="28" height="18" rx="8" fill="${shirt}"/>
    <g class="head-anim">
      <circle cx="30" cy="22" r="14" fill="${skin}"/>
      <path d="M16 18 Q16 6 30 6 Q44 6 44 18 L44 15 Q30 10 16 15 Z" fill="#3b2a1a"/>
      <circle class="eye-anim" cx="25" cy="22" r="1.6" fill="#2c2c2a"/>
      <circle class="eye-anim" cx="35" cy="22" r="1.6" fill="#2c2c2a"/>
      <path d="M26 28 Q30 30 34 28" stroke="#2c2c2a" stroke-width="1.2" fill="none" stroke-linecap="round"/>
    </g>
    <rect x="8" y="48" width="44" height="6" rx="2" fill="#0f1115" stroke="#2a2d35" stroke-width="0.5"/>
    <rect x="22" y="44" width="16" height="4" rx="1" fill="#1a1a1a"/>${typing}
  </svg>`;
}

function renderOffice(roleStates) {
  const grid = document.getElementById('office-grid');
  grid.innerHTML = ROLE_ORDER.map((key, i) => {
    const done = roleStates[key] === 'done';
    const label = ROLE_LABELS_FALLBACK[key];
    return `
    <div class="desk-card ${done ? 'done' : ''}">
      ${!done ? '<div class="desk-lamp"></div>' : '<div class="desk-badge-done">✓</div>'}
      ${!done ? '<div style="position:absolute;top:10px;right:10px;width:4px;height:6px;background:#6b7280;border-radius:2px;opacity:0.5;" class="desk-steam"></div>' : ''}
      <div class="desk-char">${deskCharSvg(i, !done)}</div>
      <p class="desk-role-name">${ROLE_ICONS[key] || ''} ${label}</p>
      <p class="desk-role-state ${done ? 'done' : ''}">${done ? '리포트 완료' : '코드 분석 중...'}</p>
    </div>`;
  }).join('');
}

// roleInfoMap: {role: {role_label, timestamp, summary}} (latest.json 형태, 없으면 null)
// reports: {role: '본문 텍스트'}
// 리포트 본문은 항상 펼쳐진 채로 보여준다 — "에이전트들이 한 말"을 바로 읽을 수 있게.
function renderRound(reports, roleInfoMap) {
  const synthEl = document.getElementById('analysis-synth');
  const synthBody = reports?.synthesizer;
  if (synthBody) {
    const synthLabel = roleInfoMap?.synthesizer?.role_label || ROLE_LABELS_FALLBACK.synthesizer;
    synthEl.innerHTML = `
      <div class="role-card synth-card">
        <h3>🏆 ${synthLabel} — 이 회차 종합</h3>
        <div class="role-body open">${synthBody.replace(/</g,'&lt;')}</div>
      </div>`;
  } else {
    synthEl.innerHTML = '';
  }

  const rolesEl = document.getElementById('analysis-roles');
  rolesEl.innerHTML = '';
  for (const roleKey of ROLE_ORDER.filter(k => k !== 'synthesizer')) {
    const body = reports?.[roleKey];
    if (!body) continue;
    const info = roleInfoMap?.[roleKey];
    const label = info?.role_label || ROLE_LABELS_FALLBACK[roleKey];
    const meta = info?.timestamp ? `<div class="role-meta">${info.timestamp} (UTC)</div>` : '';
    const summary = info?.summary ? `<div class="role-summary">${info.summary}</div>` : '';
    rolesEl.innerHTML += `
      <div class="role-card">
        <h3>${ROLE_ICONS[roleKey] || ''} ${label}</h3>
        ${meta}${summary}
        <div class="role-body open">${body.replace(/</g,'&lt;')}</div>
      </div>`;
  }
}

async function onRoundChange() {
  const sel = document.getElementById('round-select');
  const ts = sel.value;
  if (!ts) return;
  if (ts === '__latest__') {
    const res = await fetch('/api/analysis');
    const d = await res.json();
    renderRound(d.reports, d.index?.roles);
    return;
  }
  const res = await fetch(`/api/analysis/round/${ts}`);
  const d = await res.json();
  renderRound(d.reports, null);
}

async function loadAnalysis() {
  const statusEl = document.getElementById('analysis-status');
  statusEl.innerText = '불러오는 중...';
  const res = await fetch('/api/analysis');
  const d = await res.json();

  if (!d.index) {
    statusEl.innerText = '아직 분석 리포트가 없습니다 (클라우드에서 1시간마다 자동 생성되며, 인터넷 연결이 필요합니다). 잠시 후 다시 확인해주세요.';
    const allWorking = {};
    ROLE_ORDER.forEach(k => allWorking[k] = 'working');
    renderOffice(allWorking);
    document.getElementById('analysis-synth').innerHTML = '';
    document.getElementById('analysis-roles').innerHTML = '';
    return;
  }
  statusEl.innerText = `마지막 분석: ${d.index.generated_at || '-'} (UTC) · 1시간마다 자동 갱신`;

  // GitHub에 이번 회차 리포트가 이미 올라온 역할은 "완료" 뱃지, 아직 없는
  // 역할은 "분석 중" 캐릭터로 표시 — latest.json의 roles 키 존재 여부로 판정.
  const roleStates = {};
  ROLE_ORDER.forEach(key => {
    roleStates[key] = d.index.roles?.[key] ? 'done' : 'working';
  });
  renderOffice(roleStates);

  // 회차 선택 드롭다운: 최신 회차를 기본값으로, 과거 회차는 이력 API에서 받아온다.
  const sel = document.getElementById('round-select');
  const wasEmpty = sel.options.length === 0;
  if (wasEmpty) {
    sel.innerHTML = `<option value="__latest__">최신 (${d.index.generated_at || '-'})</option>`;
    try {
      const histRes = await fetch('/api/analysis/history');
      const hist = await histRes.json();
      for (const ts of (hist.timestamps || [])) {
        if (ts === d.index.generated_at) continue;  // 최신은 이미 위에 있음
        const opt = document.createElement('option');
        opt.value = ts;
        opt.textContent = ts;
        sel.appendChild(opt);
      }
    } catch (e) { /* 이력 조회 실패해도 최신 회차는 계속 보여줌 */ }
  }

  // 지금 "최신"이 선택된 상태일 때만 자동 갱신 내용을 반영 (과거 회차를 보고 있으면 안 덮어씀)
  if (sel.value === '__latest__' || wasEmpty) {
    sel.value = '__latest__';
    renderRound(d.reports, d.index.roles);
  }
}
const VERIFY_LABELS = {
  duplicates: '중복 거래',
  qty_anomalies: '보유량 초과 매도/청산',
  reconciliation_issues: '최종 상태 대조 불일치',
  stop_loss_issues: '손절/강제청산 reason 임계값 불일치',
};

function renderVerifyIssueList(items, label) {
  if (!items || !items.length) return '';
  const rows = items.slice(0, 20).map(it =>
    `<div style="padding:4px 0; border-bottom:1px solid #22252c; font-family:monospace; font-size:12px; color:#d1d5db;">${JSON.stringify(it)}</div>`
  ).join('');
  return `<div style="margin-top:10px;"><div style="color:#f87171; font-size:13px; font-weight:600;">⚠ ${label} (${items.length}건)</div>${rows}</div>`;
}

function renderVerify(data) {
  const mi = data.model_info || {};
  document.getElementById('model-info-card').innerHTML = `
    <div style="color:#d1d5db; font-size:13px; line-height:1.8;">
      종류: ${mi.architecture || '-'} (hidden=${mi.hidden_size ?? '-'}, layers=${mi.num_layers ?? '-'})<br>
      입력 시퀀스 길이: 과거 ${mi.seq_len_minutes ?? '-'}분<br>
      입력 피처(${mi.n_features ?? '-'}개): ${(mi.feature_cols || []).join(', ')}<br>
      <span style="color:#6b7280; font-size:12px;">※ 코드에 고정된 아키텍처 정보. 실제 학습 시각/정확도 추이는 위 "모의투자" 탭의 "LSTM 모델 학습 기록" 표 참고.</span>
    </div>`;

  const resultsEl = document.getElementById('verify-results');
  resultsEl.innerHTML = '';
  for (const r of (data.results || [])) {
    if (!r.found) {
      resultsEl.innerHTML += `<div class="card" style="margin-bottom:10px;"><h3>${r.key}</h3><div style="color:#9aa0a6;">${r.note}</div></div>`;
      continue;
    }
    const badgeHtml = r.ok
      ? `<span class="pnl-pos" style="font-size:13px;">✓ 이상 없음</span>`
      : `<span class="pnl-neg" style="font-size:13px;">⚠ 확인 필요</span>`;
    let issuesHtml = '';
    for (const field of ['duplicates', 'qty_anomalies', 'reconciliation_issues', 'stop_loss_issues']) {
      issuesHtml += renderVerifyIssueList(r[field], VERIFY_LABELS[field]);
    }
    if (r.pnl_jump_flags && r.pnl_jump_flags.length) {
      issuesHtml += renderVerifyIssueList(r.pnl_jump_flags, '수익률 급변 구간(버그 확정 아님, 참고용)');
    }
    resultsEl.innerHTML += `
      <div class="card" style="margin-bottom:10px;">
        <h3>${r.strategy} <span style="color:#9aa0a6; font-weight:400; font-size:12px;">(${r.variant === 'reset' ? '리셋' : '누적'})</span> ${badgeHtml}</h3>
        <div style="color:#9aa0a6; font-size:12px;">${r.scope_note}</div>
        ${issuesHtml}
      </div>`;
  }
  if (!(data.results || []).length) {
    resultsEl.innerHTML = '<div style="color:#9aa0a6;">검증할 포트폴리오가 아직 없습니다.</div>';
  }
}

async function loadVerify() {
  const statusEl = document.getElementById('verify-status');
  statusEl.innerText = '검증 중...';
  try {
    const res = await fetch('/api/verify');
    const d = await res.json();
    renderVerify(d);
    const okCount = (d.results || []).filter(r => r.found && r.ok).length;
    const totalCount = (d.results || []).filter(r => r.found).length;
    statusEl.innerText = `${totalCount}개 전략×모드 중 ${okCount}개 정상 — 거래 기록과 포트폴리오 문서 대조 기준 `
      + `(가격이 그 시각 실제 시세였는지는 별도 확인 필요)`;
  } catch (e) {
    statusEl.innerText = '검증 중 오류가 발생했습니다.';
  }
}

// 전체 코인 목록. 체크박스 렌더링과 "이미 보유 중" 비활성화 처리에 공용으로 사용.
const ALL_COINS = ['BTC', 'ETH', 'XRP', 'SOL', 'DOGE', 'ADA'];
let lastLiveConfig = null;  // 마지막으로 받은 실거래 설정(공개용, secret_key 없음)
let lastLivePositions = {}; // coin -> position(평단가 계산용 invested_krw/balance 등) — 그래프 평단가 라인에 사용

async function loadLiveStatus() {
  const runStatusEl = document.getElementById('live-run-status');
  const balanceEl = document.getElementById('live-balance-card');
  const positionsEl = document.getElementById('live-positions-card');
  const logEl = document.getElementById('live-log');
  try {
    const res = await fetch('/api/live/status');
    const d = await res.json();
    lastLiveConfig = d.config;
    // 그래프에서 코인별 평단가 라인을 그릴 때 쓰기 위해 전역에 저장
    lastLivePositions = {};
    (d.positions || []).forEach(p => { lastLivePositions[p.coin] = p; });

    // 실행 상태 표시
    if (d.config.running) {
      runStatusEl.innerHTML = `<span style="color:#4ade80;">● 실행 중</span> — 시작: ${d.config.started_at ? new Date(d.config.started_at).toLocaleString() : '-'}`;
    } else {
      const reason = d.config.stop_reason ? ` (사유: ${d.config.stop_reason})` : '';
      runStatusEl.innerHTML = `<span style="color:#9aa0a6;">○ 정지됨</span>${reason}`;
    }
    document.getElementById('live-start-btn').disabled = d.config.running;
    document.getElementById('live-stop-btn').disabled = !d.config.running;

    // 보유 중인 코인 집합을 미리 구해서 체크박스 렌더링 시 비활성화 처리
    const heldCoins = new Set((d.balance && d.balance.held_coins) || []);
    renderLiveCoinCheckboxes(d.config.allowed_coins || [], heldCoins);

    // 입력칸 기본값 채우기 (키는 보안상 비워둠 — "비워두면 기존 값 유지" 안내만 표시)
    document.getElementById('live-max-capital').value = d.config.max_capital_krw || '';
    document.getElementById('live-daily-loss-limit').value = d.config.daily_loss_limit_krw || '';

    // 잔고 표시
    if (d.balance) {
      const allowedSet2 = new Set(d.config.allowed_coins || []);
      const coinRows = Object.entries(d.balance.coins)
        .filter(([, v]) => v.balance > 0)
        .map(([c, v]) => {
          const base = `<div style="display:flex; align-items:center; gap:8px; margin-bottom:4px;">
            <span>${c}: ${v.balance} (평단 ${Math.round(v.avg_buy_price).toLocaleString()}원)</span>`;
          // 허용 목록에 있는 코인인데 봇이 거래를 못 하는(=봉이 산 걸로 인정 안 된) 잔고일 수 있으니
          // 실행 중이 아닐 때만 "이 잔고를 봉 투자금으로 인정" 버튼을 보여준다.
          const btn = (allowedSet2.has(c) && !d.config.running)
            ? `<button onclick="adoptLiveBalance('${c}')" style="background:#374151; color:#e6e6e6; border:1px solid #4b5563; border-radius:5px; padding:3px 8px; font-size:11px; cursor:pointer;">이 잔고를 봉 투자금으로 인정</button>`
            : '';
          return base + btn + '</div>';
        })
        .join('') || '<div style="color:#5b6472;">보유 코인 없음</div>';
      balanceEl.innerHTML = `<div style="font-size:15px; margin-bottom:8px;">KRW 현금: ${Math.round(d.balance.krw).toLocaleString()}원</div>${coinRows}`;
    } else if (d.balance_error) {
      balanceEl.innerHTML = `<span style="color:#f87171;">잔고 조회 실패: ${d.balance_error}</span>`;
    } else {
      balanceEl.innerHTML = `<span style="color:#9aa0a6;">API 키를 설정하면 실제 잔고가 여기 표시됩니다.</span>`;
    }

    logEl.textContent = (d.recent_log && d.recent_log.length) ? d.recent_log.join(String.fromCharCode(10)) : '(아직 로그 없음)';

    // 봉 포지션 카드
    const positions = d.positions || [];
    if (positions.length === 0) {
      positionsEl.innerHTML = '<span style="color:#9aa0a6;">봉이 보유 중인 포지션이 없습니다.</span>';
    } else {
      positionsEl.innerHTML = positions.map(p => {
        const avgPrice = p.balance > 0 ? (p.invested_krw / p.balance) : 0;
        const pnlKnown = p.pnl_krw !== null && p.pnl_krw !== undefined;
        const pnlColor = pnlKnown ? (p.pnl_krw >= 0 ? '#c84a4a' : '#3182f6') : '#9aa0a6';
        const pnlText = pnlKnown
          ? `${p.pnl_krw >= 0 ? '+' : ''}${Math.round(p.pnl_krw).toLocaleString()}원 (${p.pnl_pct >= 0 ? '+' : ''}${p.pnl_pct.toFixed(2)}%)`
          : '평가손익 계산 불가(현재가 조회 실패)';
        return `<div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid #2a2d35;">
          <span><b>${p.coin}</b> &nbsp;${p.balance} 개 &nbsp;평단 ${Math.round(avgPrice).toLocaleString()}원</span>
          <span style="color:${pnlColor}; font-weight:600;">${pnlText}</span>
        </div>`;
      }).join('');
    }
  } catch (e) {
    runStatusEl.innerText = '상태 조회 실패';
  }
}

function renderLiveCoinCheckboxes(allowedCoins, heldCoins) {
  const container = document.getElementById('live-coin-checkboxes');
  const allowedSet = new Set(allowedCoins);
  container.innerHTML = ALL_COINS.map(coin => {
    const isHeld = heldCoins.has(coin);
    const checked = allowedSet.has(coin) ? 'checked' : '';
    const disabled = isHeld ? 'disabled' : '';
    const label = isHeld ? `${coin} <span style="color:#f59e0b;font-size:11px;">(보유 중이라 제외)</span>` : coin;
    return `<label style="display:flex; align-items:center; gap:4px;">
      <input type="checkbox" class="live-coin-cb" value="${coin}" ${checked} ${disabled}>${label}
    </label>`;
  }).join('');
}

async function loadLiveChart() {
  const container = document.getElementById('live-charts');
  try {
    const res = await fetch('/api/live/chart');
    const d = await res.json();
    const coins = Object.keys(d.series || {});
    if (coins.length === 0) {
      container.innerHTML = '<div class="card" style="color:#9aa0a6;">거래 허용 코인을 설정하면 여기에 가격 그래프가 표시됩니다.</div>';
      return;
    }
    container.innerHTML = coins.map(coin => renderLiveCoinChart(coin, d.series[coin], (d.trades || {})[coin] || [])).join('');
  } catch (e) {
    container.innerHTML = '<div class="card" style="color:#f87171;">차트 데이터를 불러오지 못했습니다.</div>';
  }
}

// 외부 차트 라이브러리 없이 SVG로 직접 그린다 — 다른 탭(모의투자 등)도
// 빌드 도구 없는 순수 JS/SVG 패턴을 쓰고 있어 그 방식을 그대로 따름.
// 업비트 등 국내 거래소 관례를 따라 양봉(종가>=시가)은 빨강, 음봉은 파랑으로 표시.
const UP_COLOR = '#c84a4a';   // 업비트 양봉색(빨강 계열, 다크 배경에 맞게 톤 조정)
const DOWN_COLOR = '#3182f6'; // 업비트 음봉색(파랑 계열)

function renderLiveCoinChart(coin, s, trades) {
  const W = 780;
  const H_PRICE = 260, H_VOL = 70, GAP = 4;
  const H = H_PRICE + GAP + H_VOL;
  const PAD_L = 64, PAD_R = 15, PAD_T = 20, PAD_B = 10;
  const opens = s.open || [], highs = s.high || [], lows = s.low || [], closes = s.close || [], volumes = s.volume || [];
  const n = closes.length;
  if (n < 2) {
    return `<div class="card" style="margin-bottom:10px;"><b>${coin}</b> <span style="color:#9aa0a6;">캔들 데이터 부족</span></div>`;
  }

  const minP = Math.min(...lows), maxP = Math.max(...highs);
  const range = (maxP - minP) || 1;
  // 매수/매도 마커를 캔들 위/아래 바깥에 그릴 여유 공간을 가격축 범위에 더해준다
  const padRange = range * 0.12;
  const yMin = minP - padRange, yMax = maxP + padRange;
  const yAt = p => PAD_T + (1 - (p - yMin) / (yMax - yMin)) * (H_PRICE - PAD_T - PAD_B);

  const volTop = H_PRICE + GAP;
  const maxVol = Math.max(...volumes) || 1;
  const volH = p => (p / maxVol) * (H_VOL - 4); // 거래량 바 높이(패널 하단 기준)

  const plotW = W - PAD_L - PAD_R;
  const slot = plotW / n;                 // 캔들 하나가 차지하는 가로 폭
  const bodyW = Math.max(2, slot * 0.6);  // 캔들 몸통 폭(간격 40%는 비워둠 — 업비트 느낌)
  const xAt = i => PAD_L + slot * (i + 0.5); // 캔들 i의 중심 x좌표

  const candles = [];
  const volBars = [];
  for (let i = 0; i < n; i++) {
    const o = opens[i], h = highs[i], l = lows[i], c = closes[i];
    const up = c >= o;
    const color = up ? UP_COLOR : DOWN_COLOR;
    const x = xAt(i);
    const yHigh = yAt(h), yLow = yAt(l);
    const yOpen = yAt(o), yClose = yAt(c);
    const bodyTop = Math.min(yOpen, yClose);
    const bodyH = Math.max(1, Math.abs(yClose - yOpen)); // 시가=종가일 때도 최소 1px 보이게
    candles.push(
      `<line x1="${x}" y1="${yHigh}" x2="${x}" y2="${yLow}" stroke="${color}" stroke-width="1"/>` +
      `<rect x="${(x - bodyW / 2).toFixed(1)}" y="${bodyTop.toFixed(1)}" width="${bodyW.toFixed(1)}" height="${bodyH.toFixed(1)}" fill="${color}"/>`
    );
    const vh = volH(volumes[i] || 0);
    volBars.push(`<rect x="${(x - bodyW / 2).toFixed(1)}" y="${(volTop + H_VOL - 4 - vh).toFixed(1)}" width="${bodyW.toFixed(1)}" height="${Math.max(1, vh).toFixed(1)}" fill="${color}" opacity="0.7"/>`);
  }

  // 체결 시각(ISO 문자열)을 가장 가까운 캔들 인덱스로 매핑해서 x좌표를 정한다.
  // 캔들 시각 배열(s.t)은 오름차순이라고 가정(fetch_all_latest_candles가 그렇게 반환).
  const times = (s.t || []).map(t => new Date(t).getTime());
  const markers = trades.map(tr => {
    const tradeMs = new Date(tr.ts).getTime();
    let idx = 0, best = Infinity;
    for (let i = 0; i < times.length; i++) {
      const diff = Math.abs(times[i] - tradeMs);
      if (diff < best) { best = diff; idx = i; }
    }
    const x = xAt(idx);
    const isBuy = tr.side === 'BUY';
    // 캔들의 고가/저가 바깥에 마커를 찍어서 캔들 몸통과 겹치지 않게 함 — "어디서
    // 매수했는지 보기 힘들다"는 피드백 반영, 화살표를 크고 또렷하게.
    const y = isBuy ? yAt(lows[idx]) + 14 : yAt(highs[idx]) - 14;
    const color = isBuy ? '#22c55e' : '#ef4444';
    const label = `${isBuy ? '매수' : '매도'} ${Math.round(tr.amount_krw).toLocaleString()}원 @ ${Math.round(tr.price).toLocaleString()}원`;
    const arrow = isBuy
      ? `<path d="M ${x} ${y+11} L ${x-8} ${y-3} L ${x+8} ${y-3} Z" fill="${color}" stroke="#0b0d12" stroke-width="1"><title>${label}</title></path>`
      : `<path d="M ${x} ${y-11} L ${x-8} ${y+3} L ${x+8} ${y+3} Z" fill="${color}" stroke="#0b0d12" stroke-width="1"><title>${label}</title></path>`;
    return arrow;
  }).join('');

  // 봉이 보유 중인 포지션의 평단가를 가로 점선으로 표시 — "어디서 샀는지"를
  // 캔들 전체에 걸쳐 한눈에 보여준다(개별 매수 화살표와 별개로, 평균 매입 라인).
  const pos = lastLivePositions[coin];
  let avgLine = '';
  if (pos && pos.balance > 0) {
    const avgPrice = pos.invested_krw / pos.balance;
    if (avgPrice >= yMin && avgPrice <= yMax) {
      const y = yAt(avgPrice);
      avgLine = `<line x1="${PAD_L}" y1="${y.toFixed(1)}" x2="${W - PAD_R}" y2="${y.toFixed(1)}" stroke="#fbbf24" stroke-width="1" stroke-dasharray="4,3"/>` +
                 `<text x="${W - PAD_R - 2}" y="${(y - 3).toFixed(1)}" fill="#fbbf24" font-size="10" text-anchor="end">평단 ${Math.round(avgPrice).toLocaleString()}</text>`;
    }
  }

  const lastOpen = opens[n - 1], lastHigh = highs[n - 1], lastLow = lows[n - 1], lastClose = closes[n - 1];
  const prevClose = closes[n - 2];
  const chgPct = ((lastClose - prevClose) / prevClose * 100);
  const chgColor = chgPct >= 0 ? UP_COLOR : DOWN_COLOR;
  const fmt = v => v >= 1000 ? Math.round(v).toLocaleString() : v.toFixed(2);

  // 가격축 그리드 라인 4개 (업비트처럼 격자 느낌)
  const gridLines = [0, 0.25, 0.5, 0.75, 1].map(f => {
    const y = PAD_T + f * (H_PRICE - PAD_T - PAD_B);
    const price = yMax - f * (yMax - yMin);
    return `<line x1="${PAD_L}" y1="${y.toFixed(1)}" x2="${W - PAD_R}" y2="${y.toFixed(1)}" stroke="#262a33" stroke-width="1"/>` +
           `<text x="2" y="${(y + 4).toFixed(1)}" fill="#9aa0a6" font-size="10">${Math.round(price).toLocaleString()}</text>`;
  }).join('');

  return `<div class="card" style="margin-bottom:10px; background:#15171c;">
    <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:4px; flex-wrap:wrap; gap:6px;">
      <span>
        <b>${coin}/KRW</b>&nbsp;&nbsp;
        <span style="color:#9aa0a6; font-size:12px;">시</span> ${fmt(lastOpen)}
        <span style="color:#9aa0a6; font-size:12px;"> 고</span> ${fmt(lastHigh)}
        <span style="color:#9aa0a6; font-size:12px;"> 저</span> ${fmt(lastLow)}
        <span style="color:#9aa0a6; font-size:12px;"> 종</span> ${fmt(lastClose)}
      </span>
      <span style="color:${chgColor}; font-size:13px; font-weight:600;">${fmt(lastClose)}원 (${chgPct >= 0 ? '+' : ''}${chgPct.toFixed(2)}%)</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block;">
      ${gridLines}
      ${candles.join('')}
      ${avgLine}
      ${markers}
      <line x1="${PAD_L}" y1="${volTop}" x2="${W - PAD_R}" y2="${volTop}" stroke="#262a33" stroke-width="1"/>
      <text x="2" y="${volTop + 10}" fill="#9aa0a6" font-size="10">거래량</text>
      ${volBars.join('')}
    </svg>
    <div style="font-size:11px; color:#9aa0a6; margin-top:2px;">
      <span style="color:${UP_COLOR};">■</span> 양봉&nbsp;&nbsp;<span style="color:${DOWN_COLOR};">■</span> 음봉&nbsp;&nbsp;
      <span style="color:#22c55e;">▲</span> 봉 매수&nbsp;&nbsp;<span style="color:#ef4444;">▼</span> 봉 매도&nbsp;&nbsp;
      <span style="color:#fbbf24;">┄</span> 봉 평단가
    </div>
  </div>`;
}

async function saveLiveConfig() {
  const msgEl = document.getElementById('live-config-msg');
  const selectedCoins = Array.from(document.querySelectorAll('.live-coin-cb:checked')).map(el => el.value);
  const body = {
    access_key: document.getElementById('live-access-key').value.trim(),
    secret_key: document.getElementById('live-secret-key').value.trim(),
    max_capital_krw: parseFloat(document.getElementById('live-max-capital').value) || 0,
    daily_loss_limit_krw: parseFloat(document.getElementById('live-daily-loss-limit').value) || 0,
    allowed_coins: selectedCoins,
  };
  msgEl.innerText = '저장 중...';
  try {
    const res = await fetch('/api/live/config', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const d = await res.json();
    if (!res.ok) {
      msgEl.innerText = `저장 실패: ${d.error || '알 수 없는 오류'}`;
      return;
    }
    msgEl.innerText = '저장됨';
    document.getElementById('live-access-key').value = '';
    document.getElementById('live-secret-key').value = '';
    await loadLiveStatus();
  } catch (e) {
    msgEl.innerText = '저장 중 네트워크 오류';
  }
}

async function startLiveTrading() {
  const msgEl = document.getElementById('live-action-msg');
  if (!confirm('실제 업비트 계좌로 자동매매를 시작합니다. 설정한 가용 금액 한도 내에서 실제 돈이 거래됩니다. 계속할까요?')) return;
  msgEl.innerText = '시작 중...';
  try {
    const res = await fetch('/api/live/start', { method: 'POST' });
    const d = await res.json();
    msgEl.innerText = res.ok ? '시작됨' : `시작 실패: ${d.error || ''}`;
    await loadLiveStatus();
  } catch (e) {
    msgEl.innerText = '시작 중 네트워크 오류';
  }
}

async function stopLiveTrading() {
  const msgEl = document.getElementById('live-action-msg');
  msgEl.innerText = '정지 중...';
  try {
    const res = await fetch('/api/live/stop', { method: 'POST' });
    const d = await res.json();
    msgEl.innerText = res.ok ? (d.note || '정지됨') : `정지 실패: ${d.error || ''}`;
    await loadLiveStatus();
  } catch (e) {
    msgEl.innerText = '정지 중 네트워크 오류';
  }
}

async function adoptLiveBalance(coin) {
  const msgEl = document.getElementById('live-action-msg');
  if (!confirm(`${coin}의 현재 보유 수량 전체를 봉 투자금으로 인정합니다. 이후 봉이 이 코인을 자유롭게 매수/매도할 수 있게 됩니다. 계속할까요?`)) return;
  msgEl.innerText = `${coin} 인정 처리 중...`;
  try {
    const res = await fetch('/api/live/adopt_balance', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({coin}),
    });
    const d = await res.json();
    msgEl.innerText = res.ok ? d.note : `실패: ${d.error || ''}`;
    await loadLiveStatus();
  } catch (e) {
    msgEl.innerText = '네트워크 오류';
  }
}

// ===== 바이낸스(USDT-M 선물) 탭 =====
let lastBinancePositions = {}; // coin -> position(진입가/레버리지 등) — 그래프 진입가 라인에 사용

async function loadBinanceStatus() {
  const runStatusEl = document.getElementById('bn-run-status');
  const balanceEl = document.getElementById('bn-balance-card');
  const positionsEl = document.getElementById('bn-positions-card');
  const logEl = document.getElementById('bn-log');
  try {
    const res = await fetch('/api/binance/status');
    const d = await res.json();
    lastBinancePositions = {};
    (d.positions || []).forEach(p => { lastBinancePositions[p.coin] = p; });

    if (d.config.running) {
      runStatusEl.innerHTML = `<span style="color:#4ade80;">● 실행 중</span> — 시작: ${d.config.started_at ? new Date(d.config.started_at).toLocaleString() : '-'} &nbsp;레버리지 ${d.config.leverage}배`;
    } else {
      const reason = d.config.stop_reason ? ` (사유: ${d.config.stop_reason})` : '';
      runStatusEl.innerHTML = `<span style="color:#9aa0a6;">○ 정지됨</span>${reason} &nbsp;(자동 손절 감시는 포지션이 남아있는 한 계속 작동)`;
    }
    document.getElementById('bn-start-btn').disabled = d.config.running;
    document.getElementById('bn-stop-btn').disabled = !d.config.running;

    const heldCoins = new Set((d.balance && d.balance.held_coins) || []);
    renderBinanceCoinCheckboxes(d.config.allowed_coins || [], heldCoins);

    document.getElementById('bn-max-capital').value = d.config.max_capital_usdt || '';
    document.getElementById('bn-daily-loss-limit').value = d.config.daily_loss_limit_usdt || '';
    document.getElementById('bn-stop-loss-pct').value = d.config.stop_loss_pct || '';
    document.getElementById('bn-leverage').value = String(d.config.leverage || 1);

    if (d.balance) {
      const allowedSet4 = new Set(d.config.allowed_coins || []);
      const managedCoins = new Set((d.positions || []).map(p => p.coin));
      // 허용 목록에 있고 실제 포지션도 열려있지만, 봉이 아직 "인정"하지 않은(=managed
      // 안 된) 코인만 골라 인정 버튼을 보여준다 — 업비트 탭의 "봉 투자금으로 인정"과 동일한 역할.
      const unmanagedRows = (d.balance.held_coins || [])
        .filter(c => allowedSet4.has(c) && !managedCoins.has(c) && !d.config.running)
        .map(c => `<div style="display:flex; align-items:center; gap:8px; margin-top:6px;">
          <span style="color:#f59e0b; font-size:12px;">${c}: 포지션이 열려있지만 봉이 관리하지 않음</span>
          <button onclick="adoptBinancePosition('${c}')" style="background:#374151; color:#e6e6e6; border:1px solid #4b5563; border-radius:5px; padding:3px 8px; font-size:11px; cursor:pointer;">이 포지션을 봉 투자금으로 인정</button>
        </div>`).join('');
      balanceEl.innerHTML = `<div style="font-size:15px;">USDT 가용잔고: ${d.balance.usdt.toLocaleString(undefined, {maximumFractionDigits: 2})} USDT</div>${unmanagedRows}`;
    } else if (d.balance_error) {
      balanceEl.innerHTML = `<span style="color:#f87171;">잔고 조회 실패: ${d.balance_error}</span>`;
    } else {
      balanceEl.innerHTML = `<span style="color:#9aa0a6;">API 키를 설정하면 실제 잔고가 여기 표시됩니다.</span>`;
    }

    logEl.textContent = (d.recent_log && d.recent_log.length) ? d.recent_log.join(String.fromCharCode(10)) : '(아직 로그 없음)';

    const positions = d.positions || [];
    if (positions.length === 0) {
      positionsEl.innerHTML = '<span style="color:#9aa0a6;">봉이 보유 중인 포지션이 없습니다.</span>';
    } else {
      const allowedSet3 = new Set(d.config.allowed_coins || []);
      positionsEl.innerHTML = positions.map(p => {
        const sideColor = p.side === 'LONG' ? '#22c55e' : '#f87171';
        const sideLabel = p.side === 'LONG' ? '롱' : '숏';
        const pnlColor = p.pnl_usdt >= 0 ? '#22c55e' : '#f87171';
        const pnlText = `${p.pnl_usdt >= 0 ? '+' : ''}${p.pnl_usdt.toFixed(2)} USDT (${p.pnl_pct >= 0 ? '+' : ''}${p.pnl_pct.toFixed(2)}%)`;
        const stopText = p.stop_loss_price ? `자동손절가 ${p.stop_loss_price.toFixed(2)}` : '';
        const liqText = p.liquidation_price ? `청산가 ${p.liquidation_price.toFixed(2)}` : '';
        return `<div style="padding:6px 0; border-bottom:1px solid #2a2d35;">
          <div style="display:flex; justify-content:space-between;">
            <span><b>${p.coin}</b> <span style="color:${sideColor};font-weight:600;">${sideLabel}</span> &nbsp;${p.amt} 개 &nbsp;${p.leverage}배 &nbsp;진입가 ${p.entry_price.toLocaleString(undefined,{maximumFractionDigits:2})}</span>
            <span style="color:${pnlColor}; font-weight:600;">${pnlText}</span>
          </div>
          <div style="font-size:11px; color:#9aa0a6; margin-top:2px;">증거금 ${p.margin_usdt.toFixed(2)} USDT &nbsp;${stopText} &nbsp;${liqText}</div>
        </div>`;
      }).join('');
    }
  } catch (e) {
    runStatusEl.innerText = '상태 조회 실패';
  }
}

function renderBinanceCoinCheckboxes(allowedCoins, heldCoins) {
  const container = document.getElementById('bn-coin-checkboxes');
  const allowedSet = new Set(allowedCoins);
  container.innerHTML = ALL_COINS.map(coin => {
    const isHeld = heldCoins.has(coin);
    const checked = allowedSet.has(coin) ? 'checked' : '';
    const disabled = isHeld ? 'disabled' : '';
    const label = isHeld ? `${coin} <span style="color:#f59e0b;font-size:11px;">(포지션 보유 중이라 제외)</span>` : coin;
    return `<label style="display:flex; align-items:center; gap:4px;">
      <input type="checkbox" class="bn-coin-cb" value="${coin}" ${checked} ${disabled}>${label}
    </label>`;
  }).join('');
}

async function loadBinanceChart() {
  const container = document.getElementById('bn-charts');
  try {
    const res = await fetch('/api/binance/chart');
    const d = await res.json();
    const coins = Object.keys(d.series || {});
    if (coins.length === 0) {
      container.innerHTML = '<div class="card" style="color:#9aa0a6;">거래 허용 코인을 설정하면 여기에 가격 그래프가 표시됩니다.</div>';
      return;
    }
    container.innerHTML = coins.map(coin => renderBinanceCoinChart(coin, d.series[coin], (d.trades || {})[coin] || [])).join('');
  } catch (e) {
    container.innerHTML = '<div class="card" style="color:#f87171;">차트 데이터를 불러오지 못했습니다.</div>';
  }
}

// 업비트 탭의 renderLiveCoinChart와 거의 동일한 구조(캔들+거래량+마커)지만,
// 매수/매도 대신 롱/숏 진입·청산을 표시하고, 평단가 라인 대신 진입가 라인을 그린다.
function renderBinanceCoinChart(coin, s, trades) {
  const W = 780;
  const H_PRICE = 260, H_VOL = 70, GAP = 4;
  const H = H_PRICE + GAP + H_VOL;
  const PAD_L = 64, PAD_R = 15, PAD_T = 20, PAD_B = 10;
  const opens = s.open || [], highs = s.high || [], lows = s.low || [], closes = s.close || [], volumes = s.volume || [];
  const n = closes.length;
  if (n < 2) {
    return `<div class="card" style="margin-bottom:10px;"><b>${coin}</b> <span style="color:#9aa0a6;">캔들 데이터 부족</span></div>`;
  }

  const minP = Math.min(...lows), maxP = Math.max(...highs);
  const range = (maxP - minP) || 1;
  const padRange = range * 0.12;
  const yMin = minP - padRange, yMax = maxP + padRange;
  const yAt = p => PAD_T + (1 - (p - yMin) / (yMax - yMin)) * (H_PRICE - PAD_T - PAD_B);

  const volTop = H_PRICE + GAP;
  const maxVol = Math.max(...volumes) || 1;
  const volH = p => (p / maxVol) * (H_VOL - 4);

  const plotW = W - PAD_L - PAD_R;
  const slot = plotW / n;
  const bodyW = Math.max(2, slot * 0.6);
  const xAt = i => PAD_L + slot * (i + 0.5);

  const candles = [];
  const volBars = [];
  for (let i = 0; i < n; i++) {
    const o = opens[i], h = highs[i], l = lows[i], c = closes[i];
    const up = c >= o;
    const color = up ? UP_COLOR : DOWN_COLOR;
    const x = xAt(i);
    const yHigh = yAt(h), yLow = yAt(l);
    const yOpen = yAt(o), yClose = yAt(c);
    const bodyTop = Math.min(yOpen, yClose);
    const bodyH = Math.max(1, Math.abs(yClose - yOpen));
    candles.push(
      `<line x1="${x}" y1="${yHigh}" x2="${x}" y2="${yLow}" stroke="${color}" stroke-width="1"/>` +
      `<rect x="${(x - bodyW / 2).toFixed(1)}" y="${bodyTop.toFixed(1)}" width="${bodyW.toFixed(1)}" height="${bodyH.toFixed(1)}" fill="${color}"/>`
    );
    const vh = volH(volumes[i] || 0);
    volBars.push(`<rect x="${(x - bodyW / 2).toFixed(1)}" y="${(volTop + H_VOL - 4 - vh).toFixed(1)}" width="${bodyW.toFixed(1)}" height="${Math.max(1, vh).toFixed(1)}" fill="${color}" opacity="0.7"/>`);
  }

  const times = (s.t || []).map(t => new Date(t).getTime());
  const markers = trades.map(tr => {
    const tradeMs = new Date(tr.ts).getTime();
    let idx = 0, best = Infinity;
    for (let i = 0; i < times.length; i++) {
      const diff = Math.abs(times[i] - tradeMs);
      if (diff < best) { best = diff; idx = i; }
    }
    const x = xAt(idx);
    const isOpen = tr.action === 'OPEN';
    const isLong = tr.side === 'LONG';
    // 롱 진입/숏 청산은 "사는 방향"이라 아래쪽 초록 화살표, 숏 진입/롱 청산은
    // "파는 방향"이라 위쪽 빨강 화살표 — 업비트 탭의 매수/매도 색 규칙과 통일.
    const isBuyLike = (isOpen && isLong) || (!isOpen && !isLong);
    const y = isBuyLike ? yAt(lows[idx]) + 14 : yAt(highs[idx]) - 14;
    const color = isBuyLike ? '#22c55e' : '#ef4444';
    const actionLabel = tr.action === 'STOP_LOSS' ? '자동손절' : (isOpen ? '진입' : '청산');
    const sideLabel = isLong ? '롱' : '숏';
    const label = `${sideLabel} ${actionLabel} 증거금 ${Math.round(tr.margin_usdt).toLocaleString()} USDT @ ${tr.price.toFixed(2)}`;
    const arrow = isBuyLike
      ? `<path d="M ${x} ${y+11} L ${x-8} ${y-3} L ${x+8} ${y-3} Z" fill="${color}" stroke="#0b0d12" stroke-width="1"><title>${label}</title></path>`
      : `<path d="M ${x} ${y-11} L ${x-8} ${y+3} L ${x+8} ${y+3} Z" fill="${color}" stroke="#0b0d12" stroke-width="1"><title>${label}</title></path>`;
    return arrow;
  }).join('');

  // 봉이 보유 중인 포지션의 진입가 + 자동손절가를 가로 라인으로 표시
  const pos = lastBinancePositions[coin];
  let posLines = '';
  if (pos) {
    if (pos.entry_price >= yMin && pos.entry_price <= yMax) {
      const y = yAt(pos.entry_price);
      const sideLabel = pos.side === 'LONG' ? '롱' : '숏';
      posLines += `<line x1="${PAD_L}" y1="${y.toFixed(1)}" x2="${W - PAD_R}" y2="${y.toFixed(1)}" stroke="#fbbf24" stroke-width="1" stroke-dasharray="4,3"/>` +
                  `<text x="${W - PAD_R - 2}" y="${(y - 3).toFixed(1)}" fill="#fbbf24" font-size="10" text-anchor="end">${sideLabel} 진입가 ${pos.entry_price.toFixed(2)}</text>`;
    }
    if (pos.stop_loss_price && pos.stop_loss_price >= yMin && pos.stop_loss_price <= yMax) {
      const y = yAt(pos.stop_loss_price);
      posLines += `<line x1="${PAD_L}" y1="${y.toFixed(1)}" x2="${W - PAD_R}" y2="${y.toFixed(1)}" stroke="#f87171" stroke-width="1" stroke-dasharray="2,3"/>` +
                  `<text x="${PAD_L + 2}" y="${(y - 3).toFixed(1)}" fill="#f87171" font-size="10">자동손절 ${pos.stop_loss_price.toFixed(2)}</text>`;
    }
  }

  const lastOpen = opens[n - 1], lastHigh = highs[n - 1], lastLow = lows[n - 1], lastClose = closes[n - 1];
  const prevClose = closes[n - 2];
  const chgPct = ((lastClose - prevClose) / prevClose * 100);
  const chgColor = chgPct >= 0 ? UP_COLOR : DOWN_COLOR;
  const fmt = v => v >= 1000 ? Math.round(v).toLocaleString() : v.toFixed(2);

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map(f => {
    const y = PAD_T + f * (H_PRICE - PAD_T - PAD_B);
    const price = yMax - f * (yMax - yMin);
    return `<line x1="${PAD_L}" y1="${y.toFixed(1)}" x2="${W - PAD_R}" y2="${y.toFixed(1)}" stroke="#262a33" stroke-width="1"/>` +
           `<text x="2" y="${(y + 4).toFixed(1)}" fill="#9aa0a6" font-size="10">${Math.round(price).toLocaleString()}</text>`;
  }).join('');

  return `<div class="card" style="margin-bottom:10px; background:#15171c;">
    <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:4px; flex-wrap:wrap; gap:6px;">
      <span>
        <b>${coin}/USDT (선물)</b>&nbsp;&nbsp;
        <span style="color:#9aa0a6; font-size:12px;">시</span> ${fmt(lastOpen)}
        <span style="color:#9aa0a6; font-size:12px;"> 고</span> ${fmt(lastHigh)}
        <span style="color:#9aa0a6; font-size:12px;"> 저</span> ${fmt(lastLow)}
        <span style="color:#9aa0a6; font-size:12px;"> 종</span> ${fmt(lastClose)}
      </span>
      <span style="color:${chgColor}; font-size:13px; font-weight:600;">${fmt(lastClose)} (${chgPct >= 0 ? '+' : ''}${chgPct.toFixed(2)}%)</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block;">
      ${gridLines}
      ${candles.join('')}
      ${posLines}
      ${markers}
      <line x1="${PAD_L}" y1="${volTop}" x2="${W - PAD_R}" y2="${volTop}" stroke="#262a33" stroke-width="1"/>
      <text x="2" y="${volTop + 10}" fill="#9aa0a6" font-size="10">거래량</text>
      ${volBars.join('')}
    </svg>
    <div style="font-size:11px; color:#9aa0a6; margin-top:2px;">
      <span style="color:${UP_COLOR};">■</span> 양봉&nbsp;&nbsp;<span style="color:${DOWN_COLOR};">■</span> 음봉&nbsp;&nbsp;
      <span style="color:#22c55e;">▲</span> 롱 진입/숏 청산&nbsp;&nbsp;<span style="color:#ef4444;">▼</span> 숏 진입/롱 청산&nbsp;&nbsp;
      <span style="color:#fbbf24;">┄</span> 진입가&nbsp;&nbsp;<span style="color:#f87171;">┄</span> 자동손절가
    </div>
  </div>`;
}

async function saveBinanceConfig() {
  const msgEl = document.getElementById('bn-config-msg');
  const selectedCoins = Array.from(document.querySelectorAll('.bn-coin-cb:checked')).map(el => el.value);
  const body = {
    api_key: document.getElementById('bn-api-key').value.trim(),
    api_secret: document.getElementById('bn-api-secret').value.trim(),
    max_capital_usdt: parseFloat(document.getElementById('bn-max-capital').value) || 0,
    leverage: parseInt(document.getElementById('bn-leverage').value, 10) || 1,
    daily_loss_limit_usdt: parseFloat(document.getElementById('bn-daily-loss-limit').value) || 0,
    stop_loss_pct: parseFloat(document.getElementById('bn-stop-loss-pct').value) || 0,
    allowed_coins: selectedCoins,
  };
  msgEl.innerText = '저장 중...';
  try {
    const res = await fetch('/api/binance/config', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const d = await res.json();
    if (!res.ok) {
      msgEl.innerText = `저장 실패: ${d.error || '알 수 없는 오류'}`;
      return;
    }
    msgEl.innerText = '저장됨';
    document.getElementById('bn-api-key').value = '';
    document.getElementById('bn-api-secret').value = '';
    await loadBinanceStatus();
  } catch (e) {
    msgEl.innerText = '저장 중 네트워크 오류';
  }
}

async function startBinanceTrading() {
  const msgEl = document.getElementById('bn-action-msg');
  if (!confirm('실제 바이낸스 선물 계좌로 자동매매를 시작합니다. 레버리지와 롱/숏 포지션이 걸린 실제 돈이 거래됩니다. 계속할까요?')) return;
  msgEl.innerText = '시작 중...';
  try {
    const res = await fetch('/api/binance/start', { method: 'POST' });
    const d = await res.json();
    msgEl.innerText = res.ok ? '시작됨' : `시작 실패: ${d.error || ''}`;
    await loadBinanceStatus();
  } catch (e) {
    msgEl.innerText = '시작 중 네트워크 오류';
  }
}

async function stopBinanceTrading() {
  const msgEl = document.getElementById('bn-action-msg');
  msgEl.innerText = '정지 중...';
  try {
    const res = await fetch('/api/binance/stop', { method: 'POST' });
    const d = await res.json();
    msgEl.innerText = res.ok ? (d.note || '정지됨') : `정지 실패: ${d.error || ''}`;
    await loadBinanceStatus();
  } catch (e) {
    msgEl.innerText = '정지 중 네트워크 오류';
  }
}

async function adoptBinancePosition(coin) {
  const msgEl = document.getElementById('bn-action-msg');
  if (!confirm(`${coin}의 현재 포지션 전체를 봉 투자금으로 인정합니다. 이후 봉이 이 포지션을 관리(반대 신호 청산, 자동 손절 포함)합니다. 계속할까요?`)) return;
  msgEl.innerText = `${coin} 인정 처리 중...`;
  try {
    const res = await fetch('/api/binance/adopt_position', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({coin}),
    });
    const d = await res.json();
    msgEl.innerText = res.ok ? d.note : `실패: ${d.error || ''}`;
    await loadBinanceStatus();
  } catch (e) {
    msgEl.innerText = '네트워크 오류';
  }
}

async function load() {
  const res = await fetch('/api/data');
  const d = await res.json();
  const dbSizeLabel = d.db_size_mb !== undefined ? ` | DB 크기: ${d.db_size_mb}MB` : '';
  document.getElementById('status').innerText =
    `마지막 갱신: ${d.meta?.last_run_at || '-'} | 현재가 BTC=${Math.round(d.meta?.prices_krw?.BTC || 0).toLocaleString()}원${dbSizeLabel}`;

  lastProgress = d.progress || {};
  tickProgressDisplay();
  renderDbErrorBanner(d.last_db_error);
  renderNearCapBanner(d.confidence_stats);
  renderLstmStatusLine(d.lstm_status);

  lastFullData = d;
  renderCards('cards-reset', 'reset');
  renderCards('cards-cumulative', 'cumulative');
  renderFeeImpact();

  lastTradesData = d.trades;
  renderTrades();

  // d.trainings는 코인별로 시간순(과거->최신) 묶음 — 먼저 추이(▲▼)를 계산한 뒤
  // 화면엔 최신이 위로 오도록 뒤집어서 보여준다.
  const lastAccByCoin = {};
  const rowsHtml = [];
  for (const t of d.trainings) {
    const prev = lastAccByCoin[t.coin];
    lastAccByCoin[t.coin] = t.val_accuracy;
    let trend = '';
    if (prev !== undefined && t.val_accuracy !== null) {
      if (t.val_accuracy > prev) trend = '<span class="acc-up">▲</span>';
      else if (t.val_accuracy < prev) trend = '<span class="acc-down">▼</span>';
      else trend = '<span class="acc-flat">–</span>';
    }
    const acc = t.val_accuracy !== null ? (t.val_accuracy*100).toFixed(1) + '%' : '-';
    const period = (t.data_start && t.data_end) ? `${t.data_start.slice(0,10)}~${t.data_end.slice(0,10)}` : '-';
    rowsHtml.push(`<tr>
      <td>${(t.timestamp||'').slice(0,19).replace('T',' ')}</td>
      <td>${t.coin}</td>
      <td>${t.model_type === 'lstm_finetune' ? '추가학습' : '최초학습'}</td>
      <td>${period}</td>
      <td>${t.n_samples ?? '-'}</td>
      <td>${acc} ${trend}</td>
    </tr>`);
  }
  document.querySelector('#trainings tbody').innerHTML = rowsHtml.reverse().join('');

  const accRows = [...d.prediction_accuracy].sort((a,b) => (b.accuracy ?? -1) - (a.accuracy ?? -1));
  document.querySelector('#pred-acc tbody').innerHTML = accRows.map(a => {
    const accPct = a.accuracy !== null ? (a.accuracy*100).toFixed(1) + '%' : '아직 없음';
    const cls = a.accuracy === null ? '' : (a.accuracy >= 0.5 ? 'acc-up' : 'acc-down');
    return `<tr><td>${a.coin}</td><td>${a.total}</td><td>${a.correct}</td><td class="${cls}">${accPct}</td></tr>`;
  }).join('');

  const slRows = d.stop_loss_counts || [];
  document.querySelector('#stop-loss-counts tbody').innerHTML = slRows.length
    ? slRows.map(s => `<tr><td>${s.coin}</td><td>${s.stop_loss_count}</td><td>${s.liquidation_count}</td><td>${s.total_count}</td></tr>`).join('')
    : '<tr><td colspan="4" style="color:#9aa0a6;">아직 손절/강제청산 기록 없음</td></tr>';

  const simRows = d.simultaneous_stops || [];
  document.querySelector('#simultaneous-stops tbody').innerHTML = simRows.length
    ? simRows.map(s => `<tr><td>${s.minute.replace('T',' ')}</td><td>${s.strategy}</td><td>${s.coin_count}</td><td>${s.coins}</td></tr>`).join('')
    : '<tr><td colspan="4" style="color:#9aa0a6;">아직 동시다발 손절/강제청산 기록 없음</td></tr>';
}
load();
setInterval(load, 15000);
setInterval(tickProgressDisplay, 1000);  // "N초 전" 텍스트만 1초마다 갱신 (서버 재요청 없음)
// 분석팀 리포트는 1시간마다만 바뀌므로 5분 간격이면 충분 — 지금 분석팀 탭을
// 보고 있을 때만 갱신한다.
setInterval(() => {
  if (document.getElementById('tab-analysis').classList.contains('active')) loadAnalysis();
}, 5 * 60 * 1000);
// 원장 검증은 거래가 쌓일 때만 결과가 바뀌므로 분석팀 탭과 동일하게 5분 간격,
// 지금 이 탭을 보고 있을 때만 갱신한다.
setInterval(() => {
  if (document.getElementById('tab-verify').classList.contains('active')) loadVerify();
}, 5 * 60 * 1000);
// 실거래 탭은 실제 돈이 움직이는 화면이라 다른 탭보다 훨씬 자주(3초) 갱신한다.
// 보고 있을 때만 폴링해서, 안 보는 동안 불필요하게 업비트 API를 두드리지 않는다.
setInterval(() => {
  if (document.getElementById('tab-live').classList.contains('active')) {
    loadLiveStatus();
    loadLiveChart();
  }
}, 3000);
setInterval(() => {
  if (document.getElementById('tab-binance').classList.contains('active')) {
    loadBinanceStatus();
    loadBinanceChart();
  }
}, 3000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/api/analysis")
def api_analysis():
    """클라우드 6에이전트 분석팀이 GitHub에 커밋한 최신 코드 리뷰 리포트.
    로컬 trading.db는 전혀 건드리지 않는다 — GitHub raw 파일만 가져온다."""
    return jsonify(get_analysis_team_data())


@app.route("/api/analysis/history")
def api_analysis_history():
    """과거 전체 회차의 타임스탬프 목록 (최신순)."""
    return jsonify({"timestamps": get_analysis_history_timestamps()})


@app.route("/api/analysis/round/<timestamp>")
def api_analysis_round(timestamp: str):
    """특정 회차의 6개 역할 리포트 본문. timestamp 형식: YYYY-MM-DD_HHMM."""
    if not re.match(r"^\d{4}-\d{2}-\d{2}_\d{4}$", timestamp):
        return jsonify({"error": "잘못된 타임스탬프 형식"}), 400
    return jsonify({"timestamp": timestamp, "reports": get_analysis_round(timestamp)})


@app.route("/api/verify")
def api_verify():
    """거래 원장(trades) ↔ 포트폴리오 문서 정합성 검증 — verify_ledger.py의
    analyze_key()를 그대로 재사용한다(CLI와 대시보드가 서로 다른 로직을 갖지
    않도록 한 곳으로 모음). 읽기 전용 조회이며 trading.db를 수정하지 않는다.

    자동매매 AI(LSTM) 모델 구조 정보도 같이 내려준다 — 실제 학습 이력(시각,
    정확도 추이)은 이미 '모의투자' 탭의 "LSTM 모델 학습 기록" 표가 보여주므로,
    여기서는 코드에 고정된 아키텍처 설정(hidden/layers/피처 등)만 노출한다.
    LSTMClassifier의 실제 기본값을 하드코딩하지 않고 inspect로 직접 읽어서,
    나중에 그 기본값이 바뀌어도 이 라우트를 따로 고칠 필요가 없게 한다."""
    import inspect
    init_params = inspect.signature(lstm_model.LSTMClassifier.__init__).parameters

    # 아래 블록 안에서 list_all_keys(portfolios SELECT) -> 키마다 analyze_key
    # (portfolios SELECT -> trades SELECT)가 반복 순차 호출된다. main_loop.py가
    # 한 사이클 동안 set_portfolio+add_trades를 같은 트랜잭션에 담아 사이클
    # 끝에 한 번만 커밋하는데(main_loop.py 703~709행), consistent_read 없이는
    # 이 사이클 커밋과 겹칠 경우 "포트폴리오는 새 사이클 값, trades는 이전
    # 사이클까지"인 상태를 읽어 이 라우트 본연의 목적(원장 정합성 검증)에서
    # 오탐("불일치")을 만들 수 있다. /api/data(아래 api_data)엔 이미 같은
    # 이유로 적용돼 있던 패턴을 여기에도 동일하게 적용한다 (analysis_team
    # storage 리포트 2026-11-28_2221 발견점 #1, synthesizer Top3 #1).
    with storage.connect(consistent_read=True) as conn:
        keys = verify_ledger.list_all_keys(conn)
        results = [verify_ledger.analyze_key(conn, k) for k in keys]

    return jsonify({
        "results": results,
        "model_info": {
            "model_type": "lstm",
            "architecture": "단일 레이어 LSTM (PyTorch nn.LSTM 기반 자체 학습 모델 — 외부 사전학습 모델 아님)",
            "hidden_size": init_params["hidden"].default,
            "num_layers": init_params["layers"].default,
            "seq_len_minutes": lstm_model.SEQ_LEN,
            "n_features": lstm_model.N_FEATURES,
            "feature_cols": lstm_model.FEATURE_COLS,
        },
    })


@app.route("/api/data")
def api_data():
    # 이 블록 안에서 get_all_portfolios -> recent_trades -> model_training_history_by_coins
    # -> prediction_accuracy_by_coin -> stop_loss_counts_by_coin을 순차 호출한다.
    # main_loop.py가 사이클 커밋을 내는 순간 이 요청이 겹치면, consistent_read 없이는
    # 응답 안의 값들이 서로 다른 사이클 시점으로 섞여 보일 수 있다(analysis_team
    # storage 리포트 2026-11-23_0117 발견점 #1, synthesizer Top3 #3).
    with storage.connect(consistent_read=True) as conn:
        portfolios_raw = storage.get_all_portfolios(conn)
        meta = storage.get_meta(conn, "status") or {}
        progress = storage.get_meta(conn, "progress") or {}
        # main_loop.py가 1시간마다 집계하는 "MAX_TRADE_FRACTION 근처 고확신
        # 신호 비율" — 지금까지 run.log에만 남아 대시보드에서는 알 수 없었다
        # (analysis_team risk 리포트 2026-11-29_1818 구체적 제안 #1,
        # synthesizer Top3 #3). 순수 조회만 추가, 매매 판단에는 영향 없음.
        confidence_stats = storage.get_meta(conn, "confidence_stats") or {}
        # main_loop.py가 10분마다 집계하는 "평상시 사이클 소요시간(평균/최대)" —
        # 지금까지 run.log에만 남아, 사람이 사이클 지연 추세를 보려면 로그 파일을
        # 직접 열어야 했다. main_loop와 dashboard는 별도 프로세스라 메모리를
        # 공유하지 않으므로, main_loop가 같은 meta 테이블에 써둔 값을 그대로
        # 읽기만 한다 — 순수 조회라 매매 로직에는 영향 없음 (analysis_team
        # storage/execution 리포트 2026-12-01_0617 발견점 #4, synthesizer Top3 #3).
        cycle_elapsed_stats = storage.get_meta(conn, "cycle_elapsed_stats") or {}
        prices = meta.get("prices_krw", {})

        portfolios = []
        for name, doc in portfolios_raw.items():
            # name은 "<strategy>__reset" 또는 "<strategy>__cumulative" 형태.
            # 조립/역파싱 로직은 storage.parse_portfolio_key()로 통일 (옛 데이터나
            # 예상 밖의 키는 기존과 동일하게 (name, "cumulative")로 폴백한다 —
            # analysis_team 리포트 2026-11-16_1619_storage.md).
            strategy, mode = storage.parse_portfolio_key(name)
            # Portfolio.total_value_krw()를 그대로 재사용한다 — 예전엔 여기서
            # "cash_krw + qty*price"만 직접 더해서 숏 포지션의 마진/미실현손익이
            # 총 평가액에서 통째로 빠져있었다(숏을 들고 있는 전략의 pnl%가 실제보다
            # 낮게 보이는 버그). portfolio.py의 공식 계산식 하나로 통일한다.
            pf = portfolio.Portfolio.from_doc(doc)
            total = pf.total_value_krw(prices)
            initial = doc["initial_capital_krw"]
            pnl = (total / initial - 1.0) * 100
            # 코인 간 자금 이동이 없는 구조(portfolio.py 상단 docstring)라, 특히
            # cumulative 모드는 한 슬롯이 초반에 크게 손실나면 그 비중이 영구히
            # 줄어든 채 고정된다 — "장기 성과가 실제로 6개 코인에 분산된 결과인지,
            # 특정 1~2개 코인에만 좌우된 결과인지"를 pnl_pct/max_drawdown_pct만으로는
            # 구분할 수 없었다. slot_values_krw()는 DB에 저장하지 않고 호출 시점
            # 가격으로 즉석 계산만 하므로 배분/손절선에는 전혀 영향이 없다
            # (analysis_team risk 리포트 2026-11-22_1818 발견점 #4, 구체적 제안 #3).
            slot_values = pf.slot_values_krw(prices)

            slots = []
            # doc["slots"]의 원본 dict를 직접 읽지 않고 pf.slots(=CoinSlot 객체)를 쓴다.
            # 숏 관련 필드(short_qty 등)가 나중에 추가된 거라, 그 전에 저장된 실제
            # 운영 DB의 옛 포트폴리오 문서에는 이 키들이 아예 없을 수 있다 — dict를
            # 직접 인덱싱하면 KeyError가 나지만, CoinSlot 데이터클래스는 기본값
            # (0.0)이 있어서 Portfolio.from_doc()을 거치면 안전하게 채워진다.
            for coin, s in pf.slots.items():
                price = prices.get(coin)
                has_long = s.qty > 0
                has_short = s.short_qty > 0
                if has_long:
                    position = "long"
                    unreal_pnl_krw = s.qty * (price - s.avg_cost_krw) if price else None
                    unreal_pnl_pct = ((price / s.avg_cost_krw) - 1.0) * 100 if price and s.avg_cost_krw else None
                elif has_short:
                    position = "short"
                    unreal_pnl_krw = (s.short_avg_entry_krw - price) * s.short_qty if price else None
                    unreal_pnl_pct = ((s.short_avg_entry_krw / price) - 1.0) * 100 if price and s.short_avg_entry_krw else None
                else:
                    position = "none"
                    unreal_pnl_krw = None
                    unreal_pnl_pct = None
                slot_value = slot_values.get(coin, 0.0)
                slots.append({
                    "coin": coin,
                    "position": position,
                    "qty": s.qty,
                    "avg_cost_krw": s.avg_cost_krw,
                    "short_qty": s.short_qty,
                    "short_avg_entry_krw": s.short_avg_entry_krw,
                    "short_margin_krw": s.short_margin_krw,
                    "cash_krw": s.cash_krw,
                    "current_price_krw": price,
                    "leverage": portfolio.LEVERAGE if has_short else None,
                    "unrealized_pnl_krw": unreal_pnl_krw,
                    "unrealized_pnl_pct": unreal_pnl_pct,
                    "value_krw": slot_value,
                    "weight_pct": (slot_value / total * 100) if total else None,
                })

            portfolios.append({
                "strategy": strategy,
                "mode": mode,
                "total_value_krw": total,
                "initial_capital_krw": initial,
                "pnl_krw": total - initial,
                "pnl_pct": pnl,
                # 수익률만으로는 변동성이 큰 코인에 쏠린 전략이 우연히 좋은
                # 성과로만 보일 수 있어, 고점 대비 낙폭도 같이 노출한다
                # (analysis_team risk 리포트 2026-11-22_0918, synthesizer
                # Top3 #2 — portfolio.py의 peak_value_krw/max_drawdown_pct).
                "max_drawdown_pct": pf.max_drawdown_pct,
                # pnl_pct만으로 로스터를 비교하면 "변동성이 커서 우연히 수익률이
                # 높아 보이는" 전략이 좋아 보일 수 있다. max_drawdown_pct를 같이
                # 보여줘도 두 숫자를 머릿속으로 조합해야 해서, 리스크 대비 수익을
                # 한 숫자로 보여줄 지표(Calmar 비율류)가 없었다(analysis_team
                # risk 리포트 2026-11-23_0318 발견점 #4, synthesizer Top3 #3).
                # MDD가 거의 0인 초기 구간(0으로 나누기 방지)에는 분모를 1.0으로
                # 바닥을 둔다 — 순수 표시용 지표라 거래 로직/배분에는 영향 없음.
                # 계산식 자체는 그대로 두고, 여기 인라인으로 중복 구현돼 있던
                # 공식을 portfolio.Portfolio.calmar_like_score()로 옮겨 재사용한다
                # (위 total_value_krw()/slot_values_krw()와 같은 "공식 계산식
                # 하나로 통일" 원칙, analysis_team risk 리포트 2026-11-28_2318
                # 발견점 #3, 구체적 제안 #3, synthesizer Top3 #2).
                "calmar_ratio": pf.calmar_like_score(prices),
                # 장기 성과 저하가 "신호 품질 문제"인지 "수수료 누적 문제"인지
                # 구분할 지표가 없었다(analysis_team risk 리포트 2026-11-23_0117
                # 발견점 #4, synthesizer Top3 #2 — portfolio.py의
                # total_fees_krw). 이 필드 추가 이전 거래의 수수료는 소급
                # 집계되지 않으므로, 추가 시점 이후부터만 정확하다.
                "total_fees_krw": pf.total_fees_krw,
                "trade_count": doc.get("trade_count", 0),
                "created_at": doc.get("created_at"),
                "slots": slots,
            })

        trades = storage.recent_trades(conn, limit=200)
        for t in trades:
            # storage.parse_portfolio_key()가 유효하지 않은 키는 (원래 문자열,
            # "cumulative")로 폴백하므로, strategy를 그대로 덮어써도 기존
            # if/else 분기와 동일한 결과가 된다.
            strategy, mode = storage.parse_portfolio_key(t["strategy"])
            t["strategy"] = strategy
            t["mode"] = mode

        # 코인별 최근 10회, 화면엔 시간순(과거->최신)으로 묶어서 내려줘야
        # 프론트에서 "이전 대비 ▲▼" 추이 계산이 바로 된다.
        # 예전엔 코인마다 model_training_history()를 따로 호출해 쿼리가
        # 코인 수만큼 늘어났다 — prediction_accuracy_by_coin()과 동일한
        # 윈도우 함수 쿼리로 1번에 가져온다 (analysis_team storage 리포트
        # 2026-11-22_1418_storage.md 발견점 #1).
        trainings: list[dict] = []
        training_coins = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA"]
        trainings_by_coin = storage.model_training_history_by_coins(conn, training_coins, limit_per_coin=10)
        for coin in training_coins:
            trainings.extend(reversed(trainings_by_coin.get(coin, [])))  # 오래된 것 먼저

        # training_coins를 재사용해 함수 내부의 "SELECT DISTINCT coin" 풀스캔을
        # 건너뛴다 (analysis_team storage 리포트 2026-11-23_0017 발견점 #1,
        # synthesizer Top3 #1).
        # max_elapsed_sec=120: 정상 사이클(60초)의 2배를 넘겨 뒤늦게 확정된
        # 예측(LSTM 재학습 등으로 사이클이 멈췄던 구간)은 적중률 집계에서
        # 제외한다. elapsed_sec이 없는(이 컬럼 추가 전) 과거 행은 그대로
        # 포함되므로 기존에 쌓인 표본이 갑자기 줄지는 않는다 (analysis_team
        # storage 리포트 2026-12-01_1217 발견점 #1, synthesizer Top3 #2).
        prediction_accuracy = storage.prediction_accuracy_by_coin(
            conn, coins=training_coins, max_elapsed_sec=120)
        # 코인별 손절/강제청산 발생 횟수 — 변동성 큰 코인이 실제로 더 자주
        # 손절에 걸리는지 데이터로 확인하기 위한 참고용 집계. 트레이딩 로직은
        # 건드리지 않는다 (analysis_team risk 리포트 2026-11-22_0517 구체적
        # 제안 #2, synthesizer Top3 #3).
        stop_loss_counts = storage.stop_loss_counts_by_coin(conn)
        # "여러 코인이 한꺼번에 손절당하는 시장 전체 충격"을 보여주는 참고용
        # 집계 — 위 stop_loss_counts(코인별)와 달리 strategy+분 단위로 2개
        # 이상 코인이 동시에 손절/강제청산된 사례만 모은다. 트레이딩 로직은
        # 건드리지 않는다 (analysis_team risk 리포트 2026-11-22_1818 발견점 #3,
        # 구체적 제안 #1).
        simultaneous_stops = storage.simultaneous_stop_events(conn)

    # predictions/model_trainings 보관주기가 실제로 필요한 시점인지 판단할
    # 관측 지표 (analysis_team 리포트 2026-11-16_1619_storage.md 제안).
    # 스키마/데이터는 건드리지 않는 순수 조회이므로 connect() 블록 밖에서도 안전.
    db_size_mb = round(storage.db_file_size_mb(), 2)

    # 아래 둘은 trading.db가 아니라 로컬 파일/모델 디렉터리를 보는 것이라
    # 위 connect() 블록과 무관하게 항상 조회 가능 (DB가 잠겨 있어도 동작).
    last_db_error = get_last_db_error()
    lstm_status = get_lstm_model_status()

    return jsonify({"meta": meta, "progress": progress, "portfolios": portfolios,
                     "trades": trades, "trainings": trainings,
                     "prediction_accuracy": prediction_accuracy,
                     "stop_loss_counts": stop_loss_counts,
                     "simultaneous_stops": simultaneous_stops,
                     "db_size_mb": db_size_mb,
                     "last_db_error": last_db_error,
                     "confidence_stats": confidence_stats,
                     "cycle_elapsed_stats": cycle_elapsed_stats,
                     "lstm_status": lstm_status})


# ===== 실거래(업비트 연동) =====
# 이 섹션 전체는 "실제 돈"이 걸린 코드다. 수정 시 특히 주의:
# - 출금(withdraws) 관련 API는 여기서도, upbit_client.py에서도 절대 호출하지 않는다.
# - API 키는 /api/live/status 등 어떤 응답에도 평문으로 내려주지 않는다
#   (LiveTradingConfig.to_public_dict()가 secret_key를 제거하고 access_key를 마스킹).

_LIVE_TRADING_PROCESS: subprocess.Popen | None = None  # 이 dashboard.py 프로세스가 띄운 자식 프로세스 핸들


@app.route("/api/live/status")
def api_live_status():
    """실거래 설정 + 업비트 실제 잔고(연결 가능할 때만)를 함께 반환.
    API 키가 없거나 연결 실패해도 설정 자체는 보여줘야 하므로 분리해서 처리."""
    config = ltc.load_config()
    result = {"config": config.to_public_dict(), "balance": None, "balance_error": None}

    if config.has_credentials:
        try:
            client = upbit_client.UpbitClient(upbit_client.UpbitCredentials(config.access_key, config.secret_key))
            krw = client.get_krw_balance()
            coins = client.get_coin_balances()
            held_coins = sorted([c for c, v in coins.items() if v["balance"] > 0])
            result["balance"] = {"krw": krw, "coins": coins, "held_coins": held_coins}

            # 봉 포지션: "이 루프가 샀다고 인정된(invested_krw_by_coin에 투입금액이
            # 있는)" 코인만 대상으로, 실제 보유수량 x 현재가로 평가손익을 계산한다.
            # (단순 거래소 평단가가 아니라 "봉이 얼마를 투입해서 얼마가 됐는지"를
            # 보여줘야, 사용자가 직접 산 수동매매분과 혼동하지 않는다.)
            state = _load_live_state()
            invested_by_coin = state.get("invested_krw_by_coin", {})
            positions = []
            for coin, invested in invested_by_coin.items():
                if invested <= 0:
                    continue
                bal = coins.get(coin, {}).get("balance", 0)
                if bal <= 0:
                    continue
                try:
                    price = client.get_current_price(upbit_client.to_market_code(coin))
                except upbit_client.UpbitAPIError:
                    price = None
                current_value = bal * price if price is not None else None
                pnl_krw = (current_value - invested) if current_value is not None else None
                pnl_pct = (pnl_krw / invested * 100) if pnl_krw is not None and invested > 0 else None
                positions.append({
                    "coin": coin,
                    "balance": bal,
                    "invested_krw": invested,
                    "current_price": price,
                    "current_value_krw": current_value,
                    "pnl_krw": pnl_krw,
                    "pnl_pct": pnl_pct,
                })
            result["positions"] = positions
        except upbit_client.UpbitAPIError as e:
            result["balance_error"] = f"{e.name}: {e.message}"
        except Exception as e:
            result["balance_error"] = f"연결 실패: {e}"

    # 실거래 로그 마지막 몇 줄 (사용자가 Start 후 실제로 뭘 하고 있는지 바로 확인할 수 있게)
    log_path = Path(__file__).parent / "live_trading.log"
    result["recent_log"] = []
    if log_path.exists():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            result["recent_log"] = lines[-30:]
        except OSError:
            pass

    return jsonify(result)


@app.route("/api/live/chart")
def api_live_chart():
    """실거래 탭 그래프용: 허용 코인별 최근 가격 캔들 + 이 루프가 실행한 매수/매도 마커.
    잔고 조회(업비트 Private API, 레이트리밋 있음)는 안 하고 공개 시세(Public API)만
    쓰므로 /api/live/status보다 훨씬 자주(3초 간격) 불러도 부담이 적다."""
    config = ltc.load_config()
    coins = config.allowed_coins or []

    series = {}
    if coins:
        try:
            candles = data_fetcher.fetch_all_latest_candles(count=120)
        except Exception:
            candles = {}
        for coin in coins:
            df = candles.get(coin)
            if df is None or df.empty:
                continue
            series[coin] = {
                "t": [str(x) for x in df["open_time"].tolist()],
                "open": [float(x) for x in df["open"].tolist()],
                "high": [float(x) for x in df["high"].tolist()],
                "low": [float(x) for x in df["low"].tolist()],
                "close": [float(x) for x in df["close"].tolist()],
                "volume": [float(x) for x in df["volume"].tolist()],
            }

    trades_by_coin: dict[str, list] = {c: [] for c in coins}
    history_path = Path(__file__).parent / "live_trade_history.json"
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            for t in history:
                if t.get("coin") in trades_by_coin:
                    trades_by_coin[t["coin"]].append(t)
        except (json.JSONDecodeError, OSError):
            pass

    return jsonify({"series": series, "trades": trades_by_coin})


@app.route("/api/live/config", methods=["POST"])
def api_live_config_save():
    """설정 저장(API 키/가용금액/허용코인/일일손실한도). 실행 중(running=True)일 때는
    Stop부터 하라고 거부 — 돌고 있는 중에 한도나 허용코인을 바꾸면 사이클 중간에
    assumption이 바뀌어 예상 못한 동작이 나올 수 있어, 안전하게 멈춘 상태에서만 바꾸게 한다."""
    config = ltc.load_config()
    if config.running:
        return jsonify({"error": "실행 중에는 설정을 바꿀 수 없습니다. 먼저 정지(Stop)하세요."}), 400

    body = request.get_json(force=True, silent=True) or {}

    access_key = body.get("access_key", "").strip()
    secret_key = body.get("secret_key", "").strip()
    # 키는 "이미 저장된 값 유지"를 기본으로 — 매번 대시보드가 다시 입력받지 않아도 되게.
    # 다만 사용자가 명시적으로 지웠으면(빈 문자열) 지우는 걸 허용한다는 신호가 필요한데,
    # 여기서는 단순화를 위해 "입력값이 있으면 덮어쓰고, 없으면 기존 값 유지"로 처리.
    if access_key:
        config.access_key = access_key
    if secret_key:
        config.secret_key = secret_key

    try:
        config.max_capital_krw = max(0.0, float(body.get("max_capital_krw", config.max_capital_krw)))
        config.daily_loss_limit_krw = max(0.0, float(body.get("daily_loss_limit_krw", config.daily_loss_limit_krw)))
    except (TypeError, ValueError):
        return jsonify({"error": "금액은 숫자여야 합니다."}), 400

    requested_coins = body.get("allowed_coins")
    if requested_coins is not None:
        if not isinstance(requested_coins, list) or not all(isinstance(c, str) for c in requested_coins):
            return jsonify({"error": "allowed_coins는 문자열 리스트여야 합니다."}), 400
        # "미리 들어가 있는 코인은 건들면 안 됨" — 저장 시점에 실제 업비트 잔고를
        # 조회해서 보유 중인 코인은 강제로 제외한다. 키가 없거나 조회 실패하면
        # 안전한 쪽(아무것도 거르지 않고 그대로 저장)보다는, 보수적으로 전체를
        # 거부하는 게 맞지만 — 설정 단계일 뿐이라 여기선 조회 가능할 때만 거른다.
        held_coins: set[str] = set()
        if config.has_credentials:
            try:
                client = upbit_client.UpbitClient(upbit_client.UpbitCredentials(config.access_key, config.secret_key))
                coins = client.get_coin_balances()
                held_coins = {c for c, v in coins.items() if v["balance"] > 0}
            except Exception:
                pass  # 조회 실패 시 아래에서 그대로 요청값 사용 (최종 방어는 live_trading.py의 이중 체크)
        config.allowed_coins = ltc.compute_allowed_coins(requested_coins, held_coins)

    ltc.save_config(config)
    return jsonify({"ok": True, "config": config.to_public_dict()})


@app.route("/api/live/start", methods=["POST"])
def api_live_start():
    """Start 버튼. live_trading.py를 서브프로세스로 띄우고 running=True로 기록."""
    global _LIVE_TRADING_PROCESS
    config = ltc.load_config()

    if not config.has_credentials:
        return jsonify({"error": "업비트 API 키를 먼저 설정하세요."}), 400
    if config.max_capital_krw < 5_000:
        return jsonify({"error": "가용 금액 한도가 너무 작습니다 (최소 5,000원, 업비트 최소 주문금액 기준)."}), 400
    if not config.allowed_coins:
        return jsonify({"error": "거래 허용 코인을 최소 1개 이상 선택하세요."}), 400
    if config.running:
        return jsonify({"error": "이미 실행 중입니다."}), 400

    # 서브프로세스를 띄우기 전에 API 키가 실제로 유효한지 먼저 확인한다.
    # 이 확인 없이 바로 띄우면, 키가 틀렸을 때 대시보드는 "시작됨"을 보여주는데
    # 실제로는 live_trading.py가 즉시 조용히 죽어있는 상황이 생길 수 있다.
    try:
        probe_client = upbit_client.UpbitClient(upbit_client.UpbitCredentials(config.access_key, config.secret_key))
        probe_client.get_krw_balance()
    except upbit_client.UpbitAPIError as e:
        return jsonify({"error": f"업비트 연결 실패 — API 키/권한을 확인하세요: {e.name} {e.message}"}), 400
    except Exception as e:
        return jsonify({"error": f"업비트 연결 실패: {e}"}), 400

    # 시작 시점 평가금액 기준점을 세우기 위해 현재 잔고를 한 번 읽는다
    # (아직 이 루프로 산 코인이 없으니 0원이 정상 — day_start_equity_krw도 0으로 시작)
    ltc.start_trading(config, current_equity_krw=0.0)

    live_trading_path = Path(__file__).parent / "live_trading.py"
    _LIVE_TRADING_PROCESS = subprocess.Popen(
        [sys.executable, str(live_trading_path)],
        cwd=str(Path(__file__).parent),
    )
    return jsonify({"ok": True, "pid": _LIVE_TRADING_PROCESS.pid})


@app.route("/api/live/stop", methods=["POST"])
def api_live_stop():
    """Stop 버튼. running=False로 기록만 한다 — live_trading.py가 다음 사이클
    시작 시 설정을 다시 읽어 스스로 멈춘다(최대 1분 내). 프로세스를 강제로
    kill하지 않는 이유: 주문 전송 도중 강제 종료되면 주문 상태가 불확실해질 수
    있어, 루프가 사이클 경계에서 스스로 깔끔하게 멈추는 쪽이 안전하다."""
    config = ltc.load_config()
    ltc.stop_trading(config, reason="사용자 수동 정지")
    return jsonify({"ok": True, "note": "신규 주문이 중단됩니다 (최대 1분 내 반영, 기존 보유 포지션은 유지됩니다)."})


# live_trading.py와 완전히 동일한 경로/형식을 쓴다 — 두 프로세스가 같은
# live_trading_state.json을 공유해야 "이 코인은 봉이 산 것" 인정이 반영된다.
# live_trading 모듈 자체를 import하지는 않는다: 그 모듈은 모듈 레벨에서
# logging.basicConfig(루트 로거 전역 설정)를 실행해, import하는 순간 대시보드
# 자체 로그 포맷까지 덮어써버리고, 애초에 "완전히 분리된 별도 프로세스"로
# 설계한 의도와도 맞지 않는다.
_LIVE_STATE_PATH = Path(__file__).parent / "live_trading_state.json"


def _load_live_state() -> dict:
    if not _LIVE_STATE_PATH.exists():
        return {"invested_krw_by_coin": {}, "total_invested_krw": 0.0}
    try:
        return json.loads(_LIVE_STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"invested_krw_by_coin": {}, "total_invested_krw": 0.0}


def _save_live_state(state: dict) -> None:
    _LIVE_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


@app.route("/api/live/adopt_balance", methods=["POST"])
def api_live_adopt_balance():
    """"이 코인, 지금 잔고를 봉 투자금으로 인정" 버튼.

    사용자가 Start 이후 거래소 앱 등에서 직접 추가로 산 코인은, 봉 입장에서
    "허용 목록엔 있지만 내가 산 적 없는 잔고"로 보여 영구히 거래가 막힌다
    (run_cycle의 already_held and not this_loop_bought 분기). 이 버튼은 그
    시점의 실제 평가금액을 invested_krw_by_coin에 등록해서, 이후로는 봉이
    정상적으로 그 코인을 매매(필요하면 매도도) 할 수 있게 전환한다.

    실행 중(running=True)에는 막는다 — 루프가 같은 순간에 state 파일을
    읽고 있을 수 있어, 쓰기가 겹치면 그 사이클의 투입금액 계산이 꼬일 수
    있기 때문이다. 먼저 Stop 하고 눌러야 한다."""
    config = ltc.load_config()
    if config.running:
        return jsonify({"error": "실행 중에는 인정할 수 없습니다. 먼저 정지(Stop)하세요."}), 400

    body = request.get_json(force=True, silent=True) or {}
    coin = body.get("coin")
    if coin not in ltc.ALL_COINS:
        return jsonify({"error": "알 수 없는 코인입니다."}), 400
    if coin not in (config.allowed_coins or []):
        return jsonify({"error": "거래 허용 목록에 없는 코인입니다. 먼저 설정에서 허용 코인으로 추가하세요."}), 400
    if not config.has_credentials:
        return jsonify({"error": "업비트 API 키가 설정되어 있지 않습니다."}), 400

    try:
        client = upbit_client.UpbitClient(upbit_client.UpbitCredentials(config.access_key, config.secret_key))
        coin_balances = client.get_coin_balances()
        price = client.get_current_price(upbit_client.to_market_code(coin))
    except upbit_client.UpbitAPIError as e:
        return jsonify({"error": f"업비트 조회 실패: {e.name} {e.message}"}), 400

    bal = coin_balances.get(coin, {}).get("balance", 0)
    if bal <= 0:
        return jsonify({"error": f"{coin} 보유 수량이 0입니다. 인정할 잔고가 없습니다."}), 400

    estimated_value = bal * price
    state = _load_live_state()
    invested = state.setdefault("invested_krw_by_coin", {})
    invested[coin] = estimated_value
    state["total_invested_krw"] = sum(invested.values())
    _save_live_state(state)

    return jsonify({
        "ok": True,
        "coin": coin,
        "balance": bal,
        "estimated_value_krw": estimated_value,
        "note": f"{coin} 보유 수량 {bal}개(약 {estimated_value:,.0f}원)를 봉 투자금으로 인정했습니다. "
                f"다음 Start부터 이 코인을 자유롭게 매매합니다.",
    })


# ===== 실거래(바이낸스 USDT-M 선물) =====
_BINANCE_TRADING_PROCESS: subprocess.Popen | None = None
_BINANCE_STATE_PATH = Path(__file__).parent / "binance_trading_state.json"


def _load_binance_state() -> dict:
    if not _BINANCE_STATE_PATH.exists():
        return {"margin_usdt_by_coin": {}, "side_by_coin": {}, "total_margin_usdt": 0.0}
    try:
        return json.loads(_BINANCE_STATE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"margin_usdt_by_coin": {}, "side_by_coin": {}, "total_margin_usdt": 0.0}


def _save_binance_state(state: dict) -> None:
    _BINANCE_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


@app.route("/api/binance/status")
def api_binance_status():
    """바이낸스 설정 + 실제 잔고/포지션(연결 가능할 때만)을 함께 반환."""
    config = bnc.load_config()
    result = {"config": config.to_public_dict(), "balance": None, "balance_error": None}

    if config.has_credentials:
        try:
            client = binance_client.BinanceClient(binance_client.BinanceCredentials(config.api_key, config.api_secret))
            usdt = client.get_usdt_balance()
            raw_positions = client.get_positions()  # {symbol: {...}}
            held_coins = sorted({sym[:-4] for sym in raw_positions.keys() if sym.endswith("USDT")})
            result["balance"] = {"usdt": usdt, "held_coins": held_coins}

            # 봉 포지션: 이 루프가 연(margin_usdt_by_coin에 기록된) 코인만 대상으로
            # 현재 마크프라이스 기준 평가손익/청산가/자동손절가를 계산한다.
            state = _load_binance_state()
            margin_by_coin = state.get("margin_usdt_by_coin", {})
            side_by_coin = state.get("side_by_coin", {})
            positions = []
            for coin, margin in margin_by_coin.items():
                if margin <= 0:
                    continue
                symbol = binance_client.to_symbol(coin)
                pos = raw_positions.get(symbol)
                if not pos:
                    continue
                side = side_by_coin.get(coin, "LONG")
                leverage = pos["leverage"] or config.effective_leverage
                price_change_pct = (pos["mark_price"] - pos["entry_price"]) / pos["entry_price"] * 100 if pos["entry_price"] else 0
                if side == "SHORT":
                    price_change_pct = -price_change_pct
                pnl_pct = price_change_pct * leverage
                pnl_usdt = margin * pnl_pct / 100
                # 자동손절이 걸리는 가격(참고용 표시) — entry 대비 몇 % 움직이면
                # stop_loss_pct(증거금 대비)에 도달하는지 역산한 가격.
                stop_price = None
                if config.stop_loss_pct > 0 and leverage > 0 and pos["entry_price"]:
                    move_needed_pct = config.stop_loss_pct / leverage
                    if side == "LONG":
                        stop_price = pos["entry_price"] * (1 - move_needed_pct / 100)
                    else:
                        stop_price = pos["entry_price"] * (1 + move_needed_pct / 100)
                positions.append({
                    "coin": coin,
                    "side": side,
                    "amt": abs(pos["amt"]),
                    "entry_price": pos["entry_price"],
                    "mark_price": pos["mark_price"],
                    "leverage": leverage,
                    "margin_usdt": margin,
                    "pnl_usdt": pnl_usdt,
                    "pnl_pct": pnl_pct,
                    "liquidation_price": pos["liquidation_price"],
                    "stop_loss_price": stop_price,
                })
            result["positions"] = positions
        except binance_client.BinanceAPIError as e:
            result["balance_error"] = f"code={e.code}: {e.msg}"
        except Exception as e:
            result["balance_error"] = f"연결 실패: {e}"

    log_path = Path(__file__).parent / "binance_trading.log"
    result["recent_log"] = []
    if log_path.exists():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            result["recent_log"] = lines[-30:]
        except OSError:
            pass

    return jsonify(result)


@app.route("/api/binance/chart")
def api_binance_chart():
    """바이낸스 탭 그래프용: 허용 코인별 최근 가격 캔들 + 이 루프가 실행한 진입/청산 마커.
    가격 캔들은 업비트 KRW마켓 데이터를 쓰는 data_fetcher를 그대로 재사용한다(코인 자체의
    가격 흐름을 보여주는 용도라 거래소가 달라도 패턴은 사실상 동일 — USDT 환산 등락률 기준)."""
    config = bnc.load_config()
    coins = config.allowed_coins or []

    series = {}
    if coins:
        try:
            candles = data_fetcher.fetch_all_latest_candles(count=120)
        except Exception:
            candles = {}
        for coin in coins:
            df = candles.get(coin)
            if df is None or df.empty:
                continue
            series[coin] = {
                "t": [str(x) for x in df["open_time"].tolist()],
                "open": [float(x) for x in df["open"].tolist()],
                "high": [float(x) for x in df["high"].tolist()],
                "low": [float(x) for x in df["low"].tolist()],
                "close": [float(x) for x in df["close"].tolist()],
                "volume": [float(x) for x in df["volume"].tolist()],
            }

    trades_by_coin: dict[str, list] = {c: [] for c in coins}
    history_path = Path(__file__).parent / "binance_trade_history.json"
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            for t in history:
                if t.get("coin") in trades_by_coin:
                    trades_by_coin[t["coin"]].append(t)
        except (json.JSONDecodeError, OSError):
            pass

    return jsonify({"series": series, "trades": trades_by_coin})


@app.route("/api/binance/config", methods=["POST"])
def api_binance_config_save():
    """설정 저장. 실행 중에는 Stop부터 하라고 거부(업비트와 동일 원칙)."""
    config = bnc.load_config()
    if config.running:
        return jsonify({"error": "실행 중에는 설정을 바꿀 수 없습니다. 먼저 정지(Stop)하세요."}), 400

    body = request.get_json(force=True, silent=True) or {}

    api_key = body.get("api_key", "").strip()
    api_secret = body.get("api_secret", "").strip()
    if api_key:
        config.api_key = api_key
    if api_secret:
        config.api_secret = api_secret

    try:
        config.max_capital_usdt = max(0.0, float(body.get("max_capital_usdt", config.max_capital_usdt)))
        config.daily_loss_limit_usdt = max(0.0, float(body.get("daily_loss_limit_usdt", config.daily_loss_limit_usdt)))
        config.stop_loss_pct = max(0.0, float(body.get("stop_loss_pct", config.stop_loss_pct)))
        if "leverage" in body:
            config.leverage = int(body["leverage"])  # effective_leverage가 1~MAX_LEVERAGE로 다시 강제함
    except (TypeError, ValueError):
        return jsonify({"error": "금액/레버리지는 숫자여야 합니다."}), 400

    requested_coins = body.get("allowed_coins")
    if requested_coins is not None:
        if not isinstance(requested_coins, list) or not all(isinstance(c, str) for c in requested_coins):
            return jsonify({"error": "allowed_coins는 문자열 리스트여야 합니다."}), 400
        # "이미 포지션이 열려있는 코인은 건들지 않는다" — 저장 시점에 실제 바이낸스
        # 포지션을 조회해서 보유 중인 심볼은 강제로 제외한다.
        open_positions: set[str] = set()
        if config.has_credentials:
            try:
                client = binance_client.BinanceClient(binance_client.BinanceCredentials(config.api_key, config.api_secret))
                raw_positions = client.get_positions()
                open_positions = {sym[:-4] for sym in raw_positions.keys() if sym.endswith("USDT")}
            except Exception:
                pass
        config.allowed_coins = bnc.compute_allowed_coins(requested_coins, open_positions)

    bnc.save_config(config)
    return jsonify({"ok": True, "config": config.to_public_dict()})


@app.route("/api/binance/start", methods=["POST"])
def api_binance_start():
    """Start 버튼. binance_trading.py를 서브프로세스로 띄우고 running=True로 기록.
    선물은 레버리지+숏까지 걸린 만큼, 업비트보다 사전 검증 항목이 하나 더 있다:
    자동 손절(stop_loss_pct)이 설정되어 있지 않으면 아예 시작을 거부한다 —
    "레버리지 있는 포지션을 손절 라인 없이 굴리지 않는다"는 요구사항을 코드로 강제."""
    global _BINANCE_TRADING_PROCESS
    config = bnc.load_config()

    if not config.has_credentials:
        return jsonify({"error": "바이낸스 API 키를 먼저 설정하세요."}), 400
    if config.max_capital_usdt < 5:
        return jsonify({"error": "가용 금액 한도가 너무 작습니다 (최소 5 USDT, 바이낸스 최소 명목가치 기준)."}), 400
    if not config.allowed_coins:
        return jsonify({"error": "거래 허용 코인을 최소 1개 이상 선택하세요."}), 400
    if config.stop_loss_pct <= 0:
        return jsonify({"error": "자동 손절(%)을 설정해야 시작할 수 있습니다. 레버리지 포지션은 손절 라인이 필수입니다."}), 400
    if config.running:
        return jsonify({"error": "이미 실행 중입니다."}), 400

    try:
        probe_client = binance_client.BinanceClient(binance_client.BinanceCredentials(config.api_key, config.api_secret))
        probe_client.get_usdt_balance()
    except binance_client.BinanceAPIError as e:
        return jsonify({"error": f"바이낸스 연결 실패 — API 키/권한을 확인하세요: code={e.code} {e.msg}"}), 400
    except Exception as e:
        return jsonify({"error": f"바이낸스 연결 실패: {e}"}), 400

    bnc.start_trading(config, current_equity_usdt=0.0)

    binance_trading_path = Path(__file__).parent / "binance_trading.py"
    _BINANCE_TRADING_PROCESS = subprocess.Popen(
        [sys.executable, str(binance_trading_path)],
        cwd=str(Path(__file__).parent),
    )
    return jsonify({"ok": True, "pid": _BINANCE_TRADING_PROCESS.pid})


@app.route("/api/binance/stop", methods=["POST"])
def api_binance_stop():
    """Stop 버튼. running=False로 기록만 한다. 기존 포지션은 유지되지만,
    binance_trading.py의 자동 손절 감시는 running 여부와 무관하게 계속 동작한다
    (루프 자체는 남은 포지션이 있는 한 계속 돈다 — binance_trading.py의 main() 참고)."""
    config = bnc.load_config()
    bnc.stop_trading(config, reason="사용자 수동 정지")
    return jsonify({"ok": True, "note": "신규 진입이 중단됩니다 (최대 1분 내 반영). 기존 포지션은 유지되며, 자동 손절 감시는 계속 작동합니다."})


@app.route("/api/binance/adopt_position", methods=["POST"])
def api_binance_adopt_position():
    """"이 포지션을 봉 투자금으로 인정" 버튼 — adopt_balance의 선물 버전.
    사용자가 Start 이후 거래소 앱 등에서 직접 연 포지션을, 봉이 관리하는
    포지션으로 전환(margin_usdt_by_coin/side_by_coin에 등록)한다."""
    config = bnc.load_config()
    if config.running:
        return jsonify({"error": "실행 중에는 인정할 수 없습니다. 먼저 정지(Stop)하세요."}), 400

    body = request.get_json(force=True, silent=True) or {}
    coin = body.get("coin")
    if coin not in bnc.ALL_COINS:
        return jsonify({"error": "알 수 없는 코인입니다."}), 400
    if coin not in (config.allowed_coins or []):
        return jsonify({"error": "거래 허용 목록에 없는 코인입니다. 먼저 설정에서 허용 코인으로 추가하세요."}), 400
    if not config.has_credentials:
        return jsonify({"error": "바이낸스 API 키가 설정되어 있지 않습니다."}), 400

    try:
        client = binance_client.BinanceClient(binance_client.BinanceCredentials(config.api_key, config.api_secret))
        raw_positions = client.get_positions()
    except binance_client.BinanceAPIError as e:
        return jsonify({"error": f"바이낸스 조회 실패: code={e.code} {e.msg}"}), 400

    symbol = binance_client.to_symbol(coin)
    pos = raw_positions.get(symbol)
    if not pos:
        return jsonify({"error": f"{coin} 보유 포지션이 없습니다. 인정할 포지션이 없습니다."}), 400

    side = "LONG" if pos["amt"] > 0 else "SHORT"
    # 증거금 추정: 명목가치(수량 x 진입가) / 레버리지. 실제 격리증거금과는 소폭
    # 차이날 수 있으나(수수료/펀딩비 등), 평가손익 계산의 기준점으로는 충분하다.
    leverage = pos["leverage"] or config.effective_leverage
    notional = abs(pos["amt"]) * pos["entry_price"]
    margin_estimate = notional / leverage if leverage else notional

    state = _load_binance_state()
    margin_by_coin = state.setdefault("margin_usdt_by_coin", {})
    side_by_coin = state.setdefault("side_by_coin", {})
    margin_by_coin[coin] = margin_estimate
    side_by_coin[coin] = side
    state["total_margin_usdt"] = sum(margin_by_coin.values())
    _save_binance_state(state)

    return jsonify({
        "ok": True,
        "coin": coin,
        "side": side,
        "estimated_margin_usdt": margin_estimate,
        "note": f"{coin} {side} 포지션(증거금 약 {margin_estimate:.2f} USDT)을 봉 투자금으로 인정했습니다. "
                f"다음 Start부터 이 포지션을 봉이 관리합니다(반대 신호 시 청산, 자동 손절 대상 포함).",
    })


if __name__ == "__main__":
    print("대시보드 실행: http://localhost:5000  (같은 와이파이의 폰에서는 이 PC의 사설IP:5000)")
    app.run(host="0.0.0.0", port=5000, debug=False)
