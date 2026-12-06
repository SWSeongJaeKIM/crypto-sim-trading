"""
로컬 SQLite 기반 상태 저장소.

Claude Artifact DB(클라우드) 대신, 사용자 PC에 상주하는 SQLite 파일 하나로
포트폴리오/거래내역/스냅샷/모델 메타정보를 저장한다. 외부 네트워크,
Claude API 전부 쓰지 않음 — 순수 로컬 파일 I/O.

테이블:
  portfolios(strategy TEXT PRIMARY KEY, data_json TEXT, updated_at TEXT)
  trades(id INTEGER PK AUTOINCREMENT, strategy TEXT, coin TEXT, side TEXT,
         qty REAL, price_krw REAL, reason TEXT, timestamp TEXT)
  snapshots(id INTEGER PK AUTOINCREMENT, strategy TEXT, timestamp TEXT,
            total_value_krw REAL, pnl_pct REAL)
  meta(key TEXT PRIMARY KEY, value_json TEXT)
  model_trainings(id INTEGER PK AUTOINCREMENT, coin TEXT, timestamp TEXT,
                   model_type TEXT, feature_cols_json TEXT, seq_len INTEGER,
                   history_days INTEGER, data_start TEXT, data_end TEXT,
                   n_samples INTEGER, n_train INTEGER, n_val INTEGER,
                   val_accuracy REAL, epochs INTEGER, trained INTEGER,
                   reason TEXT)
    — LSTM을 재학습할 때마다 1행씩 누적 (덮어쓰지 않음). "이 모델이 언제,
    어떤 기간의 데이터로, 몇 개 샘플로 학습됐고 정확도가 얼마였는지"를
    시간순으로 전부 보존해서, 대시보드에서 모델 성능 추이를 볼 수 있게 한다.
  predictions(id INTEGER PK AUTOINCREMENT, coin TEXT, predicted_at TEXT,
              prob_up REAL, predicted_direction TEXT, price_at_prediction REAL,
              resolved INTEGER, actual_price REAL, correct INTEGER)
    — LSTM이 실시간으로 매 사이클 "다음 1분 상승확률"을 추론할 때마다 1행
    기록 (학습 때의 val_accuracy는 과거 데이터 기준이고, 이건 "실전에서
    실제로 맞았는지"를 보여준다). 다음 사이클에서 그 시점 실제가를 채워
    넣어 적중여부(correct)를 계산 — 이게 '예측 적중률'의 재료가 된다.
"""

from __future__ import annotations

import json
import time
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "trading.db"
# trading.db 자체에 대한 백업 경로가 전혀 없어, 디스크 손상/실수 삭제/WAL
# 체크포인트 도중 전원 차단 시 이 프로젝트가 장기간 누적해온 전략별 성과/
# 모델 정확도 비교 데이터 전체가 복구 불가능하게 사라질 수 있었다
# (analysis_team storage 리포트 2026-12-06_0017 발견점 #1, synthesizer
# Top3 #3). models/history의 날짜별 백업(local/README.md 231행)과 같은
# 패턴으로 trading.db도 날짜별 스냅샷을 이 디렉터리 아래 보관한다.
BACKUP_DIR = Path(__file__).parent / "backups"

# portfolios 테이블은 strategy TEXT 하나만 PK로 가지므로, reset/cumulative
# 구분은 호출부가 "<strategy>__<variant>" 형태로 조립/역파싱해왔다. 이 조립·
# 파싱 로직이 main_loop.py와 dashboard.py에 각자 흩어져 있던 것을 여기 한
# 곳으로 모은다 (DB 스키마/기존 데이터는 전혀 바꾸지 않음 — analysis_team
# 리포트 2026-11-16_1619_storage.md 제안).
PORTFOLIO_KEY_SEP = "__"


def make_portfolio_key(strategy: str, variant: str) -> str:
    """portfolios.strategy 컬럼에 쓰는 합성 키를 만든다. 기존에 main_loop.py가
    썼던 f"{strategy_name}__{mode}"와 동일한 포맷.

    variant는 parse_portfolio_key()가 역파싱할 수 있는 값("reset"/"cumulative")
    으로만 제한한다. 검증 없이 오타(예: "reste")나 새 variant가 들어오면 쓰기
    시점엔 조용히 성공하지만 읽기 시점(parse_portfolio_key)에서 구분자를 못 찾아
    전체 키를 strategy로, variant는 무조건 "cumulative"로 취급해버려 조용한
    데이터 오분류가 생긴다 — 쓰기 시점에 바로 실패시켜 그 문제를 막는다
    (analysis_team 리포트 2026-11-16_1718_storage.md 제안).

    strategy 자체에 구분자("__")가 들어가면 즉시 거부한다. parse_portfolio_key()는
    rpartition으로 "가장 마지막" 구분자를 기준으로 역파싱해 지금의 합성키
    생성/해석 범위에서는 정상 동작하지만, strategy 이름 자체에 우연히 "__"가
    들어가면(예: "btc__v2") 이 키만 보고 strategy/variant를 구분해야 하는
    다른 코드(수동 쿼리, 로그 분석 등)가 첫 구분자 기준으로 잘못 나눌 수
    있는 모호함이 남는다 — 쓰기 시점에 막아 그 모호함 자체가 생기지 않게
    한다 (analysis_team storage 리포트 2026-11-22_0417 발견점 #2)."""
    if variant not in ("reset", "cumulative"):
        raise ValueError(f"알 수 없는 portfolio variant: {variant!r} (reset/cumulative만 허용)")
    if PORTFOLIO_KEY_SEP in strategy:
        raise ValueError(
            f"strategy 이름에 구분자({PORTFOLIO_KEY_SEP!r})를 포함할 수 없음: {strategy!r}"
        )
    return f"{strategy}{PORTFOLIO_KEY_SEP}{variant}"


def parse_portfolio_key(key: str) -> tuple[str, str]:
    """make_portfolio_key()의 역함수. 구분자가 없거나 뒤쪽이 reset/cumulative가
    아닌 경우(옛 데이터, 예상 밖의 키)는 (key, "cumulative")로 안전하게
    폴백한다 — main_loop.py/dashboard.py가 기존에 각자 구현했던 폴백과 동일.

    TODO(차기 스키마 개편 시 참고): 이 키는 한 컬럼(strategy)에 두 개의 논리적
    차원(전략, reset/cumulative 여부)을 문자열로 인코딩하는 설계다. 지금 당장
    스키마를 바꿀 필요는 없지만(기존 데이터 마이그레이션 비용 대비 이득이
    작음), 다음에 portfolios 테이블 스키마를 손보게 되면 (strategy, variant)
    복합 PK로 전환해 이 역파싱 폴백 자체를 없애는 것을 고려할 것
    (analysis_team storage 리포트 2026-11-22_1219 발견점 #2). 단, 이 합성키
    문자열은 portfolios뿐 아니라 trades.strategy/snapshots.strategy/
    slot_values.strategy 컬럼에도 동일하게 저장되므로(main_loop.py의
    add_trades/add_snapshot/add_slot_values 호출부 참고), 실제 전환 시 영향
    범위는 이 4개 테이블 전부다 (analysis_team storage 리포트
    2026-11-22_2224 발견점 #4)."""
    strategy, sep, variant = key.rpartition(PORTFOLIO_KEY_SEP)
    if not sep or variant not in ("reset", "cumulative"):
        return key, "cumulative"
    return strategy, variant


def db_file_size_mb() -> float:
    """현재 trading.db 파일 크기(MB). predictions/model_trainings 같은
    append-only 테이블의 보관주기(prune)가 실제로 필요한 시점인지 사람이
    숫자로 판단할 수 있게 하는 관측용 헬퍼 — 스키마나 기존 데이터는 전혀
    건드리지 않는다 (analysis_team 리포트 2026-11-16_1619_storage.md 제안)."""
    try:
        return DB_PATH.stat().st_size / 1024 / 1024
    except OSError:
        return 0.0


def trades_row_count(conn) -> int:
    """trades 테이블의 전체 행 수. trades는 1차 원장이라 predictions/snapshots/
    model_trainings/slot_values와 달리 prune 대상이 아니고(아래 prune_* 함수들
    주석 참고), 그래서 다른 append-only 테이블들과 달리 "지금 보관주기 정리가
    필요한 시점인지"를 사람이 숫자로 판단할 근거가 없었다. db_file_size_mb()와
    같은 패턴의 순수 관측용 헬퍼 — 스키마/데이터는 전혀 건드리지 않고, 삭제
    정책 자체는 1차 원장 특성상 신중해야 하므로 이 함수가 결정하지 않는다
    (analysis_team storage 리포트 2026-11-29_0517 발견점 #1, 구체적 제안).

    COUNT(*)는 테이블이 커지면 가벼운 쿼리가 아니게 될 수 있으므로(같은 리포트의
    트레이드오프), 대시보드의 15초 폴링 경로에는 넣지 말고 수동/저빈도 점검용
    으로만 호출할 것 — 지금은 main_loop.py의 일일 prune 유지보수 시점(하루 1회)
    에만 호출됨."""
    row = conn.execute("SELECT COUNT(*) AS c FROM trades").fetchone()
    return row["c"] if row is not None else 0


SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolios (
    strategy TEXT PRIMARY KEY,
    data_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    coin TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    price_krw REAL NOT NULL,
    reason TEXT,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy, timestamp DESC);
-- recent_trades(strategy=None)이 호출하는 "strategy 필터 없는 전체 조회"
-- (대시보드의 "전체 최근 거래", dashboard.py가 매 새로고침마다 호출)는
-- idx_trades_strategy의 선두 컬럼(strategy)을 못 써서 전체 스캔이 된다.
-- timestamp 단독 인덱스를 추가해 그 경로가 인덱스로 처리되게 한다.
CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp DESC);
-- stop_loss_counts_by_coin()/simultaneous_stop_events()이 "WHERE reason LIKE
-- '손절%' OR reason LIKE '강제청산%'"로 trades를 거르는데, reason 컬럼에는
-- 인덱스가 없어 매 호출마다(dashboard.py 새로고침 시) 전체 스캔이 발생한다.
-- prefix LIKE는 인덱스를 탈 수 있으므로 reason 인덱스를 추가해 거래량이
-- 늘어도 이 경로가 느려지지 않게 한다
-- (analysis_team storage 리포트 2026-11-22_0618 발견점 #1, synthesizer Top3 #1).
-- 다만 위 두 조회가 실제로 거르는 행은 reason이 '손절%'/'강제청산%'로
-- 시작하는 경우뿐이고 나머지 대다수(신호 매수/매도 등)는 해당 조건의
-- WHERE절과 무관하다. 일반 인덱스는 그 무관한 행까지 전부 인덱싱해 INSERT마다
-- 불필요한 유지비용이 든다 — 두 조회의 WHERE절과 동일한 조건의 부분
-- 인덱스로 좁혀 플래너가 그대로 활용하면서 인덱스 크기/INSERT 비용만 줄인다
-- (analysis_team storage 리포트 2026-12-01_1821 발견점 #4, synthesizer Top3 #1).
CREATE INDEX IF NOT EXISTS idx_trades_reason ON trades(reason)
    WHERE reason LIKE '손절%' OR reason LIKE '강제청산%';
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    total_value_krw REAL NOT NULL,
    pnl_pct REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_strategy ON snapshots(strategy, timestamp DESC);
-- cumulative 포트폴리오(코인 간 자금 이동이 없는 구조)에서 반복 손절로 한
-- 코인의 슬롯이 계속 줄고 다른 코인이 커지는 드리프트가 누적돼도, 기존
-- snapshots(총액만)로는 "쏠림이 언제부터 심해졌는지" 사후에 알 수 없었다.
-- portfolio.slot_values_krw()가 이미 즉석 계산을 제공하므로, snapshots 기존
-- 스키마(ALTER)는 건드리지 않고 완전히 새 테이블에 시계열로만 남긴다 — 과거
-- 사이클 행이 존재하지 않는 것은 수용 가능한 공백이며(이후부터 추적 시작),
-- 기존 조회 경로/데이터에는 전혀 영향 없다 (analysis_team risk 리포트
-- 2026-11-22_1922 발견점 #2, synthesizer Top3 #3).
CREATE TABLE IF NOT EXISTS slot_values (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    coin TEXT NOT NULL,
    value_krw REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_slot_values_strategy ON slot_values(strategy, timestamp DESC);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_trainings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    coin TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    model_type TEXT NOT NULL,
    feature_cols_json TEXT NOT NULL,
    seq_len INTEGER NOT NULL,
    history_days INTEGER,
    data_start TEXT,
    data_end TEXT,
    n_samples INTEGER,
    n_train INTEGER,
    n_val INTEGER,
    val_accuracy REAL,
    epochs INTEGER,
    trained INTEGER NOT NULL,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_model_trainings_coin ON model_trainings(coin, timestamp DESC);
-- model_training_history(coin=None) (대시보드의 "전체 코인" 학습 기록 조회)는
-- "ORDER BY timestamp DESC"만 하므로 idx_model_trainings_coin의 선두 컬럼(coin)을
-- 못 써서 전체 스캔+정렬이 된다. timestamp 단독 인덱스로 그 경로를 커버.
CREATE INDEX IF NOT EXISTS idx_model_trainings_timestamp ON model_trainings(timestamp DESC);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    coin TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    prob_up REAL NOT NULL,
    predicted_direction TEXT NOT NULL,
    price_at_prediction REAL NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0,
    actual_price REAL,
    correct INTEGER,
    resolved_at TEXT,
    elapsed_sec INTEGER
);
-- resolved_at/elapsed_sec: 위 CREATE TABLE IF NOT EXISTS는 이미 predictions
-- 테이블이 있는 기존 DB(사용자 PC의 trading.db)에는 아무 효과가 없다(SQLite가
-- "IF NOT EXISTS"를 보고 테이블 생성 자체를 건너뜀) — 그래서 이 두 컬럼은
-- 바로 아래 _ensure_column()로 별도 ALTER TABLE을 통해 기존 DB에도 추가한다.
-- resolve_predictions()가 LSTM 재학습 등으로 사이클이 수분~15분 멈춘 뒤
-- 뒤늦게 확정한 예측까지 "1분 뒤 방향 적중" 지표에 그대로 섞여, 정상 cadence
-- (1분)로 확정된 건과 구분할 방법이 없었다(analysis_team storage 리포트
-- 2026-12-01_1217 발견점 #1, synthesizer Top3 #2). nullable로 추가해 기존
-- 행(과거 확정분)은 NULL로 남고 prediction_accuracy_by_coin()의 기존 집계
-- 결과에는 영향을 주지 않는다.
-- (과거 설계 참고용) prediction_accuracy()가 "WHERE resolved=1 [AND coin=?]
-- ORDER BY predicted_at DESC LIMIT ?"를 실행하던 시절, 기존
-- idx_predictions_coin(coin, predicted_at DESC)과 idx_predictions_unresolved
-- (resolved)만으로는 resolved 필터 + 정렬을 한 인덱스로 커버하지 못해 이
-- 둘을 대체하는 idx_predictions_coin_resolved_time /
-- idx_predictions_resolved_time 복합 인덱스를 추가했었다(analysis_team
-- 리포트 2026-11-16_1521_storage.md). 이후 prediction_accuracy()는
-- prediction_accuracy_by_coin()으로 완전히 대체되어 호출부가 없어졌고,
-- 아래 idx_predictions_resolved_coin_time만으로 prediction_accuracy_by_coin()
-- 쿼리가 충분히 커버되므로, 더 이상 안 쓰이는 이 두 인덱스를 제거한다 —
-- predictions는 코인당 1분에 1건씩 쌓이는 INSERT 핫패스라 안 쓰이는
-- 인덱스도 매 INSERT마다 유지 비용을 유발한다 (analysis_team storage
-- 리포트 2026-11-29_0223 발견점 #1, synthesizer Top3 #1).
DROP INDEX IF EXISTS idx_predictions_coin;
DROP INDEX IF EXISTS idx_predictions_unresolved;
DROP INDEX IF EXISTS idx_predictions_coin_resolved_time;
DROP INDEX IF EXISTS idx_predictions_resolved_time;
-- prediction_accuracy_by_coin()이 "WHERE resolved=1"로 걸러낸 뒤
-- "PARTITION BY coin ORDER BY predicted_at DESC"로 ROW_NUMBER()를 매기는데,
-- 위 idx_predictions_coin_resolved_time은 coin이 선두 컬럼이라 coin 필터가
-- 없는 이 쿼리에는 못 쓰이고, idx_predictions_resolved_time은 coin 순서가
-- 없어 파티션 전에 추가 정렬(SORTER)이 필요하다. resolved -> coin -> 시간
-- 순서의 복합 인덱스를 추가해 정렬 없이 파티션별로 바로 순회할 수 있게 한다
-- (analysis_team storage 리포트 2026-11-22_0417 발견점 #1, synthesizer
-- Top3 #3).
CREATE INDEX IF NOT EXISTS idx_predictions_resolved_coin_time ON predictions(resolved, coin, predicted_at DESC);
"""


_BUSY_TIMEOUT_MS = 5000
_MAX_RETRIES = 8
_RETRY_BACKOFF_SEC = 0.3  # 재시도마다 선형으로 늘어남: 0.3, 0.6, 0.9, ...

# executescript(SCHEMA)의 CREATE TABLE/INDEX IF NOT EXISTS들은 테이블이 이미
# 있어도 매번 sqlite_master를 확인하면서 자체 트랜잭션을 여는데, 이게 매
# connect()마다(사이클마다, progress 기록마다) 반복되면 그 자체가 "database
# is locked" 경합 기회를 늘린다. 같은 DB 파일 기준으로 스키마는 프로세스당
# 딱 한 번만 적용하면 되므로, 이미 적용했던 경로는 다시 실행하지 않는다.
_schema_initialized_paths: set[str] = set()


def _ensure_column(conn, table: str, column: str, coltype: str) -> None:
    """이미 존재하는(기존 DB의) 테이블에 nullable 컬럼을 하나 추가한다.
    CREATE TABLE IF NOT EXISTS는 테이블이 이미 있으면 완전히 no-op이라,
    사용자 PC에 이미 생성돼 있는 trading.db의 predictions 같은 테이블에는
    SCHEMA 문자열에 컬럼을 추가하는 것만으로는 반영되지 않는다 — 이 함수가
    그 간극을 메운다. ALTER TABLE ADD COLUMN은 SQLite에서 기존 행에 영향
    없이(NULL로 채워짐) 가능하다. 컬럼이 이미 있으면(과거에 한 번 적용됐거나
    새로 만든 DB라 SCHEMA의 CREATE TABLE에 이미 포함된 경우) "duplicate
    column name" OperationalError가 나는데, 이건 정상 상태이므로 조용히
    넘어간다."""
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")
    except sqlite3.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            raise


def _ensure_partial_reason_index(conn) -> None:
    """기존 DB에 WHERE절 없이(trades.reason 전체를 인덱싱하는) 생성된
    idx_trades_reason을 부분 인덱스로 교체한다. CREATE INDEX IF NOT EXISTS는
    이름만 보고 이미 있으면 완전히 no-op이라, SCHEMA 문자열에 WHERE절을
    추가한 것만으로는 사용자 PC에 이미 생성돼 있는 trading.db에는 반영되지
    않는다 — _ensure_column()과 같은 이유의 간극을 인덱스에 대해 메운다.
    sqlite_master에서 저장된 정의를 확인해 WHERE절이 없는(과거 버전의 전체
    인덱스) 경우에만 DROP하고, 바로 뒤이은 executescript(SCHEMA)의
    CREATE INDEX IF NOT EXISTS가 새 부분 인덱스 정의로 재생성하게 둔다.
    인덱스는 데이터가 아닌 파생 구조라 DROP+CREATE가 trades 테이블의 행에는
    전혀 영향을 주지 않는다 (analysis_team storage 리포트 2026-12-01_1821
    발견점 #4, synthesizer Top3 #1)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_trades_reason'"
    ).fetchone()
    if row is not None and row["sql"] is not None and "WHERE" not in row["sql"].upper():
        conn.execute("DROP INDEX idx_trades_reason")


def _retry_on_locked(fn, *args, **kwargs):
    """fn(*args, **kwargs)을 실행하다가 'database is locked'를 만나면 짧게
    쉬고 재시도. SQLite의 PRAGMA busy_timeout이 1차 방어선이고, 이건 그
    이후에도 못 뚫은 경우를 위한 2차 방어선이다 (Windows에서 짧은 생명주기의
    커넥션들이 아주 촘촘하게 몰릴 때 busy_timeout 안에서도 즉시 에러가
    올라오는 경우가 실제로 관찰됐다)."""
    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except sqlite3.OperationalError as e:
            if "locked" not in str(e).lower() or attempt >= _MAX_RETRIES:
                raise
            attempt += 1
            time.sleep(_RETRY_BACKOFF_SEC * attempt)


class _RetryingConnection(sqlite3.Connection):
    """execute/executemany/executescript/commit 호출마다 'database is
    locked'를 자동으로 재시도하는 커넥션. storage.py의 모든 함수는
    'conn.execute(...)' 형태로 이 객체를 그대로 쓰므로, 호출부를 하나도
    바꾸지 않고 재시도를 전역으로 적용할 수 있다."""

    def execute(self, *args, **kwargs):
        return _retry_on_locked(super().execute, *args, **kwargs)

    def executemany(self, *args, **kwargs):
        return _retry_on_locked(super().executemany, *args, **kwargs)

    def executescript(self, *args, **kwargs):
        return _retry_on_locked(super().executescript, *args, **kwargs)

    def commit(self, *args, **kwargs):
        return _retry_on_locked(super().commit, *args, **kwargs)


@contextmanager
def connect(db_path: Path | str = DB_PATH, consistent_read: bool = False):
    # main_loop(사이클/재학습 중 진행상태 기록)와 dashboard(주기적으로 읽기),
    # 그리고 retrain_now.py를 수동으로 같이 돌리는 경우까지 — 여러 프로세스가
    # 동시에 같은 DB 파일을 열 수 있다. 기본 journal_mode로는 "database is
    # locked" 에러가 바로 날 수 있다. WAL 모드는 읽기/쓰기가 서로 거의
    # 블로킹하지 않게 해주고, busy_timeout은 그래도 충돌하면 에러 던지기
    # 전에 잠깐 재시도 대기한다. _RetryingConnection이 그 위에 애플리케이션
    # 레벨 재시도까지 한 번 더 걸어준다.
    key = str(Path(db_path).resolve())

    conn = sqlite3.connect(
        str(db_path), timeout=_BUSY_TIMEOUT_MS / 1000, factory=_RetryingConnection
    )
    conn.row_factory = sqlite3.Row
    # auto_vacuum은 SQLite 문서상 "이 데이터베이스 파일에 아직 아무 것도 쓰여지지
    # 않은" 시점에만 걸 수 있다 — 테이블 생성은 물론, 바로 아래 journal_mode=WAL
    # PRAGMA조차 파일에 기록을 남겨 그 뒤로는 auto_vacuum PRAGMA가 조용히
    # 무시된다(실측 확인됨: journal_mode=WAL을 먼저 호출하면 그 다음에 auto_vacuum=
    # INCREMENTAL을 호출해도 auto_vacuum은 0/NONE으로 그대로 남는다). 그래서 이
    # 커넥션이 여는 모든 PRAGMA/쓰기보다 앞서, connect() 진입 직후 가장 먼저
    # 실행해야 한다. 이미 테이블이 있는 기존 trading.db(사용자 PC에 이미 배포된
    # 파일 포함)에서는 이 PRAGMA가 조용히 무시되고 auto_vacuum=NONE(기본값)으로
    # 남는다(전체 재작성 VACUUM 없이는 소급 적용 불가) — 신규 설치 DB부터만 효과가
    # 있다는 뜻이라 매번 호출해도 기존 DB에는 안전한 no-op이다. 매일 prune 뒤
    # incremental_vacuum(main_loop.py 참고)과 짝을 이뤄 앞으로 새로 만들어질 DB에서는
    # "prune해도 파일 크기가 안 줄어든다"는 오판을 막아준다 (analysis_team storage
    # 리포트 2026-12-06_0617 발견점 #1, synthesizer Top3 #1).
    conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
    conn.execute("PRAGMA journal_mode=WAL")
    # WAL 모드에서는 synchronous=NORMAL이어도 "커밋된 트랜잭션이 롤백되지
    # 않는다"는 보장이 유지되면서, 매 커밋마다 걸리던 fsync 비용만 줄어든다
    # (SQLite 기본값 FULL은 WAL 체크포인트 fsync까지 추가로 강제한다). main_loop가
    # 1분 사이클마다 커밋을 내는 핫패스라 이 비용이 누적되고, "database is locked"
    # 재시도 로직(위 참고)이 막으려는 경합 창도 커밋이 가벼워지면 함께 줄어든다.
    # 유일한 트레이드오프는 애플리케이션 크래시가 아닌 OS/전원 자체의 크래시
    # 시 마지막 체크포인트 이전 커밋 몇 건이 사라질 이론적 가능성인데, 모의투자
    # 시스템이라 실거래 자금 손실로 이어지지 않는다 (analysis_team storage
    # 리포트 2026-11-21_2320 제안).
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
    try:
        if key not in _schema_initialized_paths:
            # case_sensitive_like 적용(아래) 이전에 스키마를 먼저 만든다. SQLite는
            # 한 커넥션에서 PRAGMA case_sensitive_like를 한 번이라도 켜면 그 뒤로는
            # 내장 LIKE를 그 커넥션에 한해 "비결정적"으로 취급해, idx_trades_reason을
            # LIKE 조건의 부분 인덱스로 만드는 CREATE INDEX가
            # "non-deterministic functions prohibited in partial index WHERE clauses"
            # 에러로 즉시 실패한다(connect() 자체가 깨져 애플리케이션이 뜨지 못함).
            # 순서를 바꿔 기본 상태(case_sensitive_like=OFF)에서 인덱스를 먼저
            # 만들면 생성 시점에는 결정적이라 문제가 없고, 이미 만들어진 인덱스는
            # 이후 같은 커넥션에서 pragma를 켜도 영향받지 않는다 — 조회 시 LIKE가
            # 인덱스를 타는지는 WHERE절 표현식 일치 여부로 판단되지, 생성 당시의
            # pragma 상태로 재검증되지 않는다(analysis_team storage 리포트
            # 2026-12-01_1821 발견점 #4/synthesizer Top3 #1 적용 중 발견된 버그 수정).
            _ensure_partial_reason_index(conn)
            conn.executescript(SCHEMA)
            # SCHEMA의 CREATE TABLE IF NOT EXISTS는 이미 predictions 테이블이
            # 있는 기존 DB에는 새로 추가한 컬럼을 반영하지 못한다 — 위
            # _ensure_column() 설명 참고. 신규 DB에서는 CREATE TABLE이 이미
            # 두 컬럼을 포함해서 만들어 두므로 duplicate column name으로
            # 조용히 스킵된다.
            _ensure_column(conn, "predictions", "resolved_at", "TEXT")
            _ensure_column(conn, "predictions", "elapsed_sec", "INTEGER")
            conn.commit()
            _schema_initialized_paths.add(key)

        # SQLite 기본값(case_sensitive_like=OFF)에서는 prefix LIKE가 idx_trades_reason
        # 인덱스를 전혀 타지 않고 trades 테이블을 매번 전체 스캔한다(EXPLAIN QUERY PLAN으로
        # 확인됨, analysis_team storage 리포트 2026-11-22_1518). 이 설정을 켜면
        # stop_loss_counts_by_coin()의 LIKE가 인덱스를 타게 된다. 이 프로젝트에서 LIKE를
        # 쓰는 곳은 '손절%'/'강제청산%' 고정 한글 접두어 매칭 2곳뿐이라 대소문자 구분
        # 여부가 결과에 영향을 주지 않는다 — 새로 대소문자 무시가 필요한 LIKE를
        # 추가하게 되면 이 pragma와 충돌하는지 먼저 확인할 것. 위 스키마 초기화
        # 블록 "이후"에 켜야 한다(이유는 위 주석 참고).
        conn.execute("PRAGMA case_sensitive_like=ON")

        if consistent_read:
            # dashboard.py의 /api/data처럼 한 요청 안에서 SELECT를 여러 번
            # 순차 호출하는 경우, Python sqlite3는 SELECT만 있으면 명시적
            # BEGIN 없이는 트랜잭션을 열지 않는다 — main_loop.py가 사이클마다
            # 커밋을 내는 그 순간에 요청이 겹치면, 같은 응답 안의 포트폴리오/
            # 거래내역/예측적중률이 서로 다른 사이클 값으로 섞여 보일 수 있다.
            # BEGIN DEFERRED로 읽기 트랜잭션을 열어두면 이 블록의 모든 SELECT가
            # 하나의 WAL 스냅샷을 보게 된다(analysis_team storage 리포트
            # 2026-11-23_0117 발견점 #1). 조회 전용 블록에서만 쓰고 짧게
            # 유지할 것 — 열려 있는 동안 WAL 체크포인트가 밀릴 수 있다.
            conn.execute("BEGIN DEFERRED")

        yield conn
        conn.commit()
    except Exception:
        # with 블록 안에서 예외가 나면 커밋 전에 여기로 온다. 커밋 안 된
        # 트랜잭션을 들고 그냥 close()하면 자동 롤백되긴 하지만, 그 사이에
        # 다른 프로세스가 이 커넥션의 쓰기 잠금을 기다리다 "database is
        # locked"를 만날 수 있으므로 즉시 명시적으로 롤백해 잠금을 빨리 푼다.
        conn.rollback()
        raise
    finally:
        conn.close()


def get_portfolio(conn, strategy: str) -> dict | None:
    row = conn.execute("SELECT data_json FROM portfolios WHERE strategy = ?", (strategy,)).fetchone()
    return json.loads(row["data_json"]) if row else None


def get_all_portfolios(conn) -> dict[str, dict]:
    rows = conn.execute("SELECT strategy, data_json FROM portfolios").fetchall()
    return {r["strategy"]: json.loads(r["data_json"]) for r in rows}


def set_portfolio(conn, strategy: str, doc: dict, timestamp: str) -> None:
    conn.execute(
        """INSERT INTO portfolios (strategy, data_json, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(strategy) DO UPDATE SET data_json=excluded.data_json, updated_at=excluded.updated_at""",
        (strategy, json.dumps(doc), timestamp),
    )


def add_trades(conn, strategy: str, trades: list[dict]) -> None:
    """add_slot_values()는 이미 executemany로 배치 처리하는데 이 함수만
    거래 건수만큼 왕복하는 단일 INSERT 루프로 남아있었다. 바인딩 값과 SQL은
    기존과 동일해 저장 결과는 완전히 같고, 한 사이클에 여러 건(동시 손절/
    강제청산 등)이 몰릴 때 왕복 횟수만 줄어든다 (analysis_team storage
    리포트 2026-11-29_0117 발견점 #1, synthesizer Top3 #1)."""
    if not trades:
        return
    conn.executemany(
        "INSERT INTO trades (strategy, coin, side, qty, price_krw, reason, timestamp) VALUES (?,?,?,?,?,?,?)",
        [(strategy, t["coin"], t["side"], t["qty"], t["price_krw"], t.get("reason", ""), t["timestamp"]) for t in trades],
    )


def add_snapshot(conn, strategy: str, timestamp: str, total_value_krw: float, pnl_pct: float) -> None:
    conn.execute(
        "INSERT INTO snapshots (strategy, timestamp, total_value_krw, pnl_pct) VALUES (?,?,?,?)",
        (strategy, timestamp, total_value_krw, pnl_pct),
    )


def add_slot_values(conn, strategy: str, timestamp: str, values: dict[str, float]) -> None:
    """portfolio.slot_values_krw()가 계산한 코인별 평가금액을 그대로 한 사이클치
    시계열로 남긴다. 배분/손절선 등 매매 판단에는 전혀 쓰이지 않는 순수 진단용
    기록이다 (analysis_team risk 리포트 2026-11-22_1922 발견점 #2)."""
    if not values:
        return
    conn.executemany(
        "INSERT INTO slot_values (strategy, timestamp, coin, value_krw) VALUES (?,?,?,?)",
        [(strategy, timestamp, coin, value) for coin, value in values.items()],
    )


def recent_snapshots(conn, strategy: str, limit: int = 30) -> list[dict]:
    """시간순(오래된 것 먼저)으로 반환 — learner.recent_performance가 기대하는 순서."""
    rows = conn.execute(
        "SELECT timestamp, total_value_krw, pnl_pct FROM snapshots "
        "WHERE strategy = ? ORDER BY timestamp DESC LIMIT ?",
        (strategy, limit),
    ).fetchall()
    rows = list(reversed(rows))
    return [{"timestamp": r["timestamp"], "total_value_krw": r["total_value_krw"], "pnl_pct": r["pnl_pct"]} for r in rows]


def recent_trades(conn, strategy: str | None = None, limit: int = 20) -> list[dict]:
    if strategy:
        rows = conn.execute(
            "SELECT * FROM trades WHERE strategy = ? ORDER BY timestamp DESC LIMIT ?",
            (strategy, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM trades ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_meta(conn, key: str) -> dict | None:
    row = conn.execute("SELECT value_json FROM meta WHERE key = ?", (key,)).fetchone()
    return json.loads(row["value_json"]) if row else None


def set_meta(conn, key: str, value: dict) -> None:
    conn.execute(
        """INSERT INTO meta (key, value_json) VALUES (?, ?)
           ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json""",
        (key, json.dumps(value)),
    )


def get_params(conn, strategy: str) -> dict | None:
    return get_meta(conn, f"params:{strategy}")


def set_params(conn, strategy: str, params: dict) -> None:
    set_meta(conn, f"params:{strategy}", params)


def add_model_training(conn, record: dict) -> None:
    """LSTM 학습(최초 학습 또는 파인튜닝) 1회를 model_trainings 테이블에 누적 기록.
    기존 기록을 덮어쓰지 않음 — 학습할 때마다 새 행이 쌓여서 추이를 볼 수 있다.
    record 예시 키: coin, timestamp, model_type, feature_cols, seq_len, history_days,
                    data_start, data_end, n_samples, n_train, n_val, val_accuracy,
                    epochs, trained, reason"""
    conn.execute(
        """INSERT INTO model_trainings
           (coin, timestamp, model_type, feature_cols_json, seq_len, history_days,
            data_start, data_end, n_samples, n_train, n_val, val_accuracy, epochs,
            trained, reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            record["coin"], record["timestamp"], record.get("model_type", "lstm"),
            json.dumps(record.get("feature_cols", [])), record.get("seq_len"),
            record.get("history_days"), record.get("data_start"), record.get("data_end"),
            record.get("n_samples"), record.get("n_train"), record.get("n_val"),
            record.get("val_accuracy"), record.get("epochs"),
            1 if record.get("trained") else 0, record.get("reason", ""),
        ),
    )


def model_training_history(conn, coin: str | None = None, limit: int = 50) -> list[dict]:
    """학습 기록 조회, 최신순. coin 생략하면 전체 코인."""
    if coin:
        rows = conn.execute(
            "SELECT * FROM model_trainings WHERE coin = ? ORDER BY timestamp DESC LIMIT ?",
            (coin, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM model_trainings ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["feature_cols"] = json.loads(d.pop("feature_cols_json"))
        out.append(d)
    return out


def model_training_history_by_coins(conn, coins: list[str], limit_per_coin: int = 10) -> dict[str, list[dict]]:
    """model_training_history(coin=c)를 코인마다 반복 호출하던 N+1 쿼리 패턴을
    prediction_accuracy_by_coin()과 같은 윈도우 함수(ROW_NUMBER) 방식으로
    1쿼리에 합친다 (analysis_team storage 리포트 2026-11-22_1418_storage.md
    발견점 #1). dashboard.py가 쓰던 "코인별 최근 limit_per_coin건, 최신순"
    결과를 코인별 리스트로 묶어 돌려준다 — 각 코인의 리스트 자체는 기존
    model_training_history(coin=c, limit=limit_per_coin)의 반환값과 순서·
    형식(feature_cols_json 파싱 포함)이 동일하다. coins에 들어있는 코인은
    학습 기록이 전혀 없어도 빈 리스트로 키가 채워진다. coins가 비어있으면
    쿼리 없이 빈 dict."""
    if not coins:
        return {}
    placeholders = ",".join("?" for _ in coins)
    rows = conn.execute(
        f"""
        WITH ranked AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY coin ORDER BY timestamp DESC) AS rn
            FROM model_trainings
            WHERE coin IN ({placeholders})
        )
        SELECT * FROM ranked WHERE rn <= ? ORDER BY coin, rn
        """,
        (*coins, limit_per_coin),
    ).fetchall()
    out: dict[str, list[dict]] = {c: [] for c in coins}
    for r in rows:
        d = dict(r)
        d.pop("rn", None)
        d["feature_cols"] = json.loads(d.pop("feature_cols_json"))
        out[d["coin"]].append(d)
    return out


def add_prediction(conn, coin: str, predicted_at: str, prob_up: float, price_at_prediction: float) -> None:
    """LSTM이 이번 사이클에 낸 '다음 1분 상승확률' 예측 1건을 기록 (미확정 상태).
    다음 사이클에서 resolve_predictions()가 실제가를 채워 적중여부를 계산한다."""
    direction = "UP" if prob_up >= 0.5 else "DOWN"
    conn.execute(
        """INSERT INTO predictions (coin, predicted_at, prob_up, predicted_direction, price_at_prediction, resolved)
           VALUES (?,?,?,?,?,0)""",
        (coin, predicted_at, prob_up, direction, price_at_prediction),
    )


def resolve_predictions(conn, current_prices_krw: dict[str, float], limit: int = 5000) -> int:
    """아직 확정 안 된(resolved=0) 예측들 중, 예측 시점과 다른(=1사이클 지난) 것들을
    현재가로 확정짓는다. 예측방향(UP/DOWN)과 실제 가격변화 방향이 일치하면 correct=1.
    반환: 이번에 확정한 건수.

    평상시엔 resolved=0인 행이 코인 수만큼(수십 건)뿐이라 전체 조회가 가볍지만,
    가격 피드가 수일간 끊기는 장애 상황에서는 prune_stale_unresolved_predictions()가
    정리하기 전까지 매 사이클(1분)마다 미확정 행이 계속 누적된 채로 LIMIT 없이 전부
    읽혀, 가장 안 좋은 타이밍(장애 상황)에 사이클 비용이 커지는 구조였다
    (analysis_team storage 리포트 2026-11-23_0318 발견점 #1, synthesizer Top3 #1).
    limit으로 한 사이클에 처리할 상한을 두고, predicted_at 오래된 것부터 먼저
    처리해 남은 건 다음 사이클에서 이어서 확정하도록 한다. 평상시(미확정 건이
    limit 미만)에는 동작이 기존과 동일하다.

    resolved_at/elapsed_sec: 정상 cadence(1분 사이클)라면 예측 후 거의 항상
    바로 다음 사이클에서 확정되지만, LSTM 재학습 중에는 매매 사이클 자체가
    수분~15분 멈춰 있어 그 직전에 기록된 예측들이 실제로는 훨씬 늦게,
    더 긴 가격 변동 구간과 비교되어 확정된다. 이 "지연확정" 여부를 사후에
    구분할 수 있도록 확정 시각과 (확정시각 - predicted_at) 경과초를 함께
    남긴다 — correct 계산 자체(예측방향 vs 실제방향 비교)는 전혀 바뀌지
    않고, prediction_accuracy_by_coin()이 선택적으로 걸러낼 수 있는 근거만
    추가하는 변경이다(analysis_team storage 리포트 2026-12-01_1217
    발견점 #1, synthesizer Top3 #2)."""
    rows = conn.execute(
        "SELECT * FROM predictions WHERE resolved = 0 ORDER BY predicted_at ASC LIMIT ?",
        (limit,),
    ).fetchall()
    # 미확정 건마다 개별 UPDATE 왕복을 내지 않고, 한 번에 적용할 변경을 모아
    # executemany로 한 번에 묶어서 실행한다 (가격 피드 지연 등으로 미확정 건이
    # 일시적으로 쌓였을 때 N번 왕복이 생기는 걸 막는다). 결과는 기존과 동일.
    updates = []
    now_dt = datetime.now(timezone.utc)
    resolved_at = now_dt.isoformat()
    for r in rows:
        coin = r["coin"]
        if coin not in current_prices_krw:
            continue
        actual_price = current_prices_krw[coin]
        if actual_price == r["price_at_prediction"]:
            continue  # 가격이 안 바뀐 사이클이면 다음 기회에 확정 (방향 판단 불가)
        actual_direction = "UP" if actual_price > r["price_at_prediction"] else "DOWN"
        correct = 1 if actual_direction == r["predicted_direction"] else 0
        try:
            predicted_dt = datetime.fromisoformat(r["predicted_at"])
            elapsed_sec = max(0, int((now_dt - predicted_dt).total_seconds()))
        except (ValueError, TypeError):
            # predicted_at이 비정상 형식이어도(이론상 발생하지 않아야 하지만)
            # correct 확정 자체는 막지 않고, 경과시간만 알 수 없는 것으로 남긴다.
            elapsed_sec = None
        updates.append((actual_price, correct, resolved_at, elapsed_sec, r["id"]))
    if updates:
        conn.executemany(
            "UPDATE predictions SET resolved=1, actual_price=?, correct=?, "
            "resolved_at=?, elapsed_sec=? WHERE id=?",
            updates,
        )
    return len(updates)


def prune_predictions(conn, keep_days: int = 90) -> int:
    """predictions는 append-only로 사이클마다(설계상 1분 간격) 1행씩 영구
    누적되어 DB 파일 크기가 무한정 커진다 (analysis_team 리포트
    2026-11-21_2118_storage.md, synthesizer Top3 #3). 확정(resolved=1)되고
    keep_days일보다 오래된 행만 지운다 — 아직 확정 안 된(resolved=0) 행은
    건드리지 않아 resolve_predictions()의 다음 확정 처리에 영향이 없다.
    predicted_at은 ISO8601 UTC 문자열이라 문자열 비교로도 시간 순서가
    맞는다 (add_prediction()이 저장하는 형식과 동일).
    반환값: 삭제된 행 수."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
    cur = conn.execute(
        "DELETE FROM predictions WHERE resolved = 1 AND predicted_at < ?",
        (cutoff,),
    )
    return cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0


def prune_stale_unresolved_predictions(conn, keep_days: int = 7) -> int:
    """resolve_predictions()는 current_prices_krw에 해당 코인이 없으면 그냥
    continue하므로(420~444행 근처), 코인이 거래 유니버스에서 빠지거나 가격
    피드가 영구적으로 끊기면 그 코인의 예측 행들은 resolved=0으로 영원히
    남는다. prune_predictions()는 resolved=1인 행만 지우므로 이런 "고아
    미확정" 행은 보관주기 적용 대상에서 완전히 빠져 DB가 서서히 무한정
    커질 수 있다 (analysis_team 리포트 2026-11-22_1124_storage.md, synthesizer
    Top3 #2). 정상 케이스는 1사이클(1분) 안에 확정되므로, keep_days일
    (기본 7일)보다 오래 미확정 상태인 행은 확정 불가능한 고아 행으로 보고
    지운다. resolved=1인 행과 섞이지 않도록 resolved=0만 대상으로 하며,
    predicted_at은 ISO8601 UTC 문자열이라 문자열 비교로도 시간 순서가
    맞는다(prune_predictions와 동일한 방식). keep_days를 짧게 잡으면 가격
    피드가 며칠씩 끊겼다가 복구되는 정상 케이스의 미확정 행까지 지워질 수
    있어, 기본값은 평소 확정 소요시간(1분) 대비 넉넉한 7일로 둔다.
    반환값: 삭제된 행 수."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
    cur = conn.execute(
        "DELETE FROM predictions WHERE resolved = 0 AND predicted_at < ?",
        (cutoff,),
    )
    return cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0


def prune_snapshots(conn, keep_days: int = 365) -> int:
    """snapshots도 predictions와 동일하게 append-only로 사이클마다(1분 간격)
    전략 x 모드(reset/cumulative)별로 1행씩 영구 누적되는데, predictions만
    보관주기가 있고 snapshots는 빠져 있던 비일관성을 해소한다 (analysis_team
    리포트 2026-11-21_2221_storage.md). recent_snapshots()/learner.recent_performance()는
    항상 "최근 N개"(기본 30개)만 조회하므로 오래된 행을 지워도 튜닝 로직에는
    영향이 없다. predictions(90일)보다 keep_days를 길게(기본 365일) 잡은 것은,
    사람이 대시보드 등에서 장기 pnl 추이를 직접 들여다볼 수 있는 여지를
    predictions보다 넉넉히 남기기 위함(해당 리포트의 권고). timestamp는
    add_snapshot()이 저장하는 ISO8601 UTC 문자열이라 문자열 비교로도 시간
    순서가 맞는다(prune_predictions와 동일한 방식).
    반환값: 삭제된 행 수."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
    cur = conn.execute(
        "DELETE FROM snapshots WHERE timestamp < ?",
        (cutoff,),
    )
    return cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0


def prune_model_trainings(conn, keep_days: int = 365) -> int:
    """model_trainings도 predictions/snapshots와 동일한 append-only 누적
    테이블이라(재학습마다 코인당 1행) 보관주기가 빠져 있었다 (analysis_team
    리포트 2026-11-22_0221_storage.md, synthesizer Top3 #1). 다만 이 테이블은
    모듈 docstring(15~23행)이 명시한 대로 "이 모델이 언제, 어떤 데이터로
    학습됐고 정확도가 얼마였는지"를 시간순으로 전부 보존해 대시보드에서 모델
    성능 추이를 보는 용도라서, 성공한 학습 기록(trained=1)은 절대 지우지
    않는다 — keep_days보다 오래되고 실패한 학습 기록(trained=0)만 지운다.
    predictions(90일)보다 하루 재학습 횟수가 훨씬 적어(코인당 최대 10행/일)
    당장 급한 정리는 아니지만, 재학습 주기가 더 짧아질 경우를 대비한 사전
    조치다. timestamp는 add_model_training()이 저장하는 ISO8601 UTC
    문자열이라 문자열 비교로도 시간 순서가 맞는다(prune_predictions와 동일한
    방식). 반환값: 삭제된 행 수."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
    cur = conn.execute(
        "DELETE FROM model_trainings WHERE trained = 0 AND timestamp < ?",
        (cutoff,),
    )
    return cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0


def prune_slot_values(conn, keep_days: int = 90) -> int:
    """slot_values도 predictions/snapshots/model_trainings와 동일한 append-only
    누적 테이블(사이클마다 전략 x 코인 수만큼 insert)인데 유일하게 보관주기가
    빠져 있었다(analysis_team storage 리포트 2026-11-22_2018 발견점 #1,
    synthesizer Top3 #2). 이 테이블은 현재 dashboard.py/storage.py 어디서도
    조회하지 않는 순수 진단용 시계열(add_slot_values() 참고)이라 90일을
    지워도 매매 판단에는 영향이 없다. keep_days=90은 predictions(90일)와
    맞춰, 추후 "슬롯 쏠림이 언제부터 심해졌는지" 사후 분석 화면이 생기기
    전까지 활용 가능한 기간을 당장 무한 누적시키지 않으면서도 넉넉히 남겨둔
    것이다 — 실제로 그런 분석 화면이 만들어지면 keep_days를 재검토해야
    한다(해당 리포트의 트레이드오프 경고). timestamp는 add_slot_values()가
    저장하는 그대로의 문자열이라, 다른 prune_* 함수와 동일하게 문자열
    비교로도 시간 순서가 맞는다. 반환값: 삭제된 행 수."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
    cur = conn.execute(
        "DELETE FROM slot_values WHERE timestamp < ?",
        (cutoff,),
    )
    return cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0


def backup_database() -> str:
    """trading.db 전체를 날짜별 스냅샷(backups/trading.db.YYYY-MM-DD)으로
    복제한다. sqlite3의 Connection.backup()은 SQLite Online Backup API를
    감싼 표준 기능으로, 원본 DB에 다른 프로세스(main_loop/dashboard)가 쓰기
    중이어도 페이지 단위로 안전하게 복제하므로 매매 사이클에 영향이 없다 —
    기존 WAL/busy_timeout 재시도 로직과 별개로, 복제 대상이 되는 소스
    커넥션은 이 함수가 새로 열고 끝나면 바로 닫아 다른 커넥션의 잠금과
    간섭하지 않는다. 같은 날짜에 다시 호출되면 그날 백업 파일을 덮어써
    하루 1회 호출(main_loop의 일별 prune 블록) 전제와 맞는다 (analysis_team
    storage 리포트 2026-12-06_0017 발견점 #1, synthesizer Top3 #3).
    반환값: 생성된 백업 파일 경로(문자열). 실패하면 예외를 그대로 전파한다
    (호출부가 다른 prune 결과까지 함께 로그하므로, 여기서 예외를 삼키지
    않고 호출부의 try/except에서 처리하게 한다)."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dest_path = BACKUP_DIR / f"trading.db.{today_str}"
    src_conn = sqlite3.connect(str(DB_PATH))
    try:
        dest_conn = sqlite3.connect(str(dest_path))
        try:
            src_conn.backup(dest_conn)
        finally:
            dest_conn.close()
    finally:
        src_conn.close()
    return str(dest_path)


def prune_backups(keep_days: int = 14) -> int:
    """backup_database()가 만든 날짜별 백업 중 keep_days보다 오래된 파일을
    지운다. trading.db 크기만큼 디스크 사용량이 매일 추가되므로, prune_*
    함수들과 동일하게 무한 누적을 막는다 (analysis_team storage 리포트
    2026-12-06_0017 구체적 제안). 파일명이 예상 형식(trading.db.YYYY-MM-DD)이
    아니거나 삭제 중 OS 에러가 나면 그 파일은 건드리지 않고 건너뛴다.
    반환값: 삭제한 파일 수."""
    if not BACKUP_DIR.exists():
        return 0
    removed = 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
    prefix = "trading.db."
    for p in BACKUP_DIR.glob(f"{prefix}*"):
        date_part = p.name[len(prefix):]
        try:
            file_date = datetime.strptime(date_part, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if file_date < cutoff:
            try:
                p.unlink()
                removed += 1
            except OSError:
                continue
    return removed


def prediction_accuracy_by_coin(conn, limit_per_coin: int = 500, lookback_days: int = 14,
                                 coins: list[str] | None = None,
                                 max_elapsed_sec: int | None = None) -> list[dict]:
    """코인별 적중률 요약(각 항목의 형식: coin/total/correct/accuracy).

    max_elapsed_sec: 지정하면 resolve_predictions()가 기록한 elapsed_sec(확정까지
    걸린 실제 경과초)이 이 값을 넘는 행(재학습 등으로 사이클이 멈춰 뒤늦게
    확정된 예측)을 집계에서 제외한다. elapsed_sec이 NULL인 행(이 컬럼을 추가
    하기 전에 이미 확정됐던 과거 데이터)은 지연 여부를 알 수 없으므로 그대로
    포함해 기존 데이터의 표본이 갑자기 줄어들지 않게 한다. 기본값 None은 기존
    동작과 완전히 동일(필터 없음) — 호출부가 명시적으로 넘길 때만 걸러진다
    (analysis_team storage 리포트 2026-12-01_1217 발견점 #1, synthesizer
    Top3 #2 제안).

    이전에는 "SELECT DISTINCT coin"으로 코인 목록을 가져온 뒤 코인마다
    prediction_accuracy()를 별도 호출(쿼리 1+N회)해서, 코인 수가 늘어나면
    대시보드 새로고침마다 쿼리 수가 선형으로 늘어났다(analysis_team storage
    리포트 2026-11-22_0018 발견점 #1, synthesizer Top3 #3). "코인별 최근
    limit_per_coin건만 집계"하는 기존 제약은 SQLite 윈도우 함수(ROW_NUMBER,
    3.25+에서 지원 — 이 프로젝트의 sqlite3 표준 라이브러리는 통상 훨씬 최신
    버전을 포함)로 한 쿼리 안에서 그대로 재현해, 코인 수가 늘어나도 쿼리
    횟수는 항상 2회(코인 목록 1회 + 집계 1회)로 고정된다. resolved=1 건이
    전혀 없는 코인도 total=0, accuracy=None으로 결과에 포함되는 기존 동작을
    그대로 유지한다.

    ROW_NUMBER()는 "rn<=limit_per_coin" 필터를 파티션 안으로 밀어넣지 못해
    SQLite가 매번 코인별 resolved=1 전체 행을 끝까지 읽은 뒤에야 rn을 매길
    수 있다 — 이 함수가 dashboard.py의 15초 polling 핫패스에서 호출되는데,
    lstm_predictor가 코인당 1분에 1건씩 예측을 쌓아 PREDICTIONS_PRUNE_KEEP_DAYS
    (90일) 직전엔 코인당 최대 ~13만 행까지 쌓일 수 있어, 보관 기간이 늘수록
    매 polling 비용이 계속 커지는 구조였다(analysis_team storage 리포트
    2026-11-22_1818 발견점 #1, synthesizer Top3 #1). limit_per_coin건은
    정상 cadence(코인당 1분 1건)로는 수 시간 분량이므로, WHERE 절에 넉넉한
    시간 하한(기본 14일 — 제안된 3~7일보다 더 여유 있게 잡아 사이클이 드문
    코인도 500건을 놓치지 않도록 함)을 추가로 걸어 인덱스
    idx_predictions_resolved_coin_time(resolved, coin, predicted_at DESC)가
    그 구간만 훑고 멈추게 한다. predicted_at은 ISO8601 UTC 문자열이라
    문자열 비교로도 시간 순서가 맞는다(prune_predictions()와 동일한 방식).

    coins를 넘기면 "SELECT DISTINCT coin FROM predictions" 풀스캔(인덱스
    스캔이긴 하지만 레코드 수에 비례해 비용이 커짐)을 건너뛰고 그 목록을
    그대로 쓴다 — 호출부(dashboard.py)가 이미 들고 있는 코인 목록을 또
    조회하는 중복을 없앤다(analysis_team storage 리포트 2026-11-23_0017
    발견점 #1, synthesizer Top3 #1). coins가 None이면 기존처럼 DISTINCT로
    조회해, "거래 유니버스에서는 빠졌지만 predictions에 잔여 데이터가 남은
    과거 코인"도 누락 없이 집계되는 기존 동작을 그대로 유지한다."""
    if coins is None:
        coins = [r["coin"] for r in conn.execute("SELECT DISTINCT coin FROM predictions").fetchall()]
    if not coins:
        return []
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
    params: list = [cutoff]
    elapsed_filter = ""
    if max_elapsed_sec is not None:
        elapsed_filter = "AND (elapsed_sec IS NULL OR elapsed_sec <= ?)"
        params.append(max_elapsed_sec)
    params.append(limit_per_coin)
    rows = conn.execute(
        f"""
        WITH ranked AS (
            SELECT coin, correct,
                   ROW_NUMBER() OVER (PARTITION BY coin ORDER BY predicted_at DESC) AS rn
            FROM predictions
            WHERE resolved = 1 AND predicted_at >= ? {elapsed_filter}
        )
        SELECT coin, COUNT(*) AS total, SUM(correct) AS correct
        FROM ranked
        WHERE rn <= ?
        GROUP BY coin
        """,
        params,
    ).fetchall()
    agg_by_coin = {r["coin"]: (r["total"], r["correct"] or 0) for r in rows}
    out = []
    for c in coins:
        total, correct = agg_by_coin.get(c, (0, 0))
        out.append({
            "coin": c, "total": total, "correct": correct,
            "accuracy": round(correct / total, 4) if total else None,
        })
    return out


def stop_loss_counts_by_coin(conn, lookback_days: int = 90) -> list[dict]:
    """코인별 손절/강제청산 발생 횟수 집계 (기록용 — 트레이딩 로직은 전혀
    건드리지 않는 순수 조회).

    trades.side만으로는 손절 여부를 구분할 수 없다 — portfolio.py 기준
    롱 손절은 side="SELL"(일반 매도 신호와 동일), 숏 손절은
    side="SHORT_CLOSE"(일반 숏 청산과 동일), 숏 강제청산만 별도로
    side="SHORT_LIQUIDATED"다. 반면 check_stop_loss_and_liquidation()이
    남기는 reason은 항상 "손절 (...)" 또는 "강제청산 (...)"으로 시작하고,
    그 외 모든 거래(신호 매수/매도, 숏 진입, 숏->롱 전환 등)의 reason은
    이 두 접두어로 시작하지 않으므로 reason 접두어가 유일하게 믿을 수 있는
    구분 기준이다.

    지금 당장 코인별 손절선/배분을 바꾸기 위한 함수가 아니라, "변동성이 큰
    코인(예: DOGE)이 실제로 다른 코인보다 몇 배 더 자주 손절에 걸리는가"를
    먼저 데이터로 쌓아두기 위한 것이다 — 손절선/배분 자체를 바꾸는 건 실제
    운영 데이터를 봐야 판단 가능하다는 전제가 깔려 있다 (analysis_team risk
    리포트 2026-11-22_0517 구체적 제안 #2, synthesizer Top3 #3).

    trades는 predictions/snapshots/model_trainings/slot_values와 달리
    prune 대상이 아니라 실제 매매가 있었다는 1차 원장이라 계속 쌓이는데,
    이 함수와 simultaneous_stop_events()는 이 테이블 전체를 시간 하한 없이
    GROUP BY해 dashboard.py에서 15초마다 재조회한다 — 운영 기간이 길어질수록
    폴링 비용이 서서히 커지는 구조였다. trades 자체를 지우지는 않고(1차
    원장이라 삭제는 위험), prediction_accuracy_by_coin(lookback_days=14)와
    동일한 패턴으로 조회 측에만 lookback_days 하한을 추가한다 — "최근 패턴
    확인용" 참고 지표라 기본값은 더 넉넉하게 90일로 잡아 오래된 사례가 기본
    조회에서 너무 쉽게 빠지지 않게 한다 (analysis_team storage 리포트
    2026-11-22_2318 발견점 #1, 구체적 제안, synthesizer Top3 #3)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
    rows = conn.execute(
        """
        SELECT coin,
               SUM(CASE WHEN reason LIKE '손절%' THEN 1 ELSE 0 END) AS stop_loss_count,
               SUM(CASE WHEN reason LIKE '강제청산%' THEN 1 ELSE 0 END) AS liquidation_count,
               COUNT(*) AS total_count
        FROM trades
        WHERE (reason LIKE '손절%' OR reason LIKE '강제청산%') AND timestamp >= ?
        GROUP BY coin
        ORDER BY total_count DESC
        """,
        (cutoff,),
    ).fetchall()
    return [
        {
            "coin": r["coin"],
            "stop_loss_count": r["stop_loss_count"] or 0,
            "liquidation_count": r["liquidation_count"] or 0,
            "total_count": r["total_count"],
        }
        for r in rows
    ]


def simultaneous_stop_events(conn, lookback_days: int = 90) -> list[dict]:
    """같은 전략에서 같은 분(1분)에 2개 이상 코인이 동시에 손절/강제청산된
    사례 집계 (기록용 — 트레이딩 로직은 전혀 건드리지 않는 순수 조회).

    stop_loss_counts_by_coin()은 "코인별로 얼마나 자주 손절당하는가"(개별
    코인 리스크)를 보여주지만, "여러 코인이 한꺼번에 급락해 동시에 손절당하는
    시장 전체 충격"은 구분하지 못한다 — risk 리포트가 2회차 연속(2026-11-16,
    2026-11-22) 이 지표의 부재를 지적했고, 이번 회차에 trades.timestamp만으로
    새 스키마 없이 근사 가능함을 확인했다(analysis_team risk 리포트
    2026-11-22_1818 발견점 #3, 구체적 제안 #1).

    main_loop.py의 매매 사이클이 60초 간격이므로 timestamp를 분 단위
    (substr(timestamp,1,16))로 truncate하면 실제 사이클 경계와 거의
    일치한다 — 단, 사이클 경계(예: 59초/01초)에 걸친 동시 발생은 서로 다른
    분으로 나뉘어 놓칠 수 있는 느슨한 지표라는 점을 risk 리포트가 명시했다
    (참고용 지표, 정밀 신호 아님). timestamp는 ISO8601 문자열
    (YYYY-MM-DDTHH:MM:SS...)이라 앞 16자(분까지)만 잘라도 사전식 순서와
    시간 순서가 일치한다(prune_predictions() 등이 이미 쓰는 문자열 비교
    방식과 동일).

    stop_loss_counts_by_coin()과 같은 이유로, trades 전체를 시간 하한 없이
    GROUP BY하는 15초 폴링 비용 문제도 동일하게 적용된다 — 같은 lookback_days
    패턴을 그대로 적용한다 (analysis_team storage 리포트 2026-11-22_2318
    발견점 #1, 구체적 제안, synthesizer Top3 #3)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
    rows = conn.execute(
        """
        SELECT strategy, substr(timestamp, 1, 16) AS minute,
               COUNT(DISTINCT coin) AS coin_count,
               GROUP_CONCAT(DISTINCT coin) AS coins
        FROM trades
        WHERE (reason LIKE '손절%' OR reason LIKE '강제청산%') AND timestamp >= ?
        GROUP BY strategy, minute
        HAVING COUNT(DISTINCT coin) >= 2
        ORDER BY minute DESC
        """,
        (cutoff,),
    ).fetchall()
    return [
        {
            "strategy": r["strategy"],
            "minute": r["minute"],
            "coin_count": r["coin_count"],
            "coins": r["coins"],
        }
        for r in rows
    ]
