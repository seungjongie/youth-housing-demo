"""
청년 주거 금융 도우미 - Streamlit 프론트엔드
LangGraph StateGraph(graph.py)를 interrupt/Command(resume=...) 기반으로 그대로 구동한다.
계산은 100% calc_engine.py의 순수 파이썬 함수가 담당하며, 이 앱은 입력 수집/렌더링만 수행한다.
"""
from __future__ import annotations
import time
import uuid
import streamlit as st
from langgraph.types import Command

from graph import compiled_graph
from data import build_all_listings
from regions import SEOUL_DISTRICTS
from real_data import load_persona_finance_infos
from calc_engine import (
    calculate_kb_loan_advantage,
    decide_wolse_loan_priority,
    compare_loan_vs_opportunity_cost,
    compute_condition_match_breakdown,
)

st.set_page_config(page_title="청년 주거 금융 도우미", page_icon="🏠", layout="centered")

# 평/㎡ 변환 - 계산/State는 항상 ㎡로 유지하고, 화면 표시(입력 라벨/렌더링)만 평으로 보여준다.
M2_PER_PYEONG = 3.3058


def m2_to_pyeong(m2: float) -> float:
    return round((m2 or 0) / M2_PER_PYEONG, 1)


def pyeong_to_m2(pyeong: float) -> float:
    return round((pyeong or 0) * M2_PER_PYEONG, 1)


def size_unit_toggle(key: str) -> str:
    """평/㎡ 단위 토글. st.form 안에서는 다른 위젯 변경이 제출 전까지 반영이 안 되니
    (render_budget_step의 lease_type과 같은 이유), 반드시 폼 밖에서 호출해야 한다."""
    return st.radio("단위", ["평", "㎡"], horizontal=True, key=f"{key}_unit", label_visibility="collapsed")


def size_number_input(label: str, key: str, unit: str, default_m2: float) -> float:
    """unit에 맞는 number_input을 그리고, 항상 ㎡로 환산해서 반환한다."""
    if unit == "평":
        value = st.number_input(
            f"{label} (평)", min_value=0.0, value=m2_to_pyeong(default_m2), step=0.5, key=f"{key}_pyeong",
        )
        return pyeong_to_m2(value)
    value = st.number_input(
        f"{label} (㎡)", min_value=0.0, value=float(default_m2 or 0), step=1.0, key=f"{key}_m2",
    )
    return value


def inject_kb_theme():
    """KB 스타뱅킹 스타일(노란 포인트 컬러, 20px 라운드 카드, 소프트 섀도우) CSS를 앱 전체에 입힌다.
    Streamlit 내부 DOM의 data-testid/속성명은 버전에 따라 달라질 수 있어 구버전/신버전 선택자를
    함께 걸어둔다."""
    st.markdown(
        """
        <style>
        :root {
            --kb-accent: #FFBC00;
            --kb-accent-ink: #26282C;
            --kb-bg: #F4F5F7;
            --kb-surface: #FFFFFF;
            --kb-surface-muted: #F8F8FA;
            --kb-text: #26282C;
            --kb-text-secondary: #767B83;
            --kb-border: rgba(38, 40, 44, 0.10);
            --kb-shadow: 0 10px 28px rgba(38, 40, 44, 0.08);
            --kb-shadow-sm: 0 4px 12px rgba(38, 40, 44, 0.06);
            --kb-radius-lg: 20px;
            --kb-radius-md: 14px;
            --kb-radius-sm: 10px;
        }

        .stApp {
            background: var(--kb-bg);
            font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo",
                "Malgun Gothic", "Segoe UI", sans-serif;
        }

        .main .block-container {
            max-width: 480px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* 타이포그래피 위계 */
        h1 {
            color: var(--kb-text) !important;
            font-weight: 800 !important;
            font-size: 1.5rem !important;
            letter-spacing: -0.02em;
        }
        h2, h3 {
            color: var(--kb-text) !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em;
        }
        p, li, label, .stMarkdown, [data-testid="stMarkdownContainer"] p {
            color: var(--kb-text);
            line-height: 1.55;
        }
        [data-testid="stCaptionContainer"], .stCaption {
            color: var(--kb-text-secondary) !important;
            font-size: 0.84rem !important;
        }

        /* 구분선: 두꺼운 기본 hr 대신 얇고 은은하게 */
        [data-testid="stDivider"], hr {
            border-color: var(--kb-border) !important;
            margin: 1.1rem 0 !important;
        }

        /* st.container(border=True) -> 카드 (매물 카드 등) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--kb-surface);
            border-radius: var(--kb-radius-lg) !important;
            border: 1px solid var(--kb-border) !important;
            box-shadow: var(--kb-shadow);
            margin-bottom: 0.85rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            padding: 0.35rem 0.15rem;
        }

        /* st.metric -> 카드 */
        div[data-testid="stMetric"] {
            background: var(--kb-surface);
            border: 1px solid var(--kb-border);
            border-radius: var(--kb-radius-md);
            padding: 14px 16px;
            box-shadow: var(--kb-shadow-sm);
        }
        div[data-testid="stMetricValue"] { color: var(--kb-text) !important; font-weight: 800 !important; }
        div[data-testid="stMetricLabel"] { color: var(--kb-text-secondary) !important; font-weight: 600 !important; }

        /* 버튼: 기본은 카드형, primary는 KB 옐로우 */
        .stButton > button, .stFormSubmitButton > button {
            border-radius: var(--kb-radius-md) !important;
            font-weight: 700 !important;
            border: 1px solid var(--kb-border) !important;
            background: var(--kb-surface) !important;
            color: var(--kb-text) !important;
            transition: box-shadow 0.15s ease, transform 0.05s ease;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            box-shadow: var(--kb-shadow-sm);
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stFormSubmitButton > button[data-testid="stBaseButton-primary"] {
            background: var(--kb-accent) !important;
            color: var(--kb-accent-ink) !important;
            border: none !important;
            box-shadow: 0 8px 20px rgba(255, 188, 0, 0.35);
        }

        /* 알림 박스 (info/warning/error) */
        div[data-testid="stAlert"] {
            border-radius: var(--kb-radius-md) !important;
            border: none !important;
            box-shadow: var(--kb-shadow-sm);
        }

        /* 입력창: 브라우저 기본 룩 지우고 카드형으로 통일 */
        div[data-baseweb="input"], div[data-baseweb="select"] > div,
        div[data-baseweb="textarea"], div[data-baseweb="base-input"] {
            border-radius: var(--kb-radius-sm) !important;
            border: 1px solid var(--kb-border) !important;
            background: var(--kb-surface-muted) !important;
            box-shadow: none !important;
        }
        div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="textarea"]:focus-within {
            border-color: var(--kb-accent) !important;
        }
        input, textarea, select { color: var(--kb-text) !important; }

        /* number_input 증감 버튼도 카드 톤으로 */
        div[data-testid="stNumberInputStepDown"] button, div[data-testid="stNumberInputStepUp"] button {
            background: var(--kb-surface-muted) !important;
            border-color: var(--kb-border) !important;
        }

        /* radio: 가로 배치를 알약(pill) 그룹처럼 */
        div[role="radiogroup"] {
            gap: 0.4rem;
        }
        div[role="radiogroup"] label {
            background: var(--kb-surface);
            border: 1px solid var(--kb-border);
            border-radius: 999px;
            padding: 0.3rem 0.9rem;
        }
        div[role="radiogroup"] label:has(input:checked) {
            border-color: var(--kb-accent);
            background: rgba(255, 188, 0, 0.12);
        }

        /* multiselect 태그도 KB 톤 */
        span[data-baseweb="tag"] {
            background: var(--kb-accent) !important;
            color: var(--kb-accent-ink) !important;
        }

        /* 사이드바 */
        section[data-testid="stSidebar"] {
            background: var(--kb-surface);
            border-right: 1px solid var(--kb-border);
        }

        /* expander -> 카드 */
        div[data-testid="stExpander"] {
            border-radius: var(--kb-radius-lg) !important;
            border: 1px solid var(--kb-border) !important;
            box-shadow: var(--kb-shadow-sm);
            background: var(--kb-surface);
        }

        /* KB 색 배지/칩 - 매칭 근거 표시 등에서 재사용 */
        .kb-chip {
            display: inline-block;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin: 0.1rem 0.3rem 0.1rem 0;
        }
        .kb-chip-matched {
            background: rgba(255, 188, 0, 0.18);
            color: #8A6100;
            border: 1px solid rgba(255, 188, 0, 0.55);
        }
        .kb-chip-unmatched {
            background: var(--kb-surface-muted);
            color: var(--kb-text-secondary);
            border: 1px solid var(--kb-border);
        }
        .kb-chip-excluded {
            background: rgba(38, 40, 44, 0.06);
            color: var(--kb-text-secondary);
            border: 1px solid var(--kb-border);
            text-decoration: line-through;
        }

        /* 정보 목록 행 (마이데이터 조회 카드 등) - 큰 st.metric 숫자 대신 실제 금융앱처럼
           아이콘 + 라벨 + 값을 한 줄에 작게 배치 */
        .kb-info-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.45rem 0.1rem;
            font-size: 0.9rem;
            border-bottom: 1px solid var(--kb-border);
        }
        .kb-info-row:last-child { border-bottom: none; }
        .kb-info-label { color: var(--kb-text-secondary); }
        .kb-info-value { font-weight: 700; color: var(--kb-text); }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_kb_theme()

STEP_LABELS = {
    None: "① 재정 정보 확인",
    "confirm_budget_and_lease_pref": "② 예산 추천 · 임차 유형 선택",
    "collect_preference_slots": "③ 희망 조건 입력",
    "done": "⑦ 최종 리포트",
}
STEP_ORDER = [None, "confirm_budget_and_lease_pref", "collect_preference_slots", "done"]


# ---------------------------------------------------------------------------
# 세션 상태 초기화
# ---------------------------------------------------------------------------

if "all_listings" not in st.session_state:
    st.session_state.all_listings = build_all_listings()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "result" not in st.session_state:
    st.session_state.result = None
if "view" not in st.session_state:
    st.session_state.view = "list"
if "detail_target" not in st.session_state:
    st.session_state.detail_target = None


@st.cache_data
def _load_personas():
    """customer_persona.csv 100명 로드 (마이데이터 불러오기 데모용, 캐싱해서 매 rerun마다 다시 읽지 않음)."""
    return load_persona_finance_infos()


def reset_session():
    st.session_state.thread_id = None
    st.session_state.result = None
    st.session_state.view = "list"
    st.session_state.detail_target = None


def get_config():
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def get_current_interrupt():
    result = st.session_state.result
    if not result:
        return None
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    return interrupts[0].value


def resume_search_with_preference(new_preference: dict):
    """
    새 세션(재정 정보 재입력)을 만들지 않고, 같은 스레드에서 collect_preference_node 직후로
    체크포인트를 되돌려 조건만 바꿔서 다시 검색한다 (finance_info/budget_recommendation은 그대로 유지).
    """
    config = get_config()
    compiled_graph.update_state(
        config,
        {"preference": new_preference, "retry_count": 0, "preference_before_expand": None},
        as_node="collect_preference_node",
    )
    result = compiled_graph.invoke(None, config)
    st.session_state.result = result
    st.session_state.view = "list"
    st.session_state.detail_target = None
    st.rerun()


# ---------------------------------------------------------------------------
# 사이드바
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("🏠 청년 주거 금융 도우미")
    st.caption("LangGraph StateGraph 데모 · Streamlit")

    if st.session_state.thread_id:
        interrupt_val = get_current_interrupt()
        current_step = interrupt_val["type"] if interrupt_val else "done"
        st.subheader("진행 단계")
        for step_key in STEP_ORDER:
            label = STEP_LABELS[step_key]
            if step_key == current_step:
                st.markdown(f"**➡️ {label}**")
            else:
                st.markdown(f"&nbsp;&nbsp;{label}", unsafe_allow_html=True)

    st.divider()
    if st.button("🔄 새 세션 시작", use_container_width=True):
        reset_session()
        st.rerun()

    with st.expander("그래프 구조"):
        st.code(
            "START\n"
            "→ ① analyze_finance_node\n"
            "→ ② recommend_budget_node [interrupt]\n"
            "→ ③ collect_preference_node [interrupt, 반복]\n"
            "→ ④ search_housing_node (SQL Hard Filter)\n"
            "→ ⑤ filter_text_cond_node (Semantic)\n"
            "   ├─ 매물 있음 → ⑥a case1_kb_match_node\n"
            "   └─ 매물 없음 → ⑥b case2_kb_expand_node\n"
            "         ├─ 재검색(1회) → ④ 복귀\n"
            "         └─ 실패 → ⑥c case2b_fallback_node\n"
            "→ ⑦ generate_report_node → END",
            language="text",
        )


# ---------------------------------------------------------------------------
# STEP 0: 세션 시작 전 - 재정 정보 입력
# ---------------------------------------------------------------------------

def _start_with_finance_info(finance_info: dict):
    thread_id = str(uuid.uuid4())
    st.session_state.thread_id = thread_id
    initial_state = {
        "all_listings": st.session_state.all_listings,
        "retry_count": 0,
        "finance_info": finance_info,
    }
    result = compiled_graph.invoke(initial_state, get_config())
    st.session_state.result = result
    st.rerun()


def render_mydata_lookup():
    """마이데이터 연동을 가정한 데모: 고객ID로 재정 정보를 불러와 그대로 시작한다.
    실제로는 CSV 목업(customer_persona.csv)이며, 화면에도 이 사실을 그대로 밝힌다."""
    personas = _load_personas()
    persona_map = {p["customer_id"]: p["finance_info"] for p in personas}

    customer_id = st.selectbox("고객ID 선택", [""] + list(persona_map.keys()))
    if not customer_id:
        st.caption("고객ID를 선택하면 마이데이터에서 재정 정보를 불러옵니다.")
        return

    # MOCK: 실제 MyData 연동 전까지의 임시 처리. 진짜 API를 호출하는 것처럼 느껴지도록
    # 고객ID당 한 번만(세션 내) 짧은 로딩 연출을 넣는다 — 매 rerun마다 다시 보이면 오히려
    # 어색해서, 이미 한 번 불러온 ID는 다시 스피너 없이 바로 보여준다.
    loaded_key = f"_mydata_loaded_{customer_id}"
    if not st.session_state.get(loaded_key):
        with st.spinner("마이데이터에서 재정 정보를 불러오는 중이에요..."):
            time.sleep(1.2)
        st.session_state[loaded_key] = True

    fi = persona_map[customer_id]
    with st.container(border=True):
        st.markdown(f"**{customer_id}** 님의 재정 정보")
        info_rows = [
            ("🎂", "나이", f"{fi['age']}세"),
            ("📊", "신용등급", fi["credit_score_band"]),
            ("💵", "월 소득", f"{fi['monthly_income']:,}만원"),
            ("💳", "월 지출", f"{fi['monthly_expense']:,}만원"),
            ("🏦", "유동 자산", f"{fi['liquid_assets']:,}만원"),
            ("📈", "투자 성향", fi.get("investment_product_type") or "없음"),
        ]
        rows_html = "".join(
            f'<div class="kb-info-row"><span class="kb-info-label">{icon} {label}</span>'
            f'<span class="kb-info-value">{value}</span></div>'
            for icon, label, value in info_rows
        )
        st.markdown(rows_html, unsafe_allow_html=True)
        st.caption(
            "⚠️ 데모용 마이데이터 목업(customer_persona.csv)입니다. 실 서비스에서는 이 화면이 "
            "CB사 신용정보·은행 계좌·자산 API 실측값으로 채워집니다."
        )

    if st.button("이 정보로 시작하기 →", type="primary", use_container_width=True):
        _start_with_finance_info(fi)


def render_start_screen():
    st.title("🏠 청년 주거 금융 도우미")
    st.write("마이데이터로 불러온 재정 정보를 바탕으로 적정 예산을 계산하고, 조건에 맞는 매물과 청년 대출 상품을 추천합니다.")
    render_mydata_lookup()


# ---------------------------------------------------------------------------
# STEP 2: 예산 확인 + 전세/월세 선호 (recommend_budget_node interrupt)
# ---------------------------------------------------------------------------

def render_budget_step(interrupt_val: dict):
    st.title("② 적정 예산 추천")
    budget = interrupt_val["budget_recommendation"]

    c1, c2, c3 = st.columns(3)
    c1.metric("월 여유자금", f"{budget['free_cash']:,}만원")
    c2.metric("추천 월세 (RIR 30%)", f"{budget['recommended_monthly_rent']:,}만원")
    c3.metric("최대 보증금", f"{budget['affordable_deposit_max']:,}만원")
    st.caption("※ 국토교통부 주거실태조사 기준 청년가구 평균 RIR은 18.9~22.2% 수준입니다. 본 추천치(30%)는 상한선 기준입니다.")

    st.divider()
    # lease_type은 폼 밖에 둬야 선택하는 즉시 반영된다 (st.form 안에서는 제출 전까지 다른 위젯의
    # 변경이 화면에 반영되지 않아, 안에 두면 "월세 필드 조건부 표시"가 한 박자 늦게 따라온다).
    lease_type = st.radio("임차 유형", ["전세", "월세"], horizontal=True, key="budget_lease_type")
    with st.form("budget_form"):
        deposit = st.number_input(
            "희망 보증금 (만원)", min_value=0,
            value=min(budget["affordable_deposit_max"], 5000), step=100,
        )
        if lease_type == "월세":
            monthly_rent = st.number_input(
                "희망 월세 (만원)", min_value=0,
                value=budget["recommended_monthly_rent"], step=5,
            )
        else:
            monthly_rent = 0
        submitted = st.form_submit_button("다음 →", type="primary", use_container_width=True)

    if submitted:
        resume_val = {
            "lease_type": lease_type,
            "deposit": deposit,
            "monthly_rent": monthly_rent if lease_type == "월세" else 0,
        }
        result = compiled_graph.invoke(Command(resume=resume_val), get_config())
        st.session_state.result = result
        st.rerun()


# ---------------------------------------------------------------------------
# STEP 3: 희망 조건 슬롯필링 (collect_preference_node interrupt)
# ---------------------------------------------------------------------------

def render_preference_step(interrupt_val: dict):
    st.title("③ 희망 조건 입력")
    current = interrupt_val.get("current_preference", {})
    st.caption(f"현재까지 확인된 조건: {current.get('lease_type', '-')} · 보증금 {current.get('deposit', 0):,}만원"
               + (f" · 월세 {current.get('monthly_rent', 0)}만원" if current.get("lease_type") == "월세" else ""))

    size_unit = size_unit_toggle("pref_min_size")
    with st.form("pref_form"):
        regions = st.multiselect(
            "희망 지역 (서울 25개 자치구, 미선택 시 전체)", SEOUL_DISTRICTS,
        )
        min_size = size_number_input("최소 평수", "pref_min_size", size_unit, 30.0)
        max_admin_fee = st.number_input("최대 관리비 (만원)", min_value=0, value=6, step=1)
        unstructured_conditions = st.text_area(
            "추가로 원하는 조건 (자유롭게 입력, 선택)",
            placeholder="예: 햇빛 잘 드는 역세권 원룸, 반지하 제외",
        )
        submitted = st.form_submit_button("매물 검색 시작 →", type="primary", use_container_width=True)

    if submitted:
        resume_val = {
            "region": regions,
            "min_size": min_size,
            "max_admin_fee": max_admin_fee,
            "unstructured_conditions": unstructured_conditions,
        }
        result = compiled_graph.invoke(Command(resume=resume_val), get_config())
        st.session_state.result = result
        st.rerun()


# ---------------------------------------------------------------------------
# STEP 4: 최종 리포트
# ---------------------------------------------------------------------------

def _condition_chips_html(preference: dict, listing: dict) -> str:
    """자유 텍스트 조건에 대해, 이 매물이 어떤 걸 만족했는지 KB색 칩으로 표시할 HTML을 만든다.
    숫자 유사도 점수 대신 "무엇이 매칭됐는지"를 직접 보여주는 게 더 직관적이라는 판단으로,
    수치 배지가 아니라 칩(chip) 나열 방식을 쓴다."""
    if not (preference.get("unstructured_conditions") or "").strip():
        return ""
    breakdown = compute_condition_match_breakdown(listing, preference)
    chips = []
    for clause in breakdown["matched_clauses"]:
        chips.append(f'<span class="kb-chip kb-chip-matched">✓ {clause}</span>')
    for term in breakdown["respected_exclusions"]:
        chips.append(f'<span class="kb-chip kb-chip-matched">✓ {term} 없음</span>')
    for clause in breakdown["unmatched_clauses"]:
        chips.append(f'<span class="kb-chip kb-chip-unmatched">{clause} 미확인</span>')
    return "".join(chips)


def _inline_financing_html(sim: dict) -> str:
    """업셀 매물 카드 안에 바로 보여줄 압축된 자금 플래닝 요약 칩."""
    chips = []
    if "product" in sim:  # 월세대출 계열 (decide_wolse_loan_priority 결과)
        if sim.get("decision") == "unavailable":
            return f'<span class="kb-chip kb-chip-unmatched">⚠️ 대출 매칭 불가: {sim.get("reason")}</span>'
        product = sim["product"]
        if sim["decision"] == "bojeungbu":
            chips.append(f'<span class="kb-chip kb-chip-matched">💰 보증부월세대출 · 월이자 {product["total_monthly_interest_10k"]}만원</span>')
            chips.append(f'<span class="kb-chip kb-chip-matched">현금흐름 +{product["net_monthly_cashflow_improvement"]:,}만원/월</span>')
        else:
            chips.append(f'<span class="kb-chip kb-chip-matched">💰 {product["product_name"]} · 금리 {product["effective_rate"]}%</span>')
            chips.append(f'<span class="kb-chip kb-chip-matched">한도 {product["limit"]:,}만원</span>')
    else:  # 전세자금대출 (calculate_kb_loan_advantage 결과)
        chips.append(f'<span class="kb-chip kb-chip-matched">💰 {sim["selected_product"]} · 금리 {sim["effective_rate"]}%</span>')
        chips.append(f'<span class="kb-chip kb-chip-matched">월이자 {sim["monthly_interest_10k"]}만원</span>')
        if sim.get("dsr_warning"):
            chips.append('<span class="kb-chip kb-chip-excluded">⚠️ DSR 40% 초과</span>')
    return "".join(chips)


def render_listing_card(
    listing: dict,
    select_key: str | None = None,
    preference: dict | None = None,
    inline_sim: dict | None = None,
) -> bool:
    """매물 카드를 렌더링한다.
    - preference가 주어지면 자유 텍스트 조건 매칭 근거를 칩으로 보여준다 ("왜 추천됐는지").
    - inline_sim이 주어지면(업셀 매물) 대출 자금 플래닝 요약을 카드 안에 바로 보여준다.
    - select_key가 주어지면 카드 안에 '상세 리포트' 버튼도 넣고 클릭 여부를 반환한다.
    """
    clicked = False
    with st.container(border=True):
        st.markdown(f"**{listing['id']} · {listing['region']}** &nbsp; `{listing['lease_type']}`")
        rent_str = f" · 월세 {listing['monthly_rent']}만원" if listing["monthly_rent"] else ""
        st.write(f"보증금 {listing['deposit']:,}만원{rent_str} · {m2_to_pyeong(listing['size_m2'])}평({listing['size_m2']}㎡) · 관리비 {listing['admin_fee']}만원 · {listing['built_year']}년 준공")
        st.caption(listing.get("description", ""))

        chip_html = _condition_chips_html(preference, listing) if preference else ""
        if inline_sim:
            chip_html += _inline_financing_html(inline_sim)
        if chip_html:
            st.markdown(chip_html, unsafe_allow_html=True)

        if select_key:
            clicked = st.button("📋 이 매물 상세 리포트", key=select_key, use_container_width=True)
    return clicked


def render_loan_sim_details(sim: dict):
    """대출 시뮬레이션 결과부만 렌더링한다 (매물 카드는 호출부가 이미 그렸다고 가정).
    나열식 불릿 대신, 숫자만 굵게 강조한 서술형 문장으로 풀어서 이해하기 쉽게 보여준다."""
    if "product" in sim:  # decide_wolse_loan_priority 결과 (월세대출)
        product = sim["product"]
        if sim["decision"] == "unavailable":
            st.warning(f"대출 상품 매칭 불가: {sim['reason']}")
            return
        if sim["decision"] == "bojeungbu":
            st.write(
                f"이 매물은 **청년전용 보증부월세대출**로 보증금 **{product['deposit_loan_amount']:,}만원**과 "
                f"월세 **{product['rent_loan_monthly']:,}만원**까지 대출을 받을 수 있어요."
            )
            st.write(
                f"월 이자 부담은 **{product['total_monthly_interest_10k']}만원**이고, "
                f"이 대출을 쓰면 월 현금흐름이 **{product['net_monthly_cashflow_improvement']:,}만원** 개선돼요."
            )
            st.caption(f"{sim['reason']} · {product['note']}")
        else:
            st.write(
                f"이 매물은 **{product['product_name']}**로 최대 **{product['limit']:,}만원**까지 "
                f"금리 **{product['effective_rate']}%**(기본 {product['base_rate']}% - 이자지원 {product['interest_support']}%p)로 "
                f"빌릴 수 있어요."
            )
            st.write(f"상환 방식은 **{product['repayment']}**이에요.")
            st.caption(sim["reason"])
    else:  # calculate_kb_loan_advantage 결과 (전세자금대출)
        st.write(
            f"이 매물은 **{sim['selected_product']}**로 보증금 **{sim['loan_amount']:,}만원**까지 빌릴 수 있어요. "
            f"금리는 **{sim['effective_rate']}%**로, 월 이자는 **{sim['monthly_interest_10k']}만원** 수준이에요."
        )
        if sim["dsr_ratio"] is not None:
            dsr_pct = sim["dsr_ratio"] * 100
            if sim.get("dsr_warning"):
                st.write(f"월 소득 대비 이자 비율(DSR)은 **{dsr_pct:.1f}%**로 꽤 높은 편이에요.")
            else:
                st.write(f"월 소득 대비 이자 비율(DSR)은 **{dsr_pct:.1f}%**로 낮은 편이라, 무리 없이 감당할 수 있는 대출이에요.")
        if sim.get("dsr_warning"):
            st.error("⚠️ DSR 경고: 월 이자 부담이 소득의 40%를 초과합니다. 대출 실행 전 상환 계획을 재검토하세요.")


def compute_opportunity_cost_for_sim(sim: dict, finance_info: dict):
    """개별 대출 시뮬레이션 하나에 대해 기회비용 비교를 계산한다.
    build_opportunity_cost_analysis()와 같은 원금 선택 규칙(목돈 성격=대출원금, 월단위 흐름=월적립액)을
    특정 sim 하나에 대해서만 적용한 버전."""
    if "product" in sim:  # 월세대출 (decide_wolse_loan_priority 결과)
        if sim.get("decision") != "bojeungbu":
            return None  # KB 청년 맞춤형 월세자금대출은 실행 금액 미정이라 비교 대상 제외
        monthly_interest = sim["product"].get("total_monthly_interest_10k")
        monthly_investment = finance_info.get("monthly_recurring_investment", 0) or 0
        if monthly_interest is None or monthly_investment <= 0:
            return None
        return compare_loan_vs_opportunity_cost(
            finance_info, monthly_interest, monthly_investment, "매달 적립하는 투자금을 계속 투자했다면"
        )
    else:  # 전세자금대출 (calculate_kb_loan_advantage 결과)
        monthly_interest = sim.get("monthly_interest_10k")
        loan_amount = sim.get("loan_amount")
        if monthly_interest is None or not loan_amount:
            return None
        return compare_loan_vs_opportunity_cost(
            finance_info, monthly_interest, loan_amount, "대출 원금을 계속 투자했다면"
        )


def render_opportunity_cost_block(opp: dict):
    st.divider()
    st.subheader("⚖️ 대출 실행 vs 투자 유지 비교")
    oc1, oc2, oc3 = st.columns(3)
    oc1.metric("대출 월 이자", f"{opp['monthly_loan_interest']:,}만원")
    oc2.metric("투자 유지 시 기대 월수익", f"{opp['monthly_opportunity_gain']:,}만원")
    oc3.metric("결론", "대출이 유리" if opp["conclusion"] == "loan_better" else "투자 정리가 유리")
    st.write(opp["message"])
    st.caption(
        f"비교 기준: {opp['opportunity_principal_label']} "
        f"(원금 {opp['opportunity_principal']:,}만원, 기대수익률 연 {opp['investment_expected_return_rate']}%)"
    )
    for note in opp["disclaimers"]:
        st.caption(f"⚠️ {note}")


def render_listing_detail_page(report: dict, finance_info: dict):
    """매물 1건을 고른 뒤 보는 한 장짜리 상세 리포트 페이지 (목록 화면과 분리된 별도 화면)."""
    target = st.session_state.detail_target or {}
    kind = target.get("kind")
    matched = report.get("matched_listings", [])
    final_preference = report.get("final_preference", {})

    listing, sim = None, None
    if kind == "matched":
        listing = next((l for l in matched if l["id"] == target.get("id")), None)
        if listing is not None:
            if final_preference.get("lease_type") == "월세":
                sim = decide_wolse_loan_priority(finance_info, listing)
            else:
                sim = calculate_kb_loan_advantage(listing, final_preference, finance_info)
    elif kind == "kb_upsell":
        sim = report.get("kb_loan_simulation")
        listing = sim.get("listing") if sim else None
    elif kind == "wolse_upsell":
        sim = report.get("wolse_upsell_simulation")
        listing = sim.get("listing") if sim else None

    if st.button("← 목록으로 돌아가기", use_container_width=True):
        st.session_state.view = "list"
        st.rerun()

    if listing is None:
        st.error("매물 정보를 찾을 수 없습니다. 목록으로 돌아가주세요.")
        return

    st.divider()
    st.title(f"📋 {listing['id']} 상세 리포트")
    with st.container(border=True):
        st.subheader(f"{listing['region']} · {listing['lease_type']}")
        rent_str = f" · 월세 {listing['monthly_rent']}만원" if listing["monthly_rent"] else ""
        st.write(f"보증금 {listing['deposit']:,}만원{rent_str} · {m2_to_pyeong(listing['size_m2'])}평({listing['size_m2']}㎡) · 관리비 {listing['admin_fee']}만원 · {listing['built_year']}년 준공")
        st.caption(listing.get("description", ""))
        chip_html = _condition_chips_html(final_preference, listing)
        if chip_html:
            st.markdown(chip_html, unsafe_allow_html=True)

    st.divider()
    if sim:
        st.caption(
            "ℹ️ 아래는 대출 상품 정보 제공이며, 특정 상품 가입을 권유하는 내용이 아닙니다. "
            "대출 한도 내라는 것이 상환 가능함을 의미하지 않으니, 상환 계획은 신중히 검토해주세요."
        )
        render_loan_sim_details(sim)
        opp = compute_opportunity_cost_for_sim(sim, finance_info)
        if opp:
            render_opportunity_cost_block(opp)
    else:
        st.info("이 매물에 적용 가능한 대출 상품을 찾지 못했습니다.")


def render_adjust_form(final_preference: dict):
    """매칭/no_match 여부와 무관하게, 리포트에서 조건만 바꿔 바로 재검색할 수 있는 폼."""
    is_wolse = final_preference.get("lease_type") == "월세"
    st.subheader("🔧 조건 수정하기")
    st.caption("재정 정보는 그대로 두고, 조건만 바꿔서 다시 검색해볼 수 있어요.")
    with st.expander("조건 펼쳐서 수정하기"):
        size_unit = size_unit_toggle("adjust_min_size")
        with st.form("adjust_form"):
            current_regions = [r for r in (final_preference.get("region") or []) if r in SEOUL_DISTRICTS]
            adj_region = st.multiselect("희망 지역", SEOUL_DISTRICTS, default=current_regions)
            adj_min_size = size_number_input(
                "최소 평수", "adjust_min_size", size_unit, final_preference.get("min_size", 0),
            )
            adj_max_admin_fee = st.number_input(
                "최대 관리비 (만원)", min_value=0, value=int(final_preference.get("max_admin_fee", 0) or 0), step=1,
            )
            adj_deposit = st.number_input(
                "희망 보증금 (만원)", min_value=0, value=int(final_preference.get("deposit", 0) or 0), step=100,
            )
            if is_wolse:
                adj_monthly_rent = st.number_input(
                    "희망 월세 (만원)", min_value=0,
                    value=int(final_preference.get("monthly_rent", 0) or 0), step=5,
                )
            else:
                adj_monthly_rent = 0
            adj_unstructured = st.text_area(
                "추가 조건", value=final_preference.get("unstructured_conditions", ""),
            )
            adj_submitted = st.form_submit_button("이 조건으로 재검색 →", type="primary", use_container_width=True)

        if adj_submitted:
            new_preference = {
                **final_preference,
                "region": adj_region,
                "min_size": adj_min_size,
                "max_admin_fee": adj_max_admin_fee,
                "deposit": adj_deposit,
                "monthly_rent": adj_monthly_rent,
                "unstructured_conditions": adj_unstructured,
            }
            resume_search_with_preference(new_preference)


def render_report(report: dict):
    finance_info = (st.session_state.result or {}).get("finance_info", {})

    if report["status"] == "matched" and st.session_state.view == "detail":
        render_listing_detail_page(report, finance_info)
        return

    st.title("⑦ 최종 리포트")

    budget = report.get("budget_recommendation") or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("월 여유자금", f"{budget.get('free_cash', 0):,}만원")
    c2.metric("추천 월세", f"{budget.get('recommended_monthly_rent', 0):,}만원")
    c3.metric("최대 보증금", f"{budget.get('affordable_deposit_max', 0):,}만원")

    st.divider()

    unavailable_regions = report.get("unavailable_regions") or []
    if unavailable_regions:
        st.info(f"📍 다음 희망 지역은 매물 준비 중입니다: {', '.join(unavailable_regions)}")

    auto_relaxed = report.get("auto_relaxed_fields") or []
    if auto_relaxed:
        changes_text = ", ".join(f"{c['label']} {c['before']:,}→{c['after']:,}" for c in auto_relaxed)
        st.info(f"🔄 매물이 없어 다음 조건이 자동으로 완화되었습니다: {changes_text}")

    semantic_excluded = report.get("semantic_excluded_counts") or {}
    if semantic_excluded:
        parts = ", ".join(f"'{term}' {count}건" for term, count in semantic_excluded.items())
        st.info(f"🚫 다음 제외 조건 때문에 안 보이게 된 매물이 있어요: {parts}")

    if report["status"] == "no_match":
        st.warning(report["message"])
        final_preference = report["final_preference"]

        suggestions = report.get("relaxation_suggestions") or []
        if suggestions:
            st.subheader("💡 이렇게 조건을 완화하면 매물이 나올 수 있어요")
            st.caption("재정 정보를 처음부터 다시 입력할 필요 없이, 아래 버튼으로 조건만 바꿔서 바로 재검색합니다.")
            for i, s in enumerate(suggestions):
                extra = f" ({', '.join(s['expanded_regions'])})" if s.get("expanded_regions") else ""
                sc1, sc2 = st.columns([4, 1])
                sc1.write(f"**{s['label']}{extra}** → {s['count']}건")
                if sc2.button("적용", key=f"apply_suggestion_{i}", use_container_width=True):
                    new_preference = {**final_preference, **s["patch"]}
                    resume_search_with_preference(new_preference)
        else:
            st.caption("현재 데이터에서는 개별 조건 완화만으로 매칭 가능한 매물을 찾지 못했습니다. 아래에서 직접 조정해보세요.")

        st.divider()
        render_adjust_form(final_preference)

        st.write("최종(완화 후) 희망 조건")
        st.json(final_preference)
        st.caption(f"재검색 횟수: {report.get('retry_count', 0)}회 (최대 1회 허용)")
    else:
        final_preference = report.get("final_preference", {})
        matched = report.get("matched_listings", [])
        kb_sim = report.get("kb_loan_simulation")
        wolse_upsell_sim = report.get("wolse_upsell_simulation")

        st.subheader(f"🏘️ 조건에 맞는 매물 ({len(matched)}건)")
        if matched:
            st.caption("매물을 눌러보면 그 매물만 따로 상세 리포트 페이지로 볼 수 있어요. 노란 칩은 만족한 조건, 회색 칩은 아직 확인 안 된 조건이에요.")
            for listing in matched:
                if render_listing_card(
                    listing, select_key=f"select_matched_{listing['id']}", preference=final_preference,
                ):
                    st.session_state.detail_target = {"kind": "matched", "id": listing["id"]}
                    st.session_state.view = "detail"
                    st.rerun()
        else:
            st.write("정확히 예산 이내로 매칭된 매물은 없습니다. 아래 업셀 매물을 참고하세요.")

        if kb_sim or wolse_upsell_sim:
            st.divider()
            st.subheader("💰 대출을 받으면 이런 집도 볼 수 있어요")
            st.caption("희망 조건보다 조금 비싸지만, 대출을 더하면 계약할 수 있는 매물이에요. 자금 정보는 카드에 바로 떠요.")
            if kb_sim and kb_sim.get("listing"):
                if render_listing_card(
                    kb_sim["listing"], select_key="select_kb_upsell",
                    preference=final_preference, inline_sim=kb_sim,
                ):
                    st.session_state.detail_target = {"kind": "kb_upsell"}
                    st.session_state.view = "detail"
                    st.rerun()
            if wolse_upsell_sim and wolse_upsell_sim.get("listing"):
                if render_listing_card(
                    wolse_upsell_sim["listing"], select_key="select_wolse_upsell",
                    preference=final_preference, inline_sim=wolse_upsell_sim,
                ):
                    st.session_state.detail_target = {"kind": "wolse_upsell"}
                    st.session_state.view = "detail"
                    st.rerun()

        st.caption(f"재검색 횟수: {report.get('retry_count', 0)}회")

        st.divider()
        render_adjust_form(report.get("final_preference", {}))

    st.divider()
    with st.expander("🔍 최종 State (디버그)"):
        st.json(report)


# ---------------------------------------------------------------------------
# 라우팅
# ---------------------------------------------------------------------------

if not st.session_state.thread_id:
    render_start_screen()
else:
    interrupt_val = get_current_interrupt()
    if interrupt_val is None:
        final_report = st.session_state.result.get("final_report")
        if final_report:
            render_report(final_report)
        else:
            st.error("그래프 실행 중 예상치 못한 상태입니다. 새 세션을 시작해주세요.")
    elif interrupt_val["type"] == "confirm_budget_and_lease_pref":
        render_budget_step(interrupt_val)
    elif interrupt_val["type"] == "collect_preference_slots":
        render_preference_step(interrupt_val)
    else:
        st.write("알 수 없는 interrupt:")
        st.json(interrupt_val)
