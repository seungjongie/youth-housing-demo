"""
청년 주거 금융 도우미 - Streamlit 프론트엔드
LangGraph StateGraph(graph.py)를 interrupt/Command(resume=...) 기반으로 그대로 구동한다.
계산은 100% calc_engine.py의 순수 파이썬 함수가 담당하며, 이 앱은 입력 수집/렌더링만 수행한다.
"""
from __future__ import annotations
import uuid
import streamlit as st
from langgraph.types import Command

from graph import compiled_graph
from data import build_all_listings
from regions import SEOUL_DISTRICTS
from real_data import load_persona_finance_infos
from calc_engine import calculate_kb_loan_advantage, decide_wolse_loan_priority, compare_loan_vs_opportunity_cost

st.set_page_config(page_title="청년 주거 금융 도우미", page_icon="🏠", layout="centered")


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
            --kb-text: #26282C;
            --kb-text-secondary: #767B83;
            --kb-shadow: 0 10px 28px rgba(38, 40, 44, 0.08);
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

        h1, h2, h3 {
            color: var(--kb-text) !important;
            font-weight: 800 !important;
            letter-spacing: -0.01em;
        }

        [data-testid="stCaptionContainer"], .stCaption {
            color: var(--kb-text-secondary) !important;
        }

        /* st.container(border=True) -> 카드 (매물 카드 등) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--kb-surface);
            border-radius: 20px !important;
            border: none !important;
            box-shadow: var(--kb-shadow);
        }

        /* st.metric -> 카드 */
        div[data-testid="stMetric"] {
            background: var(--kb-surface);
            border-radius: 16px;
            padding: 14px 16px;
            box-shadow: var(--kb-shadow);
        }
        div[data-testid="stMetricValue"] { color: var(--kb-text) !important; font-weight: 800 !important; }
        div[data-testid="stMetricLabel"] { color: var(--kb-text-secondary) !important; }

        /* 버튼: 기본은 카드형, primary는 KB 옐로우 */
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 14px !important;
            font-weight: 700 !important;
            border: 1px solid rgba(38, 40, 44, 0.12) !important;
            background: var(--kb-surface) !important;
            color: var(--kb-text) !important;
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
            border-radius: 16px !important;
            border: none !important;
            box-shadow: var(--kb-shadow);
        }

        /* 입력창 라운드 처리 */
        div[data-baseweb="input"], div[data-baseweb="select"],
        div[data-baseweb="textarea"], textarea {
            border-radius: 12px !important;
        }

        /* 사이드바 */
        section[data-testid="stSidebar"] {
            background: var(--kb-surface);
            border-right: 1px solid rgba(38, 40, 44, 0.06);
        }

        /* expander -> 카드 */
        div[data-testid="stExpander"] {
            border-radius: 18px !important;
            border: none !important;
            box-shadow: var(--kb-shadow);
            background: var(--kb-surface);
        }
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
        st.caption("고객ID를 선택하면 재정 정보를 불러옵니다.")
        return

    fi = persona_map[customer_id]
    with st.container(border=True):
        st.markdown(f"**{customer_id}** 님의 재정 정보")
        c1, c2 = st.columns(2)
        c1.metric("나이", f"{fi['age']}세")
        c2.metric("신용등급", fi["credit_score_band"])
        c1.metric("월 소득", f"{fi['monthly_income']:,}만원")
        c2.metric("월 지출", f"{fi['monthly_expense']:,}만원")
        c1.metric("유동 자산", f"{fi['liquid_assets']:,}만원")
        c2.metric("투자 성향", fi.get("investment_product_type") or "없음")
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
    with st.form("budget_form"):
        lease_type = st.radio("임차 유형", ["전세", "월세"], horizontal=True)
        deposit = st.number_input(
            "희망 보증금 (만원)", min_value=0,
            value=min(budget["affordable_deposit_max"], 5000), step=100,
        )
        monthly_rent = st.number_input(
            "희망 월세 (만원, 월세 선택 시에만 사용)", min_value=0,
            value=budget["recommended_monthly_rent"], step=5,
        )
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

    with st.form("pref_form"):
        regions = st.multiselect(
            "희망 지역 (서울 25개 자치구, 미선택 시 전체)", SEOUL_DISTRICTS,
        )
        min_size = st.number_input("최소 평수 (㎡)", min_value=0.0, value=30.0, step=1.0)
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

def render_listing_card(listing: dict, select_key: str | None = None) -> bool:
    """매물 카드를 렌더링한다. select_key가 주어지면 카드 안에 '상세 리포트' 버튼도 넣고 클릭 여부를 반환한다."""
    clicked = False
    with st.container(border=True):
        st.markdown(f"**{listing['id']} · {listing['region']}** &nbsp; `{listing['lease_type']}`")
        rent_str = f" · 월세 {listing['monthly_rent']}만원" if listing["monthly_rent"] else ""
        st.write(f"보증금 {listing['deposit']:,}만원{rent_str} · {listing['size_m2']}㎡ · 관리비 {listing['admin_fee']}만원 · {listing['built_year']}년 준공")
        st.caption(listing.get("description", ""))
        if select_key:
            clicked = st.button("📋 이 매물 상세 리포트", key=select_key, use_container_width=True)
    return clicked


def render_loan_sim_details(sim: dict):
    """대출 시뮬레이션 결과부만 렌더링한다 (매물 카드는 호출부가 이미 그렸다고 가정)."""
    if "product" in sim:  # decide_wolse_loan_priority 결과 (월세대출)
        product = sim["product"]
        if sim["decision"] == "unavailable":
            st.warning(f"대출 상품 매칭 불가: {sim['reason']}")
            return
        st.write(f"**선정 기준**: {sim['reason']}")
        if sim["decision"] == "bojeungbu":
            st.write(f"- 상품: 청년전용 보증부월세대출")
            st.write(f"- 보증금 대출액: {product['deposit_loan_amount']:,}만원")
            st.write(f"- 월세 대출액: {product['rent_loan_monthly']:,}만원/월")
            st.write(f"- 월 이자 부담: {product['total_monthly_interest_10k']}만원")
            st.write(f"- 월 현금흐름 개선: **{product['net_monthly_cashflow_improvement']:,}만원**")
            st.caption(product["note"])
        else:
            st.write(f"- 상품: {product['product_name']}")
            st.write(f"- 한도: {product['limit']:,}만원 · 금리: {product['effective_rate']}% (기본 {product['base_rate']}% - 이자지원 {product['interest_support']}%p)")
            st.write(f"- 상환방식: {product['repayment']}")
    else:  # calculate_kb_loan_advantage 결과 (전세자금대출)
        st.write(f"- 선택 상품: **{sim['selected_product']}** (금리 {sim['effective_rate']}%)")
        st.write(f"- 대출 금액: {sim['loan_amount']:,}만원")
        st.write(f"- 월 이자 부담: {sim['monthly_interest_10k']}만원")
        if sim["dsr_ratio"] is not None:
            st.write(f"- DSR(월이자/월소득): {sim['dsr_ratio'] * 100:.1f}%")
        if sim.get("dsr_warning"):
            st.error("⚠️ DSR 경고: 월 이자 부담이 소득의 40%를 초과합니다. 대출 실행 전 상환 계획을 재검토하세요.")


def render_loan_product_block(sim: dict, header: str):
    st.subheader(header)
    listing = sim.get("listing")
    if listing:
        render_listing_card(listing)
    render_loan_sim_details(sim)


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
        st.write(f"보증금 {listing['deposit']:,}만원{rent_str} · {listing['size_m2']}㎡ · 관리비 {listing['admin_fee']}만원 · {listing['built_year']}년 준공")
        st.caption(listing.get("description", ""))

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
    with st.expander("🔧 직접 조정해서 다시 검색"):
        with st.form("adjust_form"):
            current_regions = [r for r in (final_preference.get("region") or []) if r in SEOUL_DISTRICTS]
            adj_region = st.multiselect("희망 지역", SEOUL_DISTRICTS, default=current_regions)
            adj_min_size = st.number_input(
                "최소 평수 (㎡)", min_value=0.0, value=float(final_preference.get("min_size", 0) or 0), step=1.0,
            )
            adj_max_admin_fee = st.number_input(
                "최대 관리비 (만원)", min_value=0, value=int(final_preference.get("max_admin_fee", 0) or 0), step=1,
            )
            adj_deposit = st.number_input(
                "희망 보증금 (만원)", min_value=0, value=int(final_preference.get("deposit", 0) or 0), step=100,
            )
            adj_monthly_rent = st.number_input(
                "희망 월세 (만원, 월세일 때만 사용)", min_value=0,
                value=int(final_preference.get("monthly_rent", 0) or 0), step=5,
            )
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
        matched = report.get("matched_listings", [])
        kb_sim = report.get("kb_loan_simulation")
        wolse_upsell_sim = report.get("wolse_upsell_simulation")

        st.subheader(f"🏘️ 조건에 맞는 매물 ({len(matched)}건)")
        if matched:
            st.caption("매물을 눌러보면 그 매물만 따로 상세 리포트 페이지로 볼 수 있어요.")
            for listing in matched:
                if render_listing_card(listing, select_key=f"select_matched_{listing['id']}"):
                    st.session_state.detail_target = {"kind": "matched", "id": listing["id"]}
                    st.session_state.view = "detail"
                    st.rerun()
        else:
            st.write("정확히 예산 이내로 매칭된 매물은 없습니다. 아래 업셀 매물을 참고하세요.")

        if kb_sim or wolse_upsell_sim:
            st.divider()
            st.subheader("💰 대출로 예산을 넘겨서 볼 수 있는 매물")
            st.caption("보증금/월세가 희망 조건을 넘지만, 대출을 받으면 계약 가능한 매물이에요. 눌러보면 상세 리포트를 볼 수 있어요.")
            if kb_sim and kb_sim.get("listing"):
                if render_listing_card(kb_sim["listing"], select_key="select_kb_upsell"):
                    st.session_state.detail_target = {"kind": "kb_upsell"}
                    st.session_state.view = "detail"
                    st.rerun()
            if wolse_upsell_sim and wolse_upsell_sim.get("listing"):
                if render_listing_card(wolse_upsell_sim["listing"], select_key="select_wolse_upsell"):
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
