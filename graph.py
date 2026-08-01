"""
청년 주거 금융 도우미 - LangGraph StateGraph
문서 1️⃣ "그래프 실행 흐름" 다이어그램을 그대로 구현.
LLM 노드는 없음 (이번 구현은 계산/규칙 엔진 + interrupt 기반 유저 입력으로 대체,
자연어 파싱이 필요한 지점은 Streamlit 폼 입력으로 대체하여 100% 결정론적으로 재현).
"""
from __future__ import annotations
from typing import Literal

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

from models import ChatAgentState
from calc_engine import (
    calculate_affordable_budget,
    passes_hard_filter,
    compute_matched_listings_with_scores,
    find_deposit_upsell_candidate,
    find_wolse_upsell_candidate,
    calculate_kb_loan_advantage,
    decide_wolse_loan_priority,
    expand_preference,
    get_available_regions,
    suggest_relaxation,
    build_opportunity_cost_analysis,
)


# ---------------------------------------------------------------------------
# ① analyze_finance_node
# ---------------------------------------------------------------------------

def analyze_finance_node(state: ChatAgentState) -> dict:
    finance_info = state.get("finance_info")
    if not finance_info:
        finance_info = interrupt({
            "type": "collect_finance_info",
            "message": "연령/소득/지출/자산/신용등급 정보를 입력해주세요.",
        })
    return {"finance_info": finance_info}


# ---------------------------------------------------------------------------
# ② recommend_budget_node  -- interrupt: 전세/월세 선호 및 희망금액 확인
# ---------------------------------------------------------------------------

def recommend_budget_node(state: ChatAgentState) -> dict:
    budget = calculate_affordable_budget(state["finance_info"])

    answer = interrupt({
        "type": "confirm_budget_and_lease_pref",
        "message": "적정 예산을 확인하고, 전세/월세 선호 및 희망 금액을 입력해주세요.",
        "budget_recommendation": budget,
    })

    preference = dict(state.get("preference", {}))
    preference["lease_type"] = answer["lease_type"]
    preference["deposit"] = answer.get("deposit", 0)
    preference["monthly_rent"] = answer.get("monthly_rent", 0)

    return {"budget_recommendation": budget, "preference": preference}


# ---------------------------------------------------------------------------
# ③ collect_preference_node -- interrupt: 조건 수집 완료 시까지 반복
# ---------------------------------------------------------------------------

REQUIRED_PREFERENCE_SLOTS = ["region", "min_size", "max_admin_fee"]


def collect_preference_node(state: ChatAgentState) -> dict:
    preference = dict(state.get("preference", {}))

    while True:
        missing = [k for k in REQUIRED_PREFERENCE_SLOTS if preference.get(k) in (None, "")]
        if not missing:
            break
        answer = interrupt({
            "type": "collect_preference_slots",
            "message": "지역 / 평수 / 관리비 등 조건을 입력해주세요.",
            "missing_fields": missing,
            "current_preference": preference,
        })
        preference.update(answer)

    return {"preference": preference}


# ---------------------------------------------------------------------------
# ④ search_housing_node -- 정형 조건 Hard Filter (SQL 대응)
# ---------------------------------------------------------------------------

def search_housing_node(state: ChatAgentState) -> dict:
    listings = state.get("all_listings", [])
    preference = state.get("preference", {})
    candidates = [l for l in listings if passes_hard_filter(l, preference)]
    return {"candidate_listings": candidates}


# ---------------------------------------------------------------------------
# ⑤ filter_text_cond_node -- 비정형 조건 Semantic Search
# ---------------------------------------------------------------------------

def filter_text_cond_node(state: ChatAgentState) -> dict:
    candidates = state.get("candidate_listings", [])
    preference = state.get("preference", {})
    matched, semantic_excluded_counts = compute_matched_listings_with_scores(candidates, preference)
    return {"matched_listings": matched, "semantic_excluded_counts": semantic_excluded_counts}


def route_after_filter(state: ChatAgentState) -> Literal["case1_kb_match_node", "case2_kb_expand_node"]:
    if state.get("matched_listings"):
        return "case1_kb_match_node"

    # 예산 내 매물이 0건이어도, 대출로 커버 가능한 범위(업셀 후보)가 있으면 조건 완화 루프로 보내지 않고
    # case1로 보내 업셀 시뮬레이션부터 시도한다. "예산 = 딱 끊어지는 점"이 아니라 대출 한도까지는
    # 연속적으로 이어지는 탐색 범위로 다루기 위함 (case1_kb_match_node가 이미 all_listings 전체에서
    # 업셀 후보를 찾으므로, 그 결과를 여기서도 재사용해 라우팅 판단에만 쓴다).
    preference = state.get("preference", {})
    all_listings = state.get("all_listings", [])
    has_upsell_candidate = (
        find_deposit_upsell_candidate(all_listings, preference) is not None
        or find_wolse_upsell_candidate(all_listings, preference) is not None
    )
    if has_upsell_candidate:
        return "case1_kb_match_node"

    return "case2_kb_expand_node"


# ---------------------------------------------------------------------------
# ⑥a case1_kb_match_node -- 업셀 2갈래 + 월세대출 보너스
# ---------------------------------------------------------------------------

def case1_kb_match_node(state: ChatAgentState) -> dict:
    preference = state["preference"]
    finance_info = state["finance_info"]
    matched = state.get("matched_listings", [])
    all_listings = state.get("all_listings", [])

    # 월세대출 보너스: 매칭된(예산 내) 매물이 있고, 선호 유형이 월세일 때
    wolse_loan_simulation = None
    if preference.get("lease_type") == "월세" and matched:
        wolse_loan_simulation = decide_wolse_loan_priority(finance_info, matched[0])
        wolse_loan_simulation = {**wolse_loan_simulation, "listing": matched[0]}

    # 업셀 갈래 1: 보증금 초과 매물 -> 전세자금대출
    kb_loan_simulation = None
    deposit_upsell_listing = find_deposit_upsell_candidate(all_listings, preference)
    if deposit_upsell_listing is not None:
        sim = calculate_kb_loan_advantage(deposit_upsell_listing, preference, finance_info)
        if sim is not None:
            kb_loan_simulation = {**sim, "listing": deposit_upsell_listing}

    # 업셀 갈래 2: 월세 초과 매물 -> 월세대출
    wolse_upsell_simulation = None
    wolse_upsell_listing = find_wolse_upsell_candidate(all_listings, preference)
    if wolse_upsell_listing is not None:
        sim = decide_wolse_loan_priority(finance_info, wolse_upsell_listing)
        wolse_upsell_simulation = {**sim, "listing": wolse_upsell_listing}

    return {
        "wolse_loan_simulation": wolse_loan_simulation,
        "kb_loan_simulation": kb_loan_simulation,
        "wolse_upsell_simulation": wolse_upsell_simulation,
    }


# ---------------------------------------------------------------------------
# ⑥b case2_kb_expand_node -- 대출한도 기반 조건 완화 (재검색 최대 1회)
# ---------------------------------------------------------------------------

def case2_kb_expand_node(state: ChatAgentState) -> dict:
    preference = state["preference"]
    finance_info = state["finance_info"]
    retry_count = state.get("retry_count", 0)

    new_preference = expand_preference(preference, finance_info)

    update = {"preference": new_preference, "retry_count": retry_count + 1}
    # 이 검색 사이클에서 처음 자동완화가 일어나는 순간의 "완화 전" 값만 남긴다 (2회차 완화가 다시
    # 덮어쓰지 않도록). generate_report_node가 이 값과 최종 preference를 비교해 리포트에 노출한다.
    if not state.get("preference_before_expand"):
        update["preference_before_expand"] = dict(preference)
    return update


def route_after_expand(state: ChatAgentState) -> Literal["search_housing_node", "case2b_fallback_node"]:
    # 재검색은 최대 1회만 허용 (무한 루프 방지)
    if state.get("retry_count", 0) >= 2:
        return "case2b_fallback_node"
    return "search_housing_node"


# ---------------------------------------------------------------------------
# ⑥c case2b_fallback_node
# ---------------------------------------------------------------------------

def case2b_fallback_node(state: ChatAgentState) -> dict:
    # 조건 완화 재검색까지 실패한 경우 -> generate_report_node에서 no_match 리포트 생성
    return {}


_AUTO_RELAX_FIELD_LABELS = {
    "deposit": "보증금 상한",
    "max_admin_fee": "관리비 상한",
}


def _build_auto_relaxation_disclosure(before: dict | None, after: dict) -> list[dict]:
    """case2_kb_expand_node가 자동으로 건드린 필드만 골라 (완화 전 -> 완화 후) 값을 정리한다.
    사용자가 직접 입력한 적 없는 값을 자동으로 바꿔놓고 조용히 매칭 처리하지 않기 위한 투명성 장치."""
    if not before:
        return []
    changes = []
    for field, label in _AUTO_RELAX_FIELD_LABELS.items():
        before_val, after_val = before.get(field), after.get(field)
        if before_val != after_val:
            changes.append({"field": field, "label": label, "before": before_val, "after": after_val})
    return changes


# ---------------------------------------------------------------------------
# ⑦ generate_report_node
# ---------------------------------------------------------------------------

def generate_report_node(state: ChatAgentState) -> dict:
    matched = state.get("matched_listings", [])
    kb_loan_simulation = state.get("kb_loan_simulation")
    wolse_upsell_simulation = state.get("wolse_upsell_simulation")
    wolse_loan_simulation = state.get("wolse_loan_simulation")
    preference = state.get("preference", {})
    all_listings = state.get("all_listings", [])

    # 선택 지역 중 애초에 매물 데이터가 없는 자치구 (조건 완화와 무관하게 "매물 준비 중" 안내용)
    available_regions = get_available_regions(all_listings)
    unavailable_regions = [r for r in preference.get("region", []) if r not in available_regions]

    # case2_kb_expand_node가 자동으로 조건을 완화한 적이 있다면, 사용자에게 그 사실을 투명하게 공개
    auto_relaxed_fields = _build_auto_relaxation_disclosure(state.get("preference_before_expand"), preference)

    # 자유 텍스트의 "OO 제외" 조건 때문에 하드 제외된 매물 집계 (filter_text_cond_node가 계산해둔 것)
    semantic_excluded_counts = state.get("semantic_excluded_counts") or {}

    no_match = not matched and not kb_loan_simulation and not wolse_upsell_simulation

    if no_match:
        report = {
            "status": "no_match",
            "message": "조건에 맞는 매물을 찾지 못했습니다. 조건 완화 후에도 매칭되는 매물이 없습니다.",
            "budget_recommendation": state.get("budget_recommendation"),
            "final_preference": preference,
            "retry_count": state.get("retry_count", 0),
            "unavailable_regions": unavailable_regions,
            "relaxation_suggestions": suggest_relaxation(preference, all_listings),
            "auto_relaxed_fields": auto_relaxed_fields,
            "semantic_excluded_counts": semantic_excluded_counts,
        }
    else:
        # 대출 vs 기존 투자 유지 기회비용 비교 (전세자금대출은 대출원금 기준, 보증부월세대출은 월 적립액 기준)
        finance_info = state.get("finance_info", {})
        opportunity_cost_analysis = build_opportunity_cost_analysis(
            finance_info, kb_loan_simulation, wolse_loan_simulation, wolse_upsell_simulation
        )

        report = {
            "status": "matched",
            "budget_recommendation": state.get("budget_recommendation"),
            "final_preference": preference,
            "matched_listings": matched,
            "wolse_loan_simulation": wolse_loan_simulation,
            "kb_loan_simulation": kb_loan_simulation,
            "wolse_upsell_simulation": wolse_upsell_simulation,
            "retry_count": state.get("retry_count", 0),
            "unavailable_regions": unavailable_regions,
            "opportunity_cost_analysis": opportunity_cost_analysis,
            "auto_relaxed_fields": auto_relaxed_fields,
            "semantic_excluded_counts": semantic_excluded_counts,
        }

    return {"final_report": report}


# ---------------------------------------------------------------------------
# 그래프 조립
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(ChatAgentState)

    graph.add_node("analyze_finance_node", analyze_finance_node)
    graph.add_node("recommend_budget_node", recommend_budget_node)
    graph.add_node("collect_preference_node", collect_preference_node)
    graph.add_node("search_housing_node", search_housing_node)
    graph.add_node("filter_text_cond_node", filter_text_cond_node)
    graph.add_node("case1_kb_match_node", case1_kb_match_node)
    graph.add_node("case2_kb_expand_node", case2_kb_expand_node)
    graph.add_node("case2b_fallback_node", case2b_fallback_node)
    graph.add_node("generate_report_node", generate_report_node)

    graph.add_edge(START, "analyze_finance_node")
    graph.add_edge("analyze_finance_node", "recommend_budget_node")
    graph.add_edge("recommend_budget_node", "collect_preference_node")
    graph.add_edge("collect_preference_node", "search_housing_node")
    graph.add_edge("search_housing_node", "filter_text_cond_node")

    graph.add_conditional_edges(
        "filter_text_cond_node",
        route_after_filter,
        {
            "case1_kb_match_node": "case1_kb_match_node",
            "case2_kb_expand_node": "case2_kb_expand_node",
        },
    )

    graph.add_conditional_edges(
        "case2_kb_expand_node",
        route_after_expand,
        {
            "search_housing_node": "search_housing_node",
            "case2b_fallback_node": "case2b_fallback_node",
        },
    )

    graph.add_edge("case1_kb_match_node", "generate_report_node")
    graph.add_edge("case2b_fallback_node", "generate_report_node")
    graph.add_edge("generate_report_node", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


compiled_graph = build_graph()
