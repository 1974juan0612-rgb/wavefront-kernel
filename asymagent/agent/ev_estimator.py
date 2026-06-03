import math
from typing import Optional


class EVEstimator:
    def __init__(self, config):
        self.config = config
        self.search_cost_multiplier = 3.0
        self.reason_cost_multiplier = 1.5

    def estimate(self, uncertainty: dict, question: str, round_num: int) -> dict:
        G = uncertainty["G"]
        U_c = uncertainty["U_c"]
        U_r = uncertainty["U_r"]
        U_e = uncertainty["U_e"]

        prob_respond_ok = 1.0 - G
        prob_reason_improves = 1.0 - (U_c * U_r)
        prob_search_helps = U_e * (1.0 - U_c * 0.5)

        cost_respond = 1.0
        cost_reason = self.reason_cost_multiplier
        cost_search = self.search_cost_multiplier

        ev_respond = prob_respond_ok * 1.0 - (1.0 - prob_respond_ok) * 0.5
        ev_reason = prob_reason_improves * 0.9 - cost_reason * 0.1
        ev_search = prob_search_helps * 1.2 - cost_search * 0.15

        best_action = "respond"
        best_ev = ev_respond
        if ev_reason > best_ev:
            best_action = "reason"
            best_ev = ev_reason
        if ev_search > best_ev:
            best_action = "search"
            best_ev = ev_search

        return {
            "EV_respond": round(ev_respond, 4),
            "EV_reason": round(ev_reason, 4),
            "EV_search": round(ev_search, 4),
            "best_action": best_action,
            "best_EV": round(best_ev, 4),
            "prob_respond_ok": round(prob_respond_ok, 3),
            "prob_reason_improves": round(prob_reason_improves, 3),
            "prob_search_helps": round(prob_search_helps, 3),
        }
