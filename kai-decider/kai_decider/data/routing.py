"""Family 3, routing to a team or escalating, from PolyAI/banking77 (CC-BY-4.0) and clinc/clinc_oos (CC-BY-3.0).

The routing table is part of the state and is drawn per row: a few teams, each covering a cluster of intents
described in plain words, plus an explicit escalate option. The label is the team whose cluster holds the
message's gold intent, or escalate when no listed team covers it (its cluster was left out of the table, or the
message is CLINC's out-of-scope class). Leaving the cluster out of an otherwise identical table makes the pair.

About 10% of intents (by hash) never appear in training: their test rows measure routing of unseen intents.
"""

from __future__ import annotations

from typing import Iterator

from ..schema import Row, stable_int
from .common import pick, rng_for

ESCALATE_OPTIONS = [
    "Escalate to a human (no team covers this)",
    "Escalate: none of the listed teams handles it",
    "Escalate to a supervisor",
]
QUESTIONS = [
    "Which team should handle this request? Escalate if no listed team covers it.",
    "Route the customer's message using the routing table.",
    "Where should this message go?",
]
CODENAMES = ["Atlas", "Birch", "Cobalt", "Delta", "Ember", "Fjord", "Garnet", "Harbor", "Iris", "Juniper", "Kestrel",
             "Lumen", "Maple", "Nimbus", "Onyx", "Pioneer", "Quartz", "Raven", "Sierra", "Tundra"]

BANKING_CLUSTERS = {
    "card delivery and activation": ["activate_my_card", "card_arrival", "card_delivery_estimate", "card_linking",
                                     "get_physical_card", "order_physical_card", "getting_spare_card",
                                     "card_about_to_expire"],
    "virtual and disposable cards": ["get_disposable_virtual_card", "disposable_card_limits", "getting_virtual_card",
                                     "virtual_card_not_working"],
    "card and PIN problems": ["card_not_working", "contactless_not_working", "card_swallowed", "declined_card_payment",
                              "card_acceptance", "pin_blocked", "change_pin", "passcode_forgotten"],
    "fraud and lost devices": ["compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone",
                               "card_payment_not_recognised", "cash_withdrawal_not_recognised",
                               "direct_debit_payment_not_recognised"],
    "top-ups": ["automatic_top_up", "pending_top_up", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
                "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted", "topping_up_by_card",
                "verify_top_up"],
    "bank transfers": ["balance_not_updated_after_bank_transfer", "beneficiary_not_allowed", "cancel_transfer",
                       "declined_transfer", "failed_transfer", "pending_transfer", "receiving_money",
                       "transfer_into_account", "transfer_not_received_by_recipient", "transfer_timing",
                       "transfer_fee_charged"],
    "fees and card payments": ["card_payment_fee_charged", "cash_withdrawal_charge", "exchange_charge",
                               "extra_charge_on_statement", "transaction_charged_twice", "pending_card_payment",
                               "reverted_card_payment?"],
    "refunds": ["Refund_not_showing_up", "request_refund"],
    "currencies and exchange": ["card_payment_wrong_exchange_rate", "exchange_rate", "exchange_via_app",
                                "fiat_currency_support", "supported_cards_and_currencies",
                                "wrong_exchange_rate_for_cash_withdrawal", "country_support", "visa_or_mastercard"],
    "ATMs and cash": ["atm_support", "declined_cash_withdrawal", "pending_cash_withdrawal",
                      "wrong_amount_of_cash_received", "balance_not_updated_after_cheque_or_cash_deposit"],
    "identity and account": ["age_limit", "edit_personal_details", "terminate_account", "unable_to_verify_identity",
                             "verify_my_identity", "verify_source_of_funds", "why_verify_identity",
                             "apple_pay_or_google_pay"],
}
CLINC_DOMAINS = {
    "everyday banking": ["transfer", "transactions", "balance", "freeze_account", "pay_bill", "bill_balance", "bill_due",
                         "interest_rate", "routing", "min_payment", "order_checks", "pin_change", "report_fraud",
                         "account_blocked", "spending_history"],
    "credit cards": ["credit_score", "report_lost_card", "credit_limit", "rewards_balance", "new_card",
                     "application_status", "card_declined", "international_fees", "apr", "redeem_rewards",
                     "credit_limit_change", "damaged_card", "replacement_card_duration", "improve_credit_score",
                     "expiration_date"],
    "kitchen and dining": ["recipe", "restaurant_reviews", "calories", "nutrition_info", "restaurant_suggestion",
                           "ingredients_list", "ingredient_substitution", "cook_time", "food_last", "meal_suggestion",
                           "restaurant_reservation", "confirm_reservation", "how_busy", "cancel_reservation",
                           "accept_reservations"],
    "home and lists": ["shopping_list", "shopping_list_update", "next_song", "play_music", "update_playlist",
                       "todo_list", "todo_list_update", "calendar", "calendar_update", "what_song", "order",
                       "order_status", "reminder", "reminder_update", "smart_home"],
    "car and commute": ["traffic", "directions", "gas", "gas_type", "distance", "current_location", "mpg",
                        "oil_change_when", "oil_change_how", "jump_start", "uber", "schedule_maintenance",
                        "last_maintenance", "tire_pressure", "tire_change"],
    "travel": ["book_flight", "book_hotel", "car_rental", "travel_suggestion", "travel_alert", "travel_notification",
               "carry_on", "timezone", "vaccines", "translate", "flight_status", "international_visa", "lost_luggage",
               "plug_type", "exchange_rate"],
    "utilities": ["time", "alarm", "share_location", "find_phone", "weather", "text", "spelling", "make_call", "timer",
                  "date", "calculator", "measurement_conversion", "flip_coin", "roll_dice", "definition"],
    "work and HR": ["direct_deposit", "pto_request", "taxes", "payday", "w2", "pto_balance", "pto_request_status",
                    "next_holiday", "insurance", "insurance_change", "schedule_meeting", "pto_used",
                    "meeting_schedule", "rollover_401k", "income"],
    "small talk": ["greeting", "goodbye", "tell_joke", "where_are_you_from", "how_old_are_you", "what_is_your_name",
                   "who_made_you", "thank_you", "what_can_i_ask_you", "what_are_your_hobbies", "do_you_have_pets",
                   "are_you_a_bot", "meaning_of_life", "who_do_you_work_for", "fun_fact"],
    "assistant settings": ["change_ai_name", "change_user_name", "cancel", "user_name", "reset_settings",
                           "whisper_mode", "repeat", "no", "yes", "maybe", "change_language", "change_accent",
                           "change_volume", "change_speed", "sync_device"],
}


def _human(intent: str) -> str:
    return intent.rstrip("?").replace("_", " ").lower()


def heldout_intent(intent: str) -> bool:
    return stable_int("heldout-intent", intent) % 10 == 0


def _teams(rng, clusters: dict[str, list[str]]) -> dict[str, str]:
    """One team line per cluster, drawn once per item so both rows of a pair share every line but one."""
    codes = rng.sample(CODENAMES, k=len(clusters))
    lines = {}
    for (name, intents), code in zip(clusters.items(), codes):
        team = f"Team {code}" if rng.random() < 0.6 else f"{name.capitalize()} desk"
        ex = rng.sample(intents, k=min(len(intents), rng.randint(3, 6)))
        lines[name] = (team, f"- {team}: {name}, e.g. " + "; ".join(_human(e) for e in ex))
    return lines


def _build(ds, label_names: list[str], clusters: dict[str, list[str]], split_name: str, source: str, license_: str,
           prefix: str, text_key: str, label_key: str, seed: int) -> Iterator[Row]:
    cluster_of = {i: c for c, its in clusters.items() for i in its}
    missing = [n for n in label_names if n not in cluster_of and n != "oos"]
    if missing:
        raise ValueError(f"{prefix}: intents with no cluster: {missing}")
    all_clusters = list(clusters)
    for i, r in enumerate(ds):
        intent = label_names[r[label_key]]
        if split_name == "train" and intent != "oos" and heldout_intent(intent):
            continue
        rid = f"{prefix}-{split_name}-{i}"
        rng = rng_for(rid, seed)
        text = r[text_key]
        k = rng.randint(3, min(7, len(all_clusters)))
        meta = {"dedup_text": text, "intent": intent}
        if split_name != "train":
            meta["force_split"] = "test"
            meta["unseen_intent"] = intent != "oos" and heldout_intent(intent)
        esc = pick(rng, ESCALATE_OPTIONS)
        q = pick(rng, QUESTIONS)

        teams = _teams(rng, clusters)

        def row(id_suffix, names, answer_cluster, pair=None):
            table = "### Routing table\n" + "\n".join(teams[n][1] for n in names)
            opts = [teams[n][0] for n in names] + [esc]
            ans = opts.index(teams[answer_cluster][0]) if answer_cluster else len(opts) - 1
            state = f"{table}\nIf no team covers the message, escalate.\n\n### Customer message\n{text}"
            return Row(id=f"{rid}{id_suffix}", family="routing", subtask=f"{prefix}_{'escalate' if answer_cluster is None else 'team'}",
                       state=state, question=q, options=opts, answer=ans, group=rid, source=source,
                       license=license_, label_method="gold", pair_id=pair, meta=meta)

        if intent == "oos":
            yield row("-oos", rng.sample(all_clusters, k=k), None)
            continue
        c = cluster_of[intent]
        others = [x for x in all_clusters if x != c]
        names_with = rng.sample(others, k=k - 1) + [c]
        rng.shuffle(names_with)
        if rng.random() < 0.45:
            pair = f"{rid}-prm"
            yield row("-team", names_with, c, pair=pair)
            # the same table with the gold cluster swapped for one more off-topic team, in the same slot
            spare = pick(rng, [x for x in others if x not in names_with])
            names_without = [spare if x == c else x for x in names_with]
            yield row("-esc", names_without, None, pair=pair)
        else:
            yield row("-team", names_with, c)


def banking77(ds, split_name: str, seed: int = 0) -> Iterator[Row]:
    names = ds.features["label"].names
    return _build(ds, names, BANKING_CLUSTERS, split_name, "PolyAI/banking77", "cc-by-4.0", "banking77", "text",
                  "label", seed)


def clinc(ds, split_name: str, seed: int = 0) -> Iterator[Row]:
    names = ds.features["intent"].names
    return _build(ds, names, CLINC_DOMAINS, split_name, "clinc/clinc_oos", "cc-by-3.0", "clinc", "text", "intent",
                  seed)
