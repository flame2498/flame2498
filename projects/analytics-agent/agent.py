"""A small, read-only tool-calling agent for transaction summaries."""

import csv
import json
import os
import re
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DATA = Path(__file__).with_name("summary.csv")
STATUS = ("Completed", "Failed", "Pending")
METRICS = {"count": "transaction count", "total": "total amount", "average": "average amount"}


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RankChannels(Action):
    """Rank channels by a named metric and status, largest first."""

    metric: Literal["count", "total", "average"]
    status: Literal["Completed", "Failed", "Pending", "All"]


class InspectChannel(Action):
    """Break one channel from the preceding ranking down by transaction type."""

    channel: str = Field(min_length=1, max_length=40)


class Clarify(Action):
    """Request a supported question when the requested data is missing or ambiguous."""

    pass


def summarize(rows, plan, channel=None):
    buckets = defaultdict(lambda: [0, 0])
    for row in rows:
        if plan.status != "All" and row["status"] != plan.status:
            continue
        if channel is not None and row["channel"] != channel:
            continue
        key = row["channel"] if channel is None else row["type"]
        buckets[key][0] += int(row["count"])
        buckets[key][1] += int(row["cents"])
    if not buckets:
        raise ValueError("No matching rows for this channel or status.")
    results = []
    for name, (count, cents) in buckets.items():
        if count <= 0:
            raise ValueError("Counts must be positive.")
        # A weighted mean is essential when transaction types have different counts.
        score = {
            "count": Decimal(count),
            "total": Decimal(cents) / 100,
            "average": Decimal(cents) / (100 * count),
        }[plan.metric]
        results.append((score, name, count))
    results.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "name": name,
            "transactions": count,
            "value": f"{count:,}"
            if plan.metric == "count"
            else f"${score.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}",
        }
        for score, name, count in results
    ]


class LocalPlanner:
    """Deterministic example mode for the supported ranking questions."""

    def decide(self, question, ranking):
        q = question.casefold()
        if re.search(
            r"\b(lowest|least|minimum|median|trend|rate|month|year|profit|net|customer|compare|20\d\d)\b",
            q,
        ):
            return Clarify()
        if ranking is not None:
            named = [
                r["name"]
                for r in ranking
                if re.search(r"\b" + re.escape(r["name"].casefold()) + r"\b", q)
            ]
            if len(named) > 1:
                return Clarify()
            return InspectChannel(channel=named[0] if named else ranking[0]["name"])
        statuses = [s for s in STATUS if s.casefold() in q]
        if len(statuses) > 1 or not re.search(r"\b(channel|channels|transactions?|payments?)\b", q):
            return Clarify()
        if re.search(r"\b(average|mean)\b", q):
            metric = "average"
        elif re.search(r"\b(amount|amounts|value|dollars|sum)\b", q):
            metric = "total"
        elif re.search(r"\b(count|number|many|most|volume|counts)\b", q):
            metric = "count"
        else:
            return Clarify()
        return RankChannels(metric=metric, status=statuses[0] if statuses else "All")


class GeminiPlanner:
    """The second tool choice depends on the first tool's actual results."""

    def __init__(self, model=None):
        if model is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = ChatGoogleGenerativeAI(
                model=os.environ["GEMINI_MODEL"],
                api_key=os.environ["GEMINI_API_KEY"],
                temperature=0,
            )
        self.model = model
        self.history = []

    def decide(self, question, ranking):
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        if ranking is None:
            self.history = [
                SystemMessage(
                    content=(
                        "Call one tool. First rank transaction channels by count, total amount or mean amount. "
                        "Use All if no status is requested. Then inspect the requested channel, or the "
                        "highest ranking channel by default. Use Clarify for unsupported requests. "
                        "There is no date, account, profit, rate or customer data. Do not generate numbers."
                    )
                ),
                HumanMessage(content=question),
            ]
            options = [RankChannels, Clarify]
        else:
            call = self.history[-1].tool_calls[0]
            self.history.append(ToolMessage(content=json.dumps(ranking), tool_call_id=call["id"]))
            options = [InspectChannel, Clarify]
        reply = self.model.bind_tools(options, tool_choice="any").invoke(self.history)
        if len(reply.tool_calls) != 1:
            raise ValueError("Expected exactly one action.")
        call = reply.tool_calls[0]
        allowed = {action.__name__: action for action in options}
        if call["name"] not in allowed or not call.get("id"):
            raise ValueError("Unexpected action.")
        self.history.append(reply)
        return allowed[call["name"]].model_validate(call["args"])


def analyze(question, planner=None):
    planner = planner or LocalPlanner()
    prompt = "Ask for the highest count, total amount or average amount by channel, optionally for completed, failed or pending transactions."
    plan = planner.decide(question, None)
    if not isinstance(plan, RankChannels):
        raise ValueError(prompt)
    with DATA.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ranking = summarize(rows, plan)
    drill = planner.decide(question, ranking)
    if not isinstance(drill, InspectChannel) or drill.channel not in {r["name"] for r in ranking}:
        raise ValueError(prompt)
    details = summarize(rows, plan, drill.channel)
    winner, top = ranking[0], details[0]
    answer = (
        f"{winner['name']} ranks first by {METRICS[plan.metric]} "
        f"({winner['value']}, {plan.status.lower()} transactions). "
        f"Within {drill.channel}, {top['name']} leads by the same measure ({top['value']})."
    )
    return {
        "answer": answer,
        "ranking": ranking,
        "details": details,
        "trace": [{"RankChannels": plan.model_dump()}, {"InspectChannel": drill.model_dump()}],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--gemini", action="store_true")
    args = parser.parse_args()
    result = analyze(args.question, GeminiPlanner() if args.gemini else LocalPlanner())
    print(json.dumps(result, indent=2))
