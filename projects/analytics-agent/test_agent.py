import csv
import importlib.util
import unittest

from agent import DATA, GeminiPlanner, analyze


class AnalysisTests(unittest.TestCase):
    def test_coverage(self):
        with DATA.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(set(rows[0]), {"channel", "status", "type", "count", "cents"})
        self.assertEqual(sum(int(row["count"]) for row in rows), 5000)

    def test_total_and_drilldown(self):
        result = analyze("Which channel has the highest completed transaction value?")
        self.assertEqual(result["ranking"][0]["value"], "$3,455,257.94")
        self.assertEqual(result["trace"][1]["InspectChannel"]["channel"], "Online")
        self.assertEqual(result["details"][0]["name"], "Interest")
        self.assertEqual(sum(d["transactions"] for d in result["details"]), 521)

    def test_average_is_weighted(self):
        result = analyze("Which channel had the highest average completed amount?")
        self.assertEqual(result["ranking"][0]["name"], "Branch")
        self.assertEqual(result["ranking"][0]["value"], "$7,035.95")

    def test_failed_transactions(self):
        result = analyze("Which channel had the most failed transactions?")
        self.assertEqual(result["ranking"][0]["transactions"], 473)

    def test_unsupported_question(self):
        for q in (
            "Show net profit by channel",
            "Which year had the most transactions?",
            "Failed and completed counts by channel",
        ):
            with self.assertRaises(ValueError):
                analyze(q)


@unittest.skipUnless(importlib.util.find_spec("langchain_core"), "Optional Gemini dependencies")
class PlannerTests(unittest.TestCase):
    class FakeModel:
        def __init__(self, invalid=False):
            self.invalid = invalid
            self.steps = []

        def bind_tools(self, tools, tool_choice):
            self.steps.append([t.__name__ for t in tools])
            return self

        def invoke(self, messages):
            import json

            from langchain_core.messages import AIMessage

            if self.invalid:
                name, args = "Unknown", {}
            elif len(self.steps) == 1:
                name, args = "RankChannels", {"metric": "total", "status": "Completed"}
            else:
                ranking = json.loads(messages[-1].content)
                name, args = "InspectChannel", {"channel": ranking[0]["name"]}
            return AIMessage(
                content="", tool_calls=[{"id": str(len(self.steps)), "name": name, "args": args}]
            )

    def test_second_choice_uses_first_result(self):
        model = self.FakeModel()
        result = analyze("Highest total for completed transactions?", GeminiPlanner(model))
        self.assertEqual(result["details"][0]["value"], "$1,192,243.30")
        self.assertEqual(model.steps, [["RankChannels", "Clarify"], ["InspectChannel", "Clarify"]])

    def test_unexpected_tool_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected action"):
            analyze("Invalid tool", GeminiPlanner(self.FakeModel(invalid=True)))
