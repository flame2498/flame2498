import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from consumer_search import (
    ROOT,
    answer_text,
    build_index,
    evidence_blocks,
    local_answer,
    open_index,
    search,
    sources_for_next_turn,
)


class DocumentTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "test.sqlite3"
        self.stats = build_index(ROOT / "examples", self.path)
        self.db = open_index(self.path)
        self.addCleanup(self.db.close)

    def test_followup(self):
        question = "When does the returns team acknowledge a damaged item request?"
        pages, _ = search(self.db, question)
        answer = local_answer(question, pages)
        self.assertIn("two working days", answer)
        focus = sources_for_next_turn(answer, pages)
        pages, _ = search(self.db, "Who signed it?", question, focus)
        reply = answer_text(local_answer("Who signed it?", pages), len(pages))
        self.assertEqual(reply, "Signed by the Aster customer care team.")
        self.assertNotIn("EVIDENCE_IDS", reply)

    def test_ambiguous_and_missing(self):
        self.assertIn("Which document", search(self.db, "Who signed it?")[1])
        self.assertEqual(search(self.db, "volcanology"), ([], ""))

    def test_duplicate_and_hidden_files(self):
        folder = self.path.parent / "docs"
        folder.mkdir()
        for name in ["a.txt", "copy.md", ".hidden.txt"]:
            (folder / name).write_text("Parcel tracking reference")
        stats = build_index(folder, self.path.parent / "other.sqlite3")
        self.assertEqual((stats["files"], stats["unique"], stats["duplicates"]), (2, 1, 1))

    def test_dense_scope_and_context(self):
        pages, _ = search(self.db, "parcel")
        page = pages[0]
        store = SimpleNamespace(
            invoke=lambda q: [SimpleNamespace(metadata={"doc_id": page.source, "page": 1})]
        )
        retrieved, _ = search(self.db, "unmatched", store=store)
        self.assertEqual(retrieved[0].source, page.source)
        other = search(self.db, "returns")[0][0].source
        self.assertFalse(search(self.db, "unmatched", selected=other, store=store)[0])
        self.assertIn("tracking", evidence_blocks(self.db, "parcel", retrieved)[0]["text"])

    def test_native_pdf(self):
        import pymupdf

        folder = self.path.parent / "pdfs"
        folder.mkdir()
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "Parcel tracking code.")
            pdf.save(folder / "notice.pdf")
        path = self.path.parent / "pdf.sqlite3"
        build_index(folder, path)
        with closing(open_index(path)) as db:
            hit = search(db, "parcel")[0][0]
            self.assertEqual((hit.number, hit.method), (1, "native"))

    def test_ocr_on_image_only_pdf(self):
        import pymupdf

        folder = self.path.parent / "scans"
        folder.mkdir()
        with pymupdf.open() as source, pymupdf.open() as scanned:
            page = source.new_page()
            page.insert_text((50, 65), "Parcel tracking code", fontsize=24)
            image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
            output = scanned.new_page()
            output.insert_image(output.rect, pixmap=image)
            scanned.save(folder / "sample.pdf")
        db_path = self.path.parent / "scanned.sqlite3"
        self.assertEqual(build_index(folder, db_path)["ocr"], 1)
        with closing(open_index(db_path)) as db:
            pages, _ = search(db, "parcel tracking")
            self.assertEqual(pages[0].method, "ocr")
            blocks = evidence_blocks(db, "tracking", pages)
            self.assertTrue(any(block["type"] == "image" for block in blocks))

    def test_generation_uses_retrieved_evidence(self):
        import importlib.util
        from unittest.mock import patch

        if not importlib.util.find_spec("langchain_google_genai"):
            self.skipTest("Optional Gemini dependencies")
        from consumer_search import generate

        pages, _ = search(self.db, "tracking")
        with (
            patch.dict("os.environ", {"GEMINI_MODEL": "offline-test"}),
            patch("langchain_google_genai.ChatGoogleGenerativeAI") as model,
        ):
            model.return_value.invoke.return_value.content = [
                {"type": "text", "text": "hidden", "thought": True},
                {"type": "text", "text": "After scanning.\nEVIDENCE_IDS: [1]"},
            ]
            answer = generate(self.db, "When does tracking start?", pages, "offline-test")
            prompt = model.return_value.invoke.call_args.args[0][-1]
            self.assertIn("courier scans", prompt.content[0]["text"])
            self.assertEqual(answer_text(answer, len(pages)), "After scanning.")
