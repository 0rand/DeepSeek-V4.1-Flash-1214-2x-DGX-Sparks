"""CPU-only exactness receipt contracts; all generation and health requests are replaced locally."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("exact", Path(__file__).with_name("exact.py"))
exact = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exact)


def token_digest(ids):
    return hashlib.sha256(",".join(str(token) for token in ids).encode("ascii")).hexdigest()


TOKEN_SHA = token_digest([7, 42, 1000])
OTHER_TOKEN_SHA = token_digest([7, 43, 1000])
TEXT = "A deterministic reply."


def reply(tensorfold):
    return {
        "choices": [{"message": {"content": TEXT}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                  "prompt_tokens_details": {"cached_tokens": 1}},
        "tensorfold": tensorfold,
        "_seconds": 0.125,
    }


def row():
    return {
        "prompt_sha": exact.sha("fixture prompt"), "prompt_tokens": 12, "completion_tokens": 3,
        "finish_reason": "stop", "token_sha": TOKEN_SHA, "token_sha_source": "server",
        "token_sha_field": "token_sha256", "text_sha": exact.sha(TEXT), "cached_tokens": 1,
    }


def receipt():
    return {
        "meta": {"schema": exact.SCHEMA, "prompt_set": exact.PROMPT_SET, "conc_streams": 4,
                 "weak": False, "salt": "fixture-salt", "seed": 1234, "max_tokens": 8,
                 "model": "fixture-model", "label": "fixture", "drafts_observed": ["off"]},
        "cases": {"fixture": row()},
        "checks": [{"check": "fixture repeat", "ok": True, "detail": ""}],
    }


class ExactContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(
            url="http://unused.invalid", model="fixture-model", seed=1234, max_tokens=8,
            timeout=1, keep_text=True, no_calibrate=True, streams=4, drafts="off", label="fixture",
            out=str(self.root / "record.json"), like=None,
        )

    def ask(self, tf):
        with patch.object(exact, "post", return_value=reply(tf)) as post:
            result = exact.Runner(self.args).ask("fixture prompt")
        return result, post

    def compare_docs(self, left, right):
        a, b = self.root / "a.json", self.root / "b.json"
        a.write_text(json.dumps(left))
        b.write_text(json.dumps(right))
        output = io.StringIO()
        with redirect_stdout(output):
            status = exact.compare(a, b)
        return status, output.getvalue()

    def reference_shapes(self):
        shape = {name: i for i, (name, _) in enumerate(exact.COLD_SIZES)}
        shape.update({"resume": 9, "convsys": 5})
        shape.update({f"conc_{i + 1}": i + 1 for i in range(4)})
        path = self.root / "shape-reference.json"
        path.write_text(json.dumps({"meta": {
            "prompt_set": exact.PROMPT_SET, "salt": "fixture-salt", "seed": self.args.seed,
            "conc_streams": 4, "shape": shape,
        }}))
        return path, shape

    def record(self, tf, args=None):
        args = args or self.args
        bodies = []

        def post(url, body, timeout):
            bodies.append(deepcopy(body))
            return reply(deepcopy(tf))

        with patch.object(exact, "post", side_effect=post), \
                patch.object(exact, "get_json", return_value={"status": "ready"}), \
                redirect_stderr(io.StringIO()):
            status = exact.record(args)
        return status, json.loads(Path(args.out).read_text()), bodies

    def test_canonical_hash_wins_over_different_full_legacy_hash(self):
        got, post = self.ask({"token_sha256": TOKEN_SHA.upper(), "token_sha": OTHER_TOKEN_SHA})
        self.assertNotIn("error", got)
        self.assertEqual(got["token_sha"], TOKEN_SHA)
        self.assertEqual(got["token_sha_field"], "token_sha256")
        self.assertEqual(got["token_sha_source"], "server")
        body = post.call_args.args[1]
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["seed"], self.args.seed)
        self.assertEqual(body["max_tokens"], self.args.max_tokens)
        self.assertFalse(body["stream"])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_returned_token_ids_verify_canonical_hash_using_public_decimal_encoding(self):
        ids = [7, 42, 1000]
        got, _ = self.ask({"token_sha256": TOKEN_SHA, "token_sha": OTHER_TOKEN_SHA, "token_ids": ids})
        self.assertNotIn("error", got)
        self.assertEqual(got["token_ids"], ids)
        self.assertEqual(got["token_sha"], hashlib.sha256(b"7,42,1000").hexdigest())
        empty, _ = self.ask({"token_sha256": hashlib.sha256(b"").hexdigest(), "token_ids": []})
        self.assertNotIn("error", empty)
        binary_hash = hashlib.sha256(b"\x07\x00\x00\x00\x2a\x00\x00\x00\xe8\x03\x00\x00").hexdigest()
        wrong, _ = self.ask({"token_sha256": binary_hash, "token_ids": ids})
        self.assertIn("error", wrong)
        self.assertEqual(wrong["token_sha_source"], "invalid")

    def test_token_ids_do_not_replace_a_missing_hash_or_allow_inconsistent_hashes(self):
        for tf in ({"token_ids": [7, 42, 1000]},
                   {"token_sha256": OTHER_TOKEN_SHA, "token_ids": [7, 42, 1000]},
                   {"token_sha": OTHER_TOKEN_SHA, "token_ids": [7, 42, 1000]}):
            with self.subTest(tensorfold=tf):
                got, _ = self.ask(tf)
                self.assertIn("error", got)
                self.assertNotEqual(got["token_sha_source"], "server")
                self.assertEqual(got["token_ids"], tf["token_ids"])

    def test_malformed_returned_token_ids_cannot_qualify(self):
        for ids in (None, "7,42,1000", [True], [-1], [2 ** 32], [7.0], ["7"], {}):
            with self.subTest(token_ids=ids):
                got, _ = self.ask({"token_sha256": TOKEN_SHA, "token_ids": ids})
                self.assertIn("error", got)
                self.assertEqual(got["token_sha_source"], "invalid")

    def test_full_legacy_token_id_hash_is_accepted_only_when_canonical_absent(self):
        got, _ = self.ask({"token_sha": TOKEN_SHA.upper()})
        self.assertNotIn("error", got)
        self.assertEqual(got["token_sha"], TOKEN_SHA)
        self.assertEqual(got["token_sha_field"], "token_sha")
        self.assertEqual(got["token_sha_source"], "server")

    def test_invalid_canonical_hash_never_falls_back_to_full_legacy_hash(self):
        invalid = [None, "", TOKEN_SHA[:16], TOKEN_SHA[:-1], TOKEN_SHA + "0", "z" * 64,
                   "０" * 64, " " + TOKEN_SHA, TOKEN_SHA + "\n", 42, [], {}]
        for value in invalid:
            with self.subTest(value=value):
                got, _ = self.ask({"token_sha256": value, "token_sha": OTHER_TOKEN_SHA})
                self.assertIn("error", got)
                self.assertEqual(got["token_sha_field"], "token_sha256")
                self.assertEqual(got["token_sha_source"], "invalid")
                self.assertEqual(got["token_sha"], value)
                self.assertNotEqual(got["token_sha"], OTHER_TOKEN_SHA)
                self.assertNotEqual(got["token_sha"], exact.sha(TEXT))

    def test_invalid_or_short_legacy_hash_cannot_qualify(self):
        for value in (None, "", TOKEN_SHA[:12], "a" * 63, "a" * 65, "g" * 64, 123):
            with self.subTest(value=value):
                got, _ = self.ask({"token_sha": value})
                self.assertIn("error", got)
                self.assertEqual(got["token_sha_source"], "invalid")
                self.assertEqual(got["token_sha"], value)

    def test_missing_hash_is_failure_with_diagnostic_receipt_not_text_fallback(self):
        got, _ = self.ask({"drafts": "off"})
        self.assertIn("error", got)
        self.assertIsNone(got["token_sha"])
        self.assertEqual(got["token_sha_source"], "missing")
        self.assertEqual(got["text_sha"], exact.sha(TEXT))
        self.assertEqual(got["text"], TEXT)
        self.assertEqual(got["_text"], TEXT)
        self.assertEqual(got["prompt_tokens"], 12)
        self.assertEqual(got["completion_tokens"], 3)
        self.assertEqual(got["cached_tokens"], 1)
        self.assertEqual(got["finish_reason"], "stop")
        self.assertEqual(got["prompt_sha"], exact.sha(json.dumps(
            [{"role": "user", "content": "fixture prompt"}], sort_keys=True)))

    def test_record_writes_receipt_and_fails_for_missing_invalid_or_truncated_hash(self):
        reference, _ = self.reference_shapes()
        self.args.like = str(reference)
        for tf in ({}, {"token_sha256": "not a digest"}, {"token_sha": TOKEN_SHA[:16]}):
            with self.subTest(tensorfold=tf):
                status, doc, _ = self.record(tf)
                self.assertEqual(status, 1)
                self.assertTrue(doc["meta"]["weak"])
                self.assertTrue(all("error" in case for case in doc["cases"].values()))
                self.assertTrue(any(not check["ok"] for check in doc["checks"]))
                for case in doc["cases"].values():
                    self.assertEqual(case["text_sha"], exact.sha(TEXT))
                    self.assertEqual(case["text"], TEXT)
                    self.assertNotIn("_text", case)
                compared, output = self.compare_docs(doc, doc)
                self.assertEqual(compared, 1)
                self.assertNotIn("RESULT: IDENTICAL", output)

    def test_valid_record_like_replays_all_prompts_and_conversation_history(self):
        reference, shape = self.reference_shapes()
        self.args.like = str(reference)
        status, baseline, first_bodies = self.record({"token_sha256": TOKEN_SHA})
        self.assertEqual(status, 0)
        self.assertFalse(baseline["meta"]["weak"])
        self.assertEqual(baseline["meta"]["shape"], shape)
        expected = {name for name, _ in exact.COLD_SIZES}
        expected.update({"repeat_2048", "resume_1", "resume_2", "resume_3", "resume_1_again"})
        expected.update(f"{kind}_{i}" for kind in ("conc", "solo") for i in range(1, 5))
        expected.update(f"conv_{turn}" for turn in exact.CONV_ORDER)
        self.assertEqual(set(baseline["cases"]), expected)
        self.assertTrue(all(check["ok"] for check in baseline["checks"]))
        for repeated, original in (("repeat_2048", "len_2048"), ("resume_1_again", "resume_1")):
            self.assertEqual(baseline["cases"][repeated]["prompt_sha"],
                             baseline["cases"][original]["prompt_sha"])
        for i in range(1, 5):
            self.assertEqual(baseline["cases"][f"conc_{i}"]["prompt_sha"],
                             baseline["cases"][f"solo_{i}"]["prompt_sha"])
        a2 = next(body for body in first_bodies
                  if body["messages"][-1]["content"] == exact.CONV_Q["A"][1])
        self.assertEqual([msg["role"] for msg in a2["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(a2["messages"][2]["content"], TEXT)

        self.args.like = self.args.out
        self.args.out = str(self.root / "candidate.json")
        status, candidate, second_bodies = self.record({"token_sha": TOKEN_SHA.upper()})
        self.assertEqual(status, 0)
        self.assertEqual(candidate["meta"]["salt"], baseline["meta"]["salt"])
        self.assertEqual(candidate["meta"]["shape"], baseline["meta"]["shape"])
        self.assertEqual(Counter(json.dumps(body, sort_keys=True) for body in first_bodies),
                         Counter(json.dumps(body, sort_keys=True) for body in second_bodies))
        compared, output = self.compare_docs(baseline, candidate)
        self.assertEqual(compared, 0, output)
        self.assertIn("RESULT: IDENTICAL", output)

    def test_like_old_four_stream_shapes_derives_extra_streams_deterministically(self):
        reference, shape = self.reference_shapes()
        self.args.like, self.args.streams = str(reference), 8
        status, doc, _ = self.record({"token_sha256": TOKEN_SHA})
        self.assertEqual(status, 0)
        for i in range(1, 9):
            self.assertEqual(doc["meta"]["shape"][f"conc_{i}"], i)
            self.assertEqual(doc["cases"][f"conc_{i}"]["prompt_sha"], doc["cases"][f"solo_{i}"]["prompt_sha"])
        self.assertEqual(doc["meta"]["salt"], "fixture-salt")
        self.assertEqual({name: doc["meta"]["shape"][name] for name in shape}, shape)

    def test_compare_full_hashes_accepts_case_normalization_and_legacy_provenance(self):
        baseline, candidate = receipt(), receipt()
        candidate["cases"]["fixture"]["token_sha"] = TOKEN_SHA.upper()
        del candidate["cases"]["fixture"]["token_sha_field"]
        compared, output = self.compare_docs(baseline, candidate)
        self.assertEqual(compared, 0, output)
        self.assertIn("RESULT: IDENTICAL", output)

    def test_compare_different_token_ids_fails_even_with_identical_text(self):
        baseline, candidate = receipt(), receipt()
        candidate["cases"]["fixture"]["token_sha"] = OTHER_TOKEN_SHA
        compared, output = self.compare_docs(baseline, candidate)
        self.assertEqual(compared, 1)
        self.assertIn("token_sha(server)", output)
        self.assertNotIn("RESULT: IDENTICAL", output)

    def test_compare_verifies_returned_ids_even_for_matching_receipts(self):
        doc = receipt()
        doc["cases"]["fixture"]["token_ids"] = [7, 42, 1000]
        self.assertEqual(self.compare_docs(doc, doc)[0], 0)
        for ids in ([7, 43, 1000], None, [True], [-1], [2 ** 32], ["7"]):
            with self.subTest(token_ids=ids):
                doc["cases"]["fixture"]["token_ids"] = ids
                self.assertEqual(self.compare_docs(doc, doc)[0], 1)

    def test_compare_rejects_matching_malformed_hash_receipts(self):
        for value in (None, "", TOKEN_SHA[:16], TOKEN_SHA[:-1], TOKEN_SHA + "0", "g" * 64,
                      "０" * 64, TOKEN_SHA + "\n", 42, [], {}):
            with self.subTest(value=value):
                doc = receipt()
                doc["cases"]["fixture"]["token_sha"] = value
                compared, output = self.compare_docs(doc, doc)
                self.assertEqual(compared, 1)
                self.assertNotIn("RESULT: IDENTICAL", output)
        doc = receipt()
        del doc["cases"]["fixture"]["token_sha"]
        self.assertEqual(self.compare_docs(doc, doc)[0], 1)

    def test_compare_rejects_matching_text_fallback_and_unknown_or_missing_source(self):
        for source in ("text", "invalid", "missing", "unknown", None):
            with self.subTest(source=source):
                doc = receipt()
                doc["cases"]["fixture"].update(token_sha=exact.sha(TEXT), token_sha_source=source)
                self.assertEqual(self.compare_docs(doc, doc)[0], 1)
        doc = receipt()
        del doc["cases"]["fixture"]["token_sha_source"]
        self.assertEqual(self.compare_docs(doc, doc)[0], 1)

    def test_compare_rejects_weak_metadata_and_one_weak_side(self):
        weak = receipt()
        weak["meta"]["weak"] = True
        self.assertEqual(self.compare_docs(weak, weak)[0], 1)
        weak = receipt()
        weak["cases"]["fixture"].update(token_sha_source="text", token_sha=exact.sha(TEXT))
        self.assertEqual(self.compare_docs(receipt(), weak)[0], 1)
        self.assertEqual(self.compare_docs(weak, receipt())[0], 1)

    def test_compare_rejects_malformed_receipt_shapes_and_matching_missing_fields(self):
        malformed = [[], {}, {"meta": {}, "cases": {}, "checks": []}]
        for key, value in (("meta", None), ("cases", {}), ("cases", []), ("checks", None),
                           ("checks", [{"check": "incomplete"}])):
            doc = receipt()
            doc[key] = value
            malformed.append(doc)
        for key in ("prompt_sha", "text_sha", "prompt_tokens", "completion_tokens", "finish_reason"):
            doc = receipt()
            del doc["cases"]["fixture"][key]
            malformed.append(doc)
        doc = receipt()
        doc["cases"]["fixture"] = None
        malformed.append(doc)
        for doc in malformed:
            with self.subTest(doc=doc):
                self.assertEqual(self.compare_docs(doc, doc)[0], 1)

    def test_compare_rejects_unreadable_or_invalid_json_receipts(self):
        missing, invalid = self.root / "missing.json", self.root / "invalid.json"
        invalid.write_text("{not json")
        for path in (missing, invalid):
            with self.subTest(path=path), redirect_stdout(io.StringIO()):
                self.assertEqual(exact.compare(path, invalid), 1)

    def test_compare_preserves_intra_run_failure_and_optional_stream_rules(self):
        baseline, candidate = receipt(), receipt()
        candidate["checks"][0]["ok"] = False
        self.assertEqual(self.compare_docs(baseline, candidate)[0], 1)
        candidate = receipt()
        candidate["meta"]["conc_streams"] = 8
        candidate["cases"]["conc_5"] = row()
        self.assertEqual(self.compare_docs(baseline, candidate)[0], 0)
        candidate["cases"]["conc_5"]["token_sha"] = TOKEN_SHA[:16]
        self.assertEqual(self.compare_docs(baseline, candidate)[0], 1)

    def test_allow_weak_cli_option_cannot_enable_exact_acceptance(self):
        with patch.object(sys, "argv", ["exact.py", "compare", "a.json", "b.json", "--allow-weak"]), \
                redirect_stderr(io.StringIO()), patch.object(exact, "compare") as compare:
            with self.assertRaises(SystemExit) as raised:
                exact.main()
        self.assertEqual(raised.exception.code, 2)
        compare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
