from importlib.util import find_spec
import unittest

if find_spec("fastapi") is None or find_spec("httpx") is None:
    raise unittest.SkipTest("Install app/requirements.txt to run the Web Demo tests.")

from httpx import ASGITransport, AsyncClient

from app.demo import app


class DemoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver",
        ))

    async def test_homepage_and_local_assets(self):
        homepage = await self.client.get("/")
        self.assertEqual(homepage.status_code, 200)
        self.assertIn("jevgate", homepage.text.lower())
        for path in ("/static/styles.css", "/static/demo.js", "/openapi.json"):
            with self.subTest(path=path):
                self.assertEqual((await self.client.get(path)).status_code, 200)

    async def test_high_confidence_choice_returns_locally(self):
        response = await self.client.post("/api/decisions", json={
            "kind": "choice", "text": "Please show my current account balance.",
        })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["final"]["value"], "account")
        self.assertFalse(result["escalated"])
        self.assertIsNone(result["system2"])
        self.assertAlmostEqual(sum(result["system1"]["probabilities"].values()), 1)
        self.assertGreaterEqual(result["latency_ms"], result["system1"]["latency_ms"])
        self.assertEqual(result["cost"]["used_tokens"], 0)
        self.assertEqual(result["cost"]["saved_tokens"], result["cost"]["baseline_tokens"])
        self.assertEqual(result["cost"]["savings_ratio"], 1.0)

    async def test_uncertain_choice_calls_the_mock(self):
        response = await self.client.post("/api/decisions", json={
            "kind": "choice", "text": "Draft onboarding materials.",
        })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["escalated"])
        self.assertEqual(result["final"], result["system2"])
        self.assertLess(result["system1"]["confidence"], result["threshold"])
        self.assertEqual(result["cost"]["used_tokens"], result["cost"]["baseline_tokens"])
        self.assertEqual(result["cost"]["saved_tokens"], 0)

    async def test_verify_uses_the_value_in_the_same_record(self):
        evidence = "EXP-720 | reimbursed=240 USD\nEXP-721 | reimbursed=220 USD"
        for amount, supported in ((240, True), (220, False)):
            with self.subTest(amount=amount):
                response = await self.client.post("/api/decisions", json={
                    "kind": "verify", "text": f"Expense report EXP-720 reimbursed {amount} USD.",
                    "evidence": evidence, "threshold": 1,
                })
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertTrue(result["escalated"])
                self.assertIs(result["final"]["value"], supported)

    async def test_verify_rejects_matching_amount_in_the_wrong_currency(self):
        response = await self.client.post("/api/decisions", json={
            "kind": "verify", "text": "Expense report EXP-720 reimbursed 240 GBP.",
            "evidence": "EXP-720 | reimbursed=240 USD", "threshold": 1,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIs(response.json()["final"]["value"], False)

    async def test_invalid_input_returns_422(self):
        for body in (
            {"kind": "choice", "text": "  "},
            {"kind": "choice", "text": "Account balance", "threshold": 1.01},
            {"kind": "verify", "text": "Unsupported statement"},
            {"kind": "unknown", "text": "Account balance"},
        ):
            with self.subTest(body=body):
                response = await self.client.post("/api/decisions", json=body)
                self.assertEqual(response.status_code, 422)
