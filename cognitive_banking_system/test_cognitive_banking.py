import unittest
from datetime import datetime
from cognitive_banking import Bank, BankError, TransactionBlocked


class TestBank(unittest.TestCase):
    def setUp(self):
        self.bank = Bank()
        self.a = self.bank.create_account("Alice", 10_000)
        self.b = self.bank.create_account("Bob", 0)
        self.day = datetime.now().replace(hour=14, minute=0, second=0, microsecond=0)

    def test_deposit_withdraw(self):
        self.bank.deposit(self.a.id, 500)
        self.bank.withdraw(self.a.id, 200, "Coffee", self.day)
        self.assertEqual(self.a.balance, 10_300)

    def test_insufficient_funds(self):
        with self.assertRaises(BankError):
            self.bank.withdraw(self.a.id, 99_999)

    def test_invalid_amount(self):
        with self.assertRaises(BankError):
            self.bank.deposit(self.a.id, -5)

    def test_transfer(self):
        self.bank.transfer(self.a.id, self.b.id, 1_000, now=self.day)
        self.assertEqual(self.a.balance, 9_000)
        self.assertEqual(self.b.balance, 1_000)

    def test_categorization(self):
        tx = self.bank.withdraw(self.a.id, 100, "Uber ride", self.day)
        self.assertEqual(tx.category, "transport")

    def test_fraud_blocked(self):
        for amt in (100, 120, 110):
            self.bank.withdraw(self.a.id, amt, "Cafe", self.day)
        with self.assertRaises(TransactionBlocked):
            self.bank.withdraw(self.a.id, 9_000, "Unknown", self.day.replace(hour=3))

    def test_assistant_balance(self):
        self.assertIn("10,000.00", self.bank.engine.ask(self.a, "what is my balance"))


if __name__ == "__main__":
    unittest.main()
