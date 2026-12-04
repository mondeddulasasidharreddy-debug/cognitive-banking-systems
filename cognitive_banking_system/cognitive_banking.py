"""
Cognitive Banking Systems - simple base project
------------------------------------------------
A small banking core (accounts, deposits, withdrawals, transfers) with a
"cognitive" layer on top that:
  1. Categorizes transactions automatically (keyword-based NLP)
  2. Scores every outgoing transaction for fraud / anomaly risk
  3. Generates personalised financial insights and advice
  4. Answers plain-English questions ("how much did I spend on food?")

Pure Python 3.8+, no external dependencies.

Run:
    python cognitive_banking.py --demo     # scripted demo
    python cognitive_banking.py            # interactive CLI
"""

import argparse
import json
import re
import statistics
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_FILE = Path("bank_data.json")
OUTGOING = {"withdraw", "transfer_out"}
INCOMING = {"deposit", "transfer_in"}


# --------------------------------------------------------------------------
# Core banking models
# --------------------------------------------------------------------------
@dataclass
class Transaction:
    id: str
    type: str                 # deposit | withdraw | transfer_in | transfer_out
    amount: float
    description: str
    timestamp: str
    category: str = "other"
    risk_score: int = 0
    risk_reasons: List[str] = field(default_factory=list)


@dataclass
class Account:
    id: str
    owner: str
    balance: float = 0.0
    transactions: List[Transaction] = field(default_factory=list)


class BankError(Exception):
    pass


class TransactionBlocked(BankError):
    """Raised when the cognitive engine blocks a high-risk transaction."""


# --------------------------------------------------------------------------
# Cognitive layer
# --------------------------------------------------------------------------
class CognitiveEngine:
    CATEGORY_KEYWORDS = {
        "food": ["restaurant", "cafe", "coffee", "pizza", "swiggy", "zomato",
                 "grocery", "supermarket", "food", "dinner", "lunch"],
        "transport": ["uber", "ola", "fuel", "petrol", "metro", "bus",
                      "train", "flight", "taxi", "cab"],
        "shopping": ["amazon", "flipkart", "mall", "clothes", "shoes",
                     "shopping", "store"],
        "bills": ["electricity", "water", "internet", "rent", "bill",
                  "recharge", "insurance", "emi", "loan"],
        "entertainment": ["netflix", "spotify", "movie", "game", "concert",
                          "subscription"],
        "health": ["pharmacy", "hospital", "doctor", "clinic", "medicine"],
        "income": ["salary", "bonus", "refund", "interest", "payment received"],
    }

    BLOCK_THRESHOLD = 70
    FLAG_THRESHOLD = 40

    # ---- 1. categorisation ------------------------------------------------
    def categorize(self, description: str) -> str:
        text = description.lower()
        for category, words in self.CATEGORY_KEYWORDS.items():
            if any(w in text for w in words):
                return category
        return "other"

    # ---- 2. risk scoring --------------------------------------------------
    def assess_risk(self, account: Account, amount: float,
                    now: datetime) -> Tuple[int, List[str]]:
        score, reasons = 0, []
        history = [t.amount for t in account.transactions if t.type in OUTGOING]

        # Statistical outlier (z-score) against the user's own behaviour
        if len(history) >= 3:
            mean, stdev = statistics.mean(history), statistics.pstdev(history)
            if stdev > 0:
                z = (amount - mean) / stdev
                if z > 3:
                    score += 40
                    reasons.append(f"Amount is {z:.1f} std-devs above your norm")
            elif amount > mean * 3:
                score += 40
                reasons.append("Amount is over 3x your usual spend")

        # Large relative to balance
        if account.balance > 0 and amount > 0.5 * account.balance:
            score += 25
            reasons.append("Uses more than 50% of available balance")

        # Unusual hour
        if 0 <= now.hour < 5:
            score += 20
            reasons.append("Made during unusual hours (12am-5am)")

        # Velocity: many outgoing transactions in a short window
        window = now - timedelta(minutes=10)
        recent = [t for t in account.transactions
                  if t.type in OUTGOING
                  and datetime.fromisoformat(t.timestamp) >= window]
        if len(recent) >= 3:
            score += 30
            reasons.append(f"{len(recent)} outgoing transactions in 10 minutes")

        # Very large absolute amount
        if amount >= 100_000:
            score += 20
            reasons.append("Very large absolute amount")

        return min(score, 100), reasons

    # ---- 3. insights ------------------------------------------------------
    def insights(self, account: Account) -> List[str]:
        spend: Dict[str, float] = defaultdict(float)
        income = 0.0
        for t in account.transactions:
            if t.type in OUTGOING:
                spend[t.category] += t.amount
            elif t.type in INCOMING:
                income += t.amount
        total_spend = sum(spend.values())
        tips = []

        if not account.transactions:
            return ["No activity yet - make a few transactions to get insights."]

        if spend:
            top_cat, top_amt = max(spend.items(), key=lambda kv: kv[1])
            pct = top_amt / total_spend * 100
            tips.append(f"Your biggest spending category is '{top_cat}' "
                        f"({top_amt:,.2f}, {pct:.0f}% of spending).")
            if pct > 40 and top_cat not in ("bills", "health"):
                tips.append(f"Consider setting a monthly budget for {top_cat}.")

        if income > 0:
            rate = (income - total_spend) / income * 100
            tips.append(f"Savings rate: {rate:.0f}% of income.")
            if rate < 10:
                tips.append("Savings rate is low - aim for at least 20%.")
            elif rate >= 30:
                tips.append("Great savings rate! Consider a fixed deposit "
                            "or index fund for the surplus.")
        if account.balance < 0.1 * max(total_spend, 1):
            tips.append("Balance is low compared to your spending - "
                        "keep an emergency buffer.")
        return tips

    # ---- 4. natural-language assistant -----------------------------------
    def ask(self, account: Account, question: str) -> str:
        q = question.lower().strip()

        if re.search(r"\bbalance\b", q):
            return f"Your balance is {account.balance:,.2f}."

        m = re.search(r"spen[dt] on (\w+)", q)
        if m:
            cat = m.group(1)
            total = sum(t.amount for t in account.transactions
                        if t.type in OUTGOING and t.category == cat)
            return f"You have spent {total:,.2f} on {cat}."

        if re.search(r"\b(last|recent)\b.*\btransactions?\b", q):
            recent = account.transactions[-5:]
            if not recent:
                return "No transactions yet."
            return "\n".join(
                f"{t.timestamp[:16]}  {t.type:<12} {t.amount:>10,.2f}  "
                f"[{t.category}] {t.description}" for t in recent)

        if re.search(r"\b(advice|tips?|insights?|save|saving)\b", q):
            return "\n".join(self.insights(account))

        if re.search(r"\b(risk|fraud|suspicious|flagged)\b", q):
            flagged = [t for t in account.transactions if t.risk_score >= self.FLAG_THRESHOLD]
            if not flagged:
                return "No suspicious transactions found."
            return "\n".join(
                f"{t.description} ({t.amount:,.2f}) - risk {t.risk_score}: "
                f"{'; '.join(t.risk_reasons)}" for t in flagged)

        return ("Sorry, I didn't understand. Try: 'what is my balance', "
                "'how much did I spend on food', 'show recent transactions', "
                "'give me savings advice', or 'any suspicious activity'.")


# --------------------------------------------------------------------------
# Bank
# --------------------------------------------------------------------------
class Bank:
    def __init__(self, engine: Optional[CognitiveEngine] = None):
        self.accounts: Dict[str, Account] = {}
        self.engine = engine or CognitiveEngine()

    # ---- account management ----
    def create_account(self, owner: str, opening_balance: float = 0.0) -> Account:
        acc = Account(id=str(uuid.uuid4())[:8].upper(), owner=owner)
        self.accounts[acc.id] = acc
        if opening_balance > 0:
            self.deposit(acc.id, opening_balance, "Opening deposit")
        return acc

    def get(self, account_id: str) -> Account:
        try:
            return self.accounts[account_id]
        except KeyError:
            raise BankError(f"Account {account_id} not found")

    @staticmethod
    def _validate(amount: float):
        if amount <= 0:
            raise BankError("Amount must be positive")

    def _record(self, acc: Account, ttype: str, amount: float, desc: str,
                now: datetime, score=0, reasons=None) -> Transaction:
        tx = Transaction(
            id=str(uuid.uuid4())[:8], type=ttype, amount=amount,
            description=desc, timestamp=now.isoformat(timespec="seconds"),
            category=self.engine.categorize(desc),
            risk_score=score, risk_reasons=reasons or [])
        acc.transactions.append(tx)
        return tx

    # ---- operations ----
    def deposit(self, account_id: str, amount: float, desc: str = "Deposit",
                now: Optional[datetime] = None) -> Transaction:
        self._validate(amount)
        acc, now = self.get(account_id), now or datetime.now()
        acc.balance += amount
        return self._record(acc, "deposit", amount, desc, now)

    def withdraw(self, account_id: str, amount: float, desc: str = "Withdrawal",
                 now: Optional[datetime] = None, override: bool = False) -> Transaction:
        self._validate(amount)
        acc, now = self.get(account_id), now or datetime.now()
        if amount > acc.balance:
            raise BankError("Insufficient funds")
        score, reasons = self.engine.assess_risk(acc, amount, now)
        if score >= self.engine.BLOCK_THRESHOLD and not override:
            raise TransactionBlocked(
                f"Blocked (risk {score}): " + "; ".join(reasons))
        acc.balance -= amount
        return self._record(acc, "withdraw", amount, desc, now, score, reasons)

    def transfer(self, from_id: str, to_id: str, amount: float,
                 desc: str = "Transfer", now: Optional[datetime] = None,
                 override: bool = False) -> Transaction:
        self._validate(amount)
        if from_id == to_id:
            raise BankError("Cannot transfer to the same account")
        src, dst, now = self.get(from_id), self.get(to_id), now or datetime.now()
        if amount > src.balance:
            raise BankError("Insufficient funds")
        score, reasons = self.engine.assess_risk(src, amount, now)
        if score >= self.engine.BLOCK_THRESHOLD and not override:
            raise TransactionBlocked(
                f"Blocked (risk {score}): " + "; ".join(reasons))
        src.balance -= amount
        dst.balance += amount
        self._record(dst, "transfer_in", amount, f"{desc} from {src.owner}", now)
        return self._record(src, "transfer_out", amount,
                            f"{desc} to {dst.owner}", now, score, reasons)

    # ---- persistence ----
    def save(self, path: Path = DATA_FILE):
        path.write_text(json.dumps(
            {k: asdict(v) for k, v in self.accounts.items()}, indent=2))

    @classmethod
    def load(cls, path: Path = DATA_FILE) -> "Bank":
        bank = cls()
        if path.exists():
            for k, v in json.loads(path.read_text()).items():
                txs = [Transaction(**t) for t in v.pop("transactions")]
                bank.accounts[k] = Account(**v, transactions=txs)
        return bank


# --------------------------------------------------------------------------
# Demo + CLI
# --------------------------------------------------------------------------
def run_demo():
    bank = Bank()
    alice = bank.create_account("Alice", 50_000)
    bob = bank.create_account("Bob", 10_000)
    base = datetime.now().replace(hour=14, minute=0, second=0, microsecond=0)

    print("== Normal activity ==")
    bank.deposit(alice.id, 40_000, "Salary", base - timedelta(days=5))
    for i, (amt, d) in enumerate([(450, "Swiggy dinner"), (300, "Uber ride"),
                                  (1_200, "Amazon shopping"), (500, "Coffee cafe"),
                                  (2_500, "Electricity bill")]):
        bank.withdraw(alice.id, amt, d, base - timedelta(days=4 - i))
    bank.transfer(alice.id, bob.id, 1_000, "Rent share", base - timedelta(days=1))
    print(f"Alice balance: {alice.balance:,.2f}")

    print("\n== Suspicious activity (3 AM, huge amount) ==")
    night = base.replace(hour=3)
    try:
        bank.withdraw(alice.id, 60_000, "Unknown transfer", night)
    except TransactionBlocked as e:
        print("🚫", e)

    print("\n== Cognitive assistant ==")
    for q in ["What is my balance?", "How much did I spend on food?",
              "Show recent transactions", "Give me savings advice"]:
        print(f"\nQ: {q}\n{bank.engine.ask(alice, q)}")


def cli():
    bank = Bank.load()
    print("🏦 Cognitive Banking Systems  (type 'help' for commands)")
    current: Optional[Account] = None
    help_text = ("Commands: new <name> <opening> | login <account_id> | list | "
                 "deposit <amt> [desc] | withdraw <amt> [desc] | "
                 "transfer <to_id> <amt> [desc] | ask <question> | quit")
    while True:
        try:
            line = input(f"[{current.owner if current else 'guest'}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, *rest = line.split()
        try:
            if cmd == "help":
                print(help_text)
            elif cmd == "new":
                current = bank.create_account(rest[0], float(rest[1]) if len(rest) > 1 else 0)
                print(f"Created account {current.id} for {current.owner}")
            elif cmd == "list":
                for a in bank.accounts.values():
                    print(f"{a.id}  {a.owner:<15} {a.balance:>12,.2f}")
            elif cmd == "login":
                current = bank.get(rest[0])
                print(f"Logged in as {current.owner}")
            elif cmd in ("deposit", "withdraw", "transfer", "ask") and not current:
                print("Please 'login' or create an account first.")
            elif cmd == "deposit":
                bank.deposit(current.id, float(rest[0]), " ".join(rest[1:]) or "Deposit")
                print(f"New balance: {current.balance:,.2f}")
            elif cmd == "withdraw":
                tx = bank.withdraw(current.id, float(rest[0]), " ".join(rest[1:]) or "Withdrawal")
                print(f"Done [{tx.category}] risk={tx.risk_score}. Balance: {current.balance:,.2f}")
            elif cmd == "transfer":
                tx = bank.transfer(current.id, rest[0], float(rest[1]), " ".join(rest[2:]) or "Transfer")
                print(f"Done risk={tx.risk_score}. Balance: {current.balance:,.2f}")
            elif cmd == "ask":
                print(bank.engine.ask(current, " ".join(rest)))
            elif cmd in ("quit", "exit"):
                break
            else:
                print("Unknown command. Type 'help'.")
        except TransactionBlocked as e:
            print("🚫", e)
        except (BankError, IndexError, ValueError) as e:
            print("Error:", e)
        bank.save()
    bank.save()
    print("Goodbye!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cognitive Banking Systems")
    parser.add_argument("--demo", action="store_true", help="run scripted demo")
    args = parser.parse_args()
    run_demo() if args.demo else cli()
