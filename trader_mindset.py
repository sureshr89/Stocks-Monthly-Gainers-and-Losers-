"""Daily rotating trading-psychology reminders for the dashboard."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

TRADER_MINDSET_MESSAGES = (
    ("NO QUICK-RICH TARGETS", "Don't trade to become rich today. Trade to become disciplined every day.", "Set a realistic process goal; never increase risk to chase a daily income target."),
    ("STOP OVERTRADING", "More trades do not mean more opportunities. Wait for your setup.", "Before every entry, verify that every scanner rule is satisfied. No setup means no trade."),
    ("NO REVENGE TRADING", "A loss is a business expense, not a challenge to win it back immediately.", "After a loss, step away and reassess. Never raise size or force another entry to recover."),
    ("DON'T CHASE FOMO", "If the move has already gone, let it go. Another setup will come.", "Do not enter because a candle is moving fast or someone else is making money."),
    ("RESPECT GREED", "One good trade is enough. Do not turn a planned exit into a hope-driven gamble.", "Keep the original stop and target. Do not widen risk because the trade is profitable."),
    ("CONTROL FEAR", "A previous loss does not predict the next trade.", "Judge the next valid setup on its own rules, not on the emotion left by the last trade."),
    ("A NO-TRADE DAY IS OK", "Protecting capital on a poor day is a successful decision.", "Do not lower your entry standards just to feel active in the market."),
    ("NEVER IGNORE YOUR STOP", "A stop-loss is a risk boundary, not a suggestion.", "Accept the planned loss. Never move a stop farther away to avoid being wrong."),
    ("PATIENCE IS A POSITION", "Wait for confirmation. The market owes you no trade.", "Let the candle close and check the daily-open alignment before acting."),
    ("THINK FOR YOURSELF", "Tips, headlines and group calls are not your trading plan.", "Use only signals you understand and can verify against your own rules."),
    ("STAY HUMBLE", "A winning streak does not make you invincible.", "Keep the same predefined risk after wins; never size up from excitement."),
    ("PROTECT YOUR CAPITAL", "Capital is your inventory. Without it, you cannot participate tomorrow.", "Keep every trade inside its risk budget and skip unaffordable positions."),
    ("IGNORE THE DAILY P&L NOISE", "Your job is to execute the plan, not to force a green number today.", "Review rule-following and risk control, not just today's profit or loss."),
    ("ACCEPT UNCERTAINTY", "No signal is guaranteed. Trade probabilities, never certainty.", "Plan the loss before entry and accept that even a valid setup can fail."),
    ("CONSISTENCY BUILDS WEALTH", "Small, disciplined decisions beat the fantasy of one big winning day.", "Repeat a tested process, keep records and improve from evidence—not impulse."),
)


def get_daily_trader_mindset(today: date | None = None) -> tuple[str, str, str]:
    """Return one stable reminder per IST calendar day, rotating through all messages."""
    current_day = today or datetime.now(IST).date()
    index = current_day.toordinal() % len(TRADER_MINDSET_MESSAGES)
    return TRADER_MINDSET_MESSAGES[index]
